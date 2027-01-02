"""Phase 3 tests: stateless signed privacy receipt handoff on /explain and /audit."""
from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

import app.backend.main as main_mod
from src.safety.privacy_gate import DEFAULT_PROFILE_PATH, EmbeddedMedDeidGate
from meddeid_vn.config import load_profile
from meddeid_vn.pixel import NoOpOcrEngine
from tests.test_privacy_api import _fake_explain, _fake_prediction, _make_dicom

TEST_KEY = b"receipt-test-project-key-32-bytes!!!"
TEST_RECEIPT_KEY = b"receipt-test-receipt-key-32-bytes!!!"


class _CountingOcr(NoOpOcrEngine):
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return []


def test_valid_receipt_skips_double_ocr_and_tampered_receipt_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr = _CountingOcr()
    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=ocr,
    )
    monkeypatch.setattr(main_mod, "privacy_gate", gate)
    monkeypatch.setattr(main_mod.service, "predict", lambda *a, **k: _fake_prediction())
    monkeypatch.setattr(main_mod.service, "explain", lambda *a, **k: _fake_explain())
    client = TestClient(main_mod.app)

    pred = client.post(
        "/api/v1/predict?demo=true",
        files={"file": ("cxr.dcm", _make_dicom("CR"), "application/dicom")},
    )
    assert pred.status_code == 200
    body = pred.json()
    sanitized_png = base64.b64decode(body["sanitized_image_base64"])
    receipt = body["privacy_receipt"]
    calls_after_predict = ocr.calls
    assert calls_after_predict == 1  # pass 2 skipped when pass 1 found zero ROI text on unmodified pixels

    # Valid receipt + exact sanitized PNG skips redundant OCR.
    exp_ok = client.post(
        "/api/v1/explain",
        files={"file": ("case.png", sanitized_png, "image/png")},
        data={
            "target_head": "head_a",
            "target_class": 0,
            "study_id": body["study_id"],
            "privacy_receipt": receipt,
        },
    )
    assert exp_ok.status_code == 200
    assert ocr.calls == calls_after_predict

    # Tampered receipt fails closed with 422 PRIVACY_BLOCKED and zero OCR bypass.
    exp_bad = client.post(
        "/api/v1/explain",
        files={"file": ("case.png", sanitized_png, "image/png")},
        data={
            "target_head": "head_a",
            "target_class": 0,
            "study_id": body["study_id"],
            "privacy_receipt": receipt[:-2] + "XX",
        },
    )
    assert exp_bad.status_code == 422
    assert exp_bad.json()["code"] == "PRIVACY_BLOCKED"


def test_unbound_receipt_rejected_for_study_and_expired_signed_receipt_rechecks_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import time
    from src.safety.privacy_gate import PrivacyGateError

    ocr = _CountingOcr()
    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=ocr,
    )
    monkeypatch.setattr(main_mod, "privacy_gate", gate)
    monkeypatch.setattr(main_mod.service, "predict", lambda *a, **k: _fake_prediction())
    monkeypatch.setattr(main_mod.service, "explain", lambda *a, **k: _fake_explain())
    client = TestClient(main_mod.app)

    pred = client.post(
        "/api/v1/predict?demo=true",
        files={"file": ("cxr.dcm", _make_dicom("CR"), "application/dicom")},
    )
    assert pred.status_code == 200
    body = pred.json()
    sanitized_png = base64.b64decode(body["sanitized_image_base64"])
    digest = hashlib.sha256(sanitized_png).hexdigest()

    # Unbound receipt (empty sid) MUST be rejected when expected_study_id is supplied.
    unbound = gate.issue_receipt(
        sanitized_sha256=digest,
        pseudonym_id=body["privacy"]["pseudonym_id"],
        input_format="dicom",
        redacted_regions=0,
        study_id=None,
        ttl_seconds=60,
    )
    with pytest.raises(PrivacyGateError) as exc_sid:
        gate.verify_receipt(unbound, sanitized_png, expected_study_id=body["study_id"])
    assert exc_sid.value.reason_codes == ("RECEIPT_STUDY_MISMATCH",)

    # Legitimately signed, digest- and study-matched receipt whose TTL expired
    # falls back cleanly to fresh fail-closed re-verification on /explain.
    expired = gate.issue_receipt(
        sanitized_sha256=digest,
        pseudonym_id=body["privacy"]["pseudonym_id"],
        input_format="dicom",
        redacted_regions=0,
        study_id=body["study_id"],
        ttl_seconds=1,
    )
    time.sleep(1.1)
    calls_before = ocr.calls
    exp_recheck = client.post(
        "/api/v1/explain",
        files={"file": ("case.png", sanitized_png, "image/png")},
        data={
            "target_head": "head_a",
            "target_class": 0,
            "study_id": body["study_id"],
            "privacy_receipt": expired,
        },
    )
    assert exp_recheck.status_code == 200
    assert ocr.calls > calls_before

    # Forged expired receipt MUST still fail closed with 422 PRIVACY_BLOCKED.
    calls_before_forged = ocr.calls
    exp_forged = client.post(
        "/api/v1/explain",
        files={"file": ("case.png", sanitized_png, "image/png")},
        data={
            "target_head": "head_a",
            "target_class": 0,
            "study_id": body["study_id"],
            "privacy_receipt": expired[:-2] + "ZZ",
        },
    )
    assert exp_forged.status_code == 422
    assert exp_forged.json()["code"] == "PRIVACY_BLOCKED"
    assert ocr.calls == calls_before_forged
