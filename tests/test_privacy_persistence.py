"""Phase 3 tests: PHI-free persistence and sanitized-image SHA-256 parity."""
from __future__ import annotations

import base64
import hashlib

import pytest
from fastapi.testclient import TestClient

import app.backend.main as main_mod
from app.backend.database import StudyRecord
from src.safety.privacy_gate import DEFAULT_PROFILE_PATH, EmbeddedMedDeidGate
from meddeid_vn.config import load_profile
from meddeid_vn.pixel import NoOpOcrEngine
from tests.test_privacy_api import _fake_explain, _fake_prediction, _make_dicom

TEST_KEY = b"persist-test-project-key-32-bytes!!!"
TEST_RECEIPT_KEY = b"persist-test-receipt-key-32-bytes!!!"


def test_db_stores_opaque_filename_and_sanitized_sha256_only(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=NoOpOcrEngine(),
    )
    monkeypatch.setattr(main_mod, "privacy_gate", gate)
    monkeypatch.setattr(main_mod.service, "predict", lambda *a, **k: _fake_prediction())
    monkeypatch.setattr(main_mod.service, "explain", lambda *a, **k: _fake_explain())
    client = TestClient(main_mod.app)

    sensitive_name = "NGUYEN_VAN_AN_CCCD_079200012345_BHYT_HS401.dcm"
    raw_dcm = _make_dicom("CR")
    resp = client.post(
        "/api/v1/predict?demo=true",
        files={"file": (sensitive_name, raw_dcm, "application/dicom")},
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    study_id = payload["study_id"]
    sanitized_bytes = base64.b64decode(payload["sanitized_image_base64"])
    expected_sha = hashlib.sha256(sanitized_bytes).hexdigest()

    with main_mod.session_factory() as session:
        rec = session.get(StudyRecord, study_id)
        assert rec is not None
        assert rec.filename.startswith("case_") and rec.filename.endswith(".png")
        assert "NGUYEN" not in rec.filename
        assert "079200012345" not in rec.filename
        assert "HS401" not in rec.filename
        assert rec.image_sha256 == expected_sha
        assert rec.image_sha256 != hashlib.sha256(raw_dcm).hexdigest()
