"""Phase 5 security & PHI-leakage tests: bypass resistance and zero synthetic PHI persistence."""
from __future__ import annotations

import logging
import pytest
from fastapi.testclient import TestClient

import app.backend.main as main_mod
from app.backend.database import StudyRecord
from src.safety.privacy_gate import DEFAULT_PROFILE_PATH, EmbeddedMedDeidGate
from meddeid_vn.config import load_profile
from meddeid_vn.pixel import NoOpOcrEngine
from tests.test_privacy_api import _fake_explain, _fake_prediction, _make_dicom

SYNTH_NAME = "TRAN_THI_MINH_THU"
SYNTH_CCCD = "079200098765"
SYNTH_BHYT = "HS401079098765"


def _make_secure_gate() -> EmbeddedMedDeidGate:
    return EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=b"security-audit-key-32-bytes-long!!!!",
        receipt_key=b"security-receipt-key-32-bytes-long!!",
        ocr_engine=NoOpOcrEngine(),
    )


def test_disguised_dicom_with_png_extension_cannot_bypass_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_mod, "privacy_gate", _make_secure_gate())
    calls = 0

    def spy_predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _fake_prediction()

    monkeypatch.setattr(main_mod.service, "predict", spy_predict)
    client = TestClient(main_mod.app)

    # Disguise a 3D CT DICOM as a harmless .png upload.
    resp = client.post(
        "/api/v1/predict?demo=true",
        files={"file": ("harmless_chest.png", _make_dicom("CT"), "image/png")},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "PRIVACY_BLOCKED"
    assert calls == 0


def test_zero_synthetic_phi_in_responses_logs_and_database(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(main_mod, "privacy_gate", _make_secure_gate())
    monkeypatch.setattr(main_mod.service, "predict", lambda *a, **k: _fake_prediction())
    monkeypatch.setattr(main_mod.service, "explain", lambda *a, **k: _fake_explain())
    client = TestClient(main_mod.app)

    phi_filename = f"{SYNTH_NAME}_{SYNTH_CCCD}_{SYNTH_BHYT}.dcm"
    resp = client.post(
        "/api/v1/predict?demo=true",
        files={"file": (phi_filename, _make_dicom("CR"), "application/dicom")},
    )
    assert resp.status_code == 200
    body_text = resp.text
    logs_text = caplog.text
    study_id = resp.json()["study_id"]

    for token in (SYNTH_NAME, SYNTH_CCCD, SYNTH_BHYT, "NGUYEN", "079200012345"):
        assert token not in body_text, f"PHI leaked into HTTP response: {token}"
        assert token not in logs_text, f"PHI leaked into logs: {token}"

    with main_mod.session_factory() as session:
        rec = session.get(StudyRecord, study_id)
        assert rec is not None
        for token in (SYNTH_NAME, SYNTH_CCCD, SYNTH_BHYT):
            assert token not in rec.filename
