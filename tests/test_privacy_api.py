"""Phase 3 tests: API endpoint enforcement, controlled error codes, and zero bypass."""
from __future__ import annotations

import io
from typing import Any

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

import app.backend.main as main_mod
from src.safety.privacy_gate import DEFAULT_PROFILE_PATH, EmbeddedMedDeidGate
from meddeid_vn.config import load_profile
from meddeid_vn.pixel import NoOpOcrEngine

TEST_KEY = b"api-test-project-key-32-bytes-long!!"
TEST_RECEIPT_KEY = b"api-test-receipt-key-32-bytes-long!!"


def _make_dicom(modality: str = "CR") -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("phi_NGUYEN_VAN_A.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.Modality = modality
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientName = "NGUYEN^VAN^A"
    ds.PatientID = "CCCD-079200012345"
    ds.Rows = 64
    ds.Columns = 64
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = np.full((64, 64), 1000, dtype=np.uint16).tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def _fake_prediction() -> dict[str, Any]:
    return {
        "active_model": "standard",
        "model_display_name": "Standard",
        "head_a_prediction": {k: 0.1 for k in [
            "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
            "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
            "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
        ]},
        "head_a_thresholds": {},
        "head_b_tb_screening": {"tb_probability": 0.05, "is_positive": False},
        "head_c_covidx": {"available": False, "status": "retired"},
        "inference_time_ms": 12.3,
        "safety": {
            "decision": "ACCEPT",
            "is_safe": True,
            "energy_score": 5.0,
            "entropy_score": 0.2,
            "rejection_reasons": [],
        },
        "report": {
            "status": "GENERATED",
            "is_blocked": False,
            "findings": [],
            "active_findings": [],
            "anatomical_locations": [],
            "icd10_codes": [],
            "impression": "No acute finding.",
            "recommendations": [],
            "disclaimer": "Research only.",
        },
    }


def _fake_explain() -> dict[str, Any]:
    return {
        "active_model": "standard",
        "heatmap_base64": "AAAA",
        "overlay_base64": "AAAA",
        "target_head": "head_a",
        "target_class": 0,
    }


def _patch_gate(monkeypatch: pytest.MonkeyPatch, ocr_engine=None) -> EmbeddedMedDeidGate:
    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=ocr_engine or NoOpOcrEngine(),
    )
    monkeypatch.setattr(main_mod, "privacy_gate", gate)
    return gate


def test_predict_blocks_ct_and_never_calls_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_gate(monkeypatch)
    calls = 0

    def spy_predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _fake_prediction()

    monkeypatch.setattr(main_mod.service, "predict", spy_predict)
    client = TestClient(main_mod.app)

    for query in ("", "?demo=true", "?failsafe_enabled=false&demo=true"):
        resp = client.post(
            f"/api/v1/predict{query}",
            files={"file": ("NGUYEN_VAN_A_079200012345.dcm", _make_dicom("CT"), "application/dicom")},
        )
        assert resp.status_code in (403, 422)
        if resp.status_code == 422:
            body = resp.json()
            assert body["code"] == "PRIVACY_BLOCKED"
            assert "NGUYEN" not in resp.text
            assert "079200012345" not in resp.text
            assert resp.headers.get("cache-control") == "no-store"
    assert calls == 0


def test_predict_clean_cr_returns_sanitized_png_and_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_gate(monkeypatch)
    seen_bytes: list[bytes] = []

    def spy_predict(image_bytes: bytes, **kwargs):
        seen_bytes.append(image_bytes)
        return _fake_prediction()

    monkeypatch.setattr(main_mod.service, "predict", spy_predict)
    client = TestClient(main_mod.app)

    resp = client.post(
        "/api/v1/predict?demo=true",
        files={"file": ("NGUYEN_VAN_A_079200012345.dcm", _make_dicom("CR"), "application/dicom")},
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["privacy"]["status"] == "CLEAN"
    assert body["privacy"]["pseudonym_id"].startswith("case_")
    assert body["sanitized_image_base64"]
    assert body["privacy_receipt"]
    assert "NGUYEN" not in resp.text
    assert "079200012345" not in resp.text
    assert len(seen_bytes) == 1
    assert seen_bytes[0].startswith(b"\x89PNG\r\n\x1a\n")


def test_explain_and_audit_block_quarantined_dicom(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_gate(monkeypatch)
    explain_calls = 0
    audit_calls = 0

    def spy_explain(*args, **kwargs):
        nonlocal explain_calls
        explain_calls += 1
        return _fake_explain()

    def spy_audit(*args, **kwargs):
        nonlocal audit_calls
        audit_calls += 1
        return {"in_lung_energy_ratio": 0.9, "pass_80_percent": True, "lung_mask_base64": "AAAA"}

    monkeypatch.setattr(main_mod.service, "explain", spy_explain)
    monkeypatch.setattr(main_mod.service, "audit", spy_audit)
    client = TestClient(main_mod.app)

    r_exp = client.post(
        "/api/v1/explain",
        files={"file": ("bad_mr.dcm", _make_dicom("MR"), "application/dicom")},
    )
    assert r_exp.status_code == 422
    assert r_exp.json()["code"] == "PRIVACY_BLOCKED"

    r_aud = client.post(
        "/api/v1/audit",
        files={"file": ("bad_us.dcm", _make_dicom("US"), "application/dicom")},
    )
    assert r_aud.status_code == 422
    assert r_aud.json()["code"] == "PRIVACY_BLOCKED"

    assert explain_calls == 0
    assert audit_calls == 0


def test_health_reports_degraded_when_privacy_gate_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_mod, "privacy_gate", EmbeddedMedDeidGate.unavailable("missing_key"))
    client = TestClient(main_mod.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["privacy_gate_ready"] is False
    assert r.json()["status"] == "degraded"

    r_pred = client.post(
        "/api/v1/predict",
        files={"file": ("ok.dcm", _make_dicom("CR"), "application/dicom")},
    )
    assert r_pred.status_code == 503
    assert r_pred.json()["code"] == "PRIVACY_UNAVAILABLE"


def test_oversized_content_length_rejected_before_multipart_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=NoOpOcrEngine(),
    )
    monkeypatch.setattr(main_mod, "privacy_gate", gate)
    client = TestClient(main_mod.app)
    huge_len = gate.max_upload_bytes + 512 * 1024 + 1024
    r = client.post(
        "/api/v1/predict",
        content=b"small",
        headers={
            "Origin": "https://lung-ray.vercel.app",
            "Content-Type": "multipart/form-data; boundary=abc",
            "Content-Length": str(huge_len),
        },
    )
    assert r.status_code == 413
    assert r.headers.get("access-control-allow-origin") == "*"
    assert r.json()["code"] == "UPLOAD_TOO_LARGE"
    assert "UPLOAD_TOO_LARGE" in r.json()["reasons"]


def test_chunked_streaming_upload_without_content_length_rejected_with_413(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import asyncio
    import json
    import logging
    import httpx
    from starlette.formparsers import MultiPartException

    assert issubclass(main_mod._UploadTooLargeError, MultiPartException)

    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=NoOpOcrEngine(),
        max_upload_bytes=1024,
    )
    monkeypatch.setattr(main_mod, "privacy_gate", gate)
    monkeypatch.setattr(main_mod, "_MULTIPART_OVERHEAD_BYTES", 256)

    async def stream_body():
        yield b'--abc\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\nContent-Type: image/png\r\n\r\n'
        for _ in range(5):
            yield b"X" * 400
        yield b"\r\n--abc--\r\n"

    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main_mod.app),
            base_url="http://test",
        ) as client:
            return await client.post(
                "/api/v1/predict",
                content=stream_body(),
                headers={
                    "Origin": "https://lung-ray.vercel.app",
                    "Content-Type": "multipart/form-data; boundary=abc",
                },
            )

    with caplog.at_level(logging.INFO, logger=main_mod.__name__):
        r = asyncio.run(send())
    assert r.status_code == 413
    assert r.headers.get("access-control-allow-origin") == "*"
    assert r.headers.get("access-control-expose-headers") == "X-Request-ID"
    rid = r.headers.get("x-request-id")
    assert rid
    assert r.json()["code"] == "UPLOAD_TOO_LARGE"
    assert "UPLOAD_TOO_LARGE" in r.json()["reasons"]

    http_logs = []
    for rec in caplog.records:
        try:
            payload = json.loads(rec.getMessage())
        except ValueError:
            continue
        if payload.get("event") == "http_request":
            http_logs.append(payload)
    assert any(log["request_id"] == rid and log["status_code"] == 413 for log in http_logs)
    assert not any(log["request_id"] == rid and log["status_code"] == 400 for log in http_logs)
