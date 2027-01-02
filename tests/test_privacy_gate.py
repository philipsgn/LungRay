"""Phase 2 tests: fail-closed PrivacyGate contract, modality gating, keys, and receipts."""
from __future__ import annotations

import io
import time

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from app.backend.services import LungRayService
from src.safety.privacy_gate import (
    DEFAULT_ONNX_PATH,
    DEFAULT_PROFILE_PATH,
    EmbeddedMedDeidGate,
    PrivacyGateError,
    PrivacyStatus,
    detect_upload_format,
)
from meddeid_vn.config import load_profile
from meddeid_vn.pixel import NoOpOcrEngine

TEST_KEY = b"test-only-project-key-32-bytes-long!"
TEST_RECEIPT_KEY = b"test-only-receipt-key-32-bytes-long!"


def _make_dicom_bytes(
    *,
    modality: str = "CR",
    rows: int = 128,
    cols: int = 128,
    frames: int = 1,
    patient_name: str = "NGUYEN^VAN^AN",
    patient_id: str = "BN-079200012345",
    photometric: str = "MONOCHROME2",
) -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("sample.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.Modality = modality
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.AccessionNumber = "ACC-99999"
    ds.StudyDate = "20261115"
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    if frames > 1:
        ds.NumberOfFrames = frames
        arr = np.full((frames, rows, cols), 1000, dtype=np.uint16)
    else:
        arr = np.linspace(100, 3000, rows * cols, dtype=np.uint16).reshape((rows, cols))
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def _build_gate(ocr_engine=None) -> EmbeddedMedDeidGate:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    return EmbeddedMedDeidGate(
        profile=profile,
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=ocr_engine or NoOpOcrEngine(),
    )


def test_detect_upload_format_uses_magic_bytes_not_extension() -> None:
    dcm = _make_dicom_bytes()
    assert detect_upload_format(dcm) == "dicom"
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 120, 120)).save(buf, format="PNG")
    assert detect_upload_format(buf.getvalue()) == "png"
    assert detect_upload_format(b"not an image") == "unknown"


def test_clean_cr_and_dx_dicom_produce_metadata_free_png() -> None:
    gate = _build_gate()
    for modality in ("CR", "DX"):
        raw = _make_dicom_bytes(modality=modality)
        outcome = gate.process(raw)
        assert outcome.status is PrivacyStatus.CLEAN
        assert outcome.input_format == "dicom"
        assert outcome.pseudonym_id.startswith("case_")
        assert outcome.sanitized_png_bytes is not None
        assert outcome.sanitized_png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert b"NGUYEN" not in outcome.sanitized_png_bytes
        assert b"079200012345" not in outcome.sanitized_png_bytes


@pytest.mark.parametrize("bad_modality", ["CT", "MR", "US", "MG", "XA", "RF", "SC", "OT"])
def test_non_cxr_modalities_are_quarantined_with_zero_pixels(bad_modality: str) -> None:
    gate = _build_gate()
    outcome = gate.process(_make_dicom_bytes(modality=bad_modality))
    assert outcome.status is PrivacyStatus.QUARANTINE
    assert outcome.sanitized_png_bytes is None
    assert "UNSUPPORTED_MODALITY" in outcome.reasons


def test_multiframe_and_corrupt_dicom_are_quarantined() -> None:
    gate = _build_gate()
    multi = gate.process(_make_dicom_bytes(modality="CR", frames=3))
    assert multi.status is PrivacyStatus.QUARANTINE
    assert multi.sanitized_png_bytes is None
    assert "UNSUPPORTED_MODALITY" in multi.reasons

    corrupt = b"\x00" * 128 + b"DICM" + b"\xff" * 64
    res = gate.process(corrupt)
    assert res.status is PrivacyStatus.QUARANTINE
    assert res.sanitized_png_bytes is None
    assert set(res.reasons) & {"CORRUPT_INPUT", "UNSUPPORTED_MODALITY"}


def test_raw_dicom_bypass_removed_from_lungray_service() -> None:
    dcm = _make_dicom_bytes(modality="CR")
    with pytest.raises(ValueError, match="PrivacyGate"):
        LungRayService._decode_uploaded_image(dcm)


def test_unknown_format_and_oversized_upload_return_controlled_errors() -> None:
    gate = _build_gate()
    with pytest.raises(PrivacyGateError) as exc_fmt:
        gate.process(b"arbitrary-bytes")
    assert exc_fmt.value.http_status == 415
    assert exc_fmt.value.error_code == "UNSUPPORTED_FORMAT"

    tiny_gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=NoOpOcrEngine(),
        max_upload_bytes=16,
    )
    with pytest.raises(PrivacyGateError) as exc_size:
        tiny_gate.process(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    assert exc_size.value.http_status == 413
    assert exc_size.value.error_code == "UPLOAD_TOO_LARGE"


def test_missing_or_weak_project_key_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEDDEID_K_PROJECT", raising=False)
    monkeypatch.delenv("LUNGRAY_ALLOW_DEV_EPHEMERAL_PRIVACY_KEY", raising=False)
    monkeypatch.setenv("LUNGRAY_ENV", "production")
    gate = EmbeddedMedDeidGate.from_env(onnx_path=DEFAULT_ONNX_PATH, ocr_engine=NoOpOcrEngine())
    assert gate.is_ready is False
    with pytest.raises(PrivacyGateError) as exc:
        gate.process(_make_dicom_bytes())
    assert exc.value.http_status == 503
    assert exc.value.error_code == "PRIVACY_UNAVAILABLE"

    monkeypatch.setenv("MEDDEID_K_PROJECT", "replace-with-secret-key")
    weak_gate = EmbeddedMedDeidGate.from_env(onnx_path=DEFAULT_ONNX_PATH, ocr_engine=NoOpOcrEngine())
    assert weak_gate.is_ready is False


def test_receipt_binding_and_tamper_resistance() -> None:
    gate = _build_gate()
    outcome = gate.process(_make_dicom_bytes())
    assert outcome.sanitized_png_bytes is not None and outcome.sanitized_sha256 is not None

    receipt = gate.issue_receipt(
        sanitized_sha256=outcome.sanitized_sha256,
        pseudonym_id=outcome.pseudonym_id,
        input_format=outcome.input_format,
        redacted_regions=outcome.redacted_regions,
        study_id="study-123",
        ttl_seconds=60,
    )
    verified = gate.verify_receipt(receipt, outcome.sanitized_png_bytes, expected_study_id="study-123")
    assert verified["pid"] == outcome.pseudonym_id

    # Modified bytes must fail digest verification.
    with pytest.raises(PrivacyGateError) as exc_dig:
        gate.verify_receipt(receipt, outcome.sanitized_png_bytes + b"\x00")
    assert exc_dig.value.http_status == 422

    # Wrong study must fail binding verification.
    with pytest.raises(PrivacyGateError) as exc_sid:
        gate.verify_receipt(receipt, outcome.sanitized_png_bytes, expected_study_id="study-other")
    assert exc_sid.value.http_status == 422

    # Tampered signature must fail.
    with pytest.raises(PrivacyGateError):
        gate.verify_receipt(receipt[:-2] + "AA", outcome.sanitized_png_bytes)

    # Expired receipt must fail.
    expired = gate.issue_receipt(
        sanitized_sha256=outcome.sanitized_sha256,
        pseudonym_id=outcome.pseudonym_id,
        input_format=outcome.input_format,
        redacted_regions=0,
        ttl_seconds=1,
    )
    time.sleep(1.1)
    with pytest.raises(PrivacyGateError):
        gate.verify_receipt(expired, outcome.sanitized_png_bytes)
