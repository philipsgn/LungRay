"""Phase 5 E2E tests: real HybridBurnInOcrEngine (ONNX v3 + RapidOCR 2-pass) + RSNA DICOM."""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pydicom
import pytest
from PIL import Image, ImageDraw
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from src.safety.privacy_gate import (
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_ONNX_PATH,
    DEFAULT_PROFILE_PATH,
    EmbeddedMedDeidGate,
    PrivacyStatus,
)

TEST_KEY = "e2e-real-ocr-project-key-32-bytes!!!"


@pytest.fixture(scope="module")
def real_gate(monkeypatch_module=None):
    import os
    prev = os.environ.get("MEDDEID_K_PROJECT")
    os.environ["MEDDEID_K_PROJECT"] = TEST_KEY
    gate = EmbeddedMedDeidGate.from_env(
        profile_path=DEFAULT_PROFILE_PATH,
        onnx_path=DEFAULT_ONNX_PATH,
        model_card_path=DEFAULT_MODEL_CARD_PATH,
    )
    assert gate.is_ready, "Real HybridBurnInOcrEngine failed to initialize"
    try:
        yield gate
    finally:
        gate.close()
        if prev is None:
            os.environ.pop("MEDDEID_K_PROJECT", None)
        else:
            os.environ["MEDDEID_K_PROJECT"] = prev


def _synthetic_cxr_with_text_dicom(*, modality: str = "CR", text: str = "BN: NGUYEN VAN AN 079200012345") -> bytes:
    canvas = Image.new("L", (512, 512), color=30)
    draw = ImageDraw.Draw(canvas)
    # Draw simplified thoracic brightness fields plus bright burned-in PHI text header.
    draw.ellipse((90, 90, 422, 430), fill=95)
    draw.ellipse((125, 130, 240, 360), fill=45)
    draw.ellipse((272, 130, 387, 360), fill=45)
    draw.text((20, 18), text, fill=255)
    arr = np.asarray(canvas, dtype=np.uint8)

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("synthetic_vn.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.Modality = modality
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientName = "NGUYEN^VAN^AN"
    ds.PatientID = "CCCD-079200012345"
    ds.AccessionNumber = "ACC-SYNTH-001"
    ds.StudyDate = "20261201"
    ds.Rows, ds.Columns = 512, 512
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def test_real_ocr_redacts_synthetic_vietnamese_cr_dicom(real_gate: EmbeddedMedDeidGate) -> None:
    raw = _synthetic_cxr_with_text_dicom(modality="CR")
    t0 = time.perf_counter()
    outcome = real_gate.process(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[E2E synthetic CR] status={outcome.status.value} redacted={outcome.redacted_regions} reasons={outcome.reasons} ms={elapsed_ms:.1f}")
    # Fail-closed contract: either CLEAN with redacted pixels & zero raw PHI strings,
    # or QUARANTINE if residual text / low confidence was flagged (zero leaked pixels).
    if outcome.status is PrivacyStatus.CLEAN:
        assert outcome.sanitized_png_bytes is not None
        assert outcome.redacted_regions >= 1
        assert b"NGUYEN" not in outcome.sanitized_png_bytes
        assert b"079200012345" not in outcome.sanitized_png_bytes
    else:
        assert outcome.status is PrivacyStatus.QUARANTINE
        assert outcome.sanitized_png_bytes is None
        assert len(outcome.reasons) >= 1


def test_real_rsna_compressed_dicom_passes_or_quarantines_safely(real_gate: EmbeddedMedDeidGate) -> None:
    sample_dir = Path(__file__).resolve().parents[1] / "test_samples" / "04_rsna_pneumonia"
    sample_path = next(sample_dir.glob("*.dcm"), None)
    if sample_path is None:
        pytest.skip("No RSNA DICOM sample available.")
    raw = sample_path.read_bytes()
    t0 = time.perf_counter()
    outcome = real_gate.process(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[E2E real RSNA JPEG-Baseline CR] status={outcome.status.value} redacted={outcome.redacted_regions} reasons={outcome.reasons} ms={elapsed_ms:.1f}")
    assert outcome.status in (PrivacyStatus.CLEAN, PrivacyStatus.QUARANTINE)
    if outcome.status is PrivacyStatus.CLEAN:
        assert outcome.sanitized_png_bytes is not None
        assert outcome.sanitized_png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    else:
        assert outcome.sanitized_png_bytes is None
