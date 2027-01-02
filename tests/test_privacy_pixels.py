"""Phase 2 tests: pixel redaction, EXIF stripping, MONOCHROME1, and 2nd-pass residual checks."""
from __future__ import annotations

import io
from typing import Any

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from src.safety.privacy_gate import DEFAULT_PROFILE_PATH, EmbeddedMedDeidGate, PrivacyStatus
from meddeid_vn.config import load_profile
from meddeid_vn.pixel import BoundingBox, OcrDetection

TEST_KEY = b"test-only-project-key-32-bytes-long!"
TEST_RECEIPT_KEY = b"test-only-receipt-key-32-bytes-long!"


class _StubOneShotOcr:
    """Detects a text box on pass 1 and sees clean pixels after black-box redaction."""

    def __init__(self, *, box: BoundingBox, confidence: float = 0.95, persistent: bool = False) -> None:
        self._box = box
        self._confidence = confidence
        self._persistent = persistent

    def detect(self, frame: np.ndarray) -> list[OcrDetection]:
        region = frame[self._box.y0 : self._box.y1, self._box.x0 : self._box.x1]
        if self._persistent or (region.size > 0 and int(np.max(region)) > 0):
            return [OcrDetection(text="BN NGUYEN VAN A", confidence=self._confidence, box=self._box)]
        return []


def _make_gate(ocr_engine: Any) -> EmbeddedMedDeidGate:
    return EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=ocr_engine,
    )


def _make_png_with_exif(arr: np.ndarray) -> bytes:
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[0x010E] = "PATIENT: NGUYEN VAN A CCCD 079200012345"
    buf = io.BytesIO()
    img.save(buf, format="PNG", exif=exif.tobytes())
    return buf.getvalue()


def test_raster_png_strips_exif_and_redacts_detected_region() -> None:
    arr = np.full((128, 128, 3), 200, dtype=np.uint8)
    raw = _make_png_with_exif(arr)
    assert b"079200012345" in raw

    box = BoundingBox(x0=10, y0=10, x1=60, y1=30)
    gate = _make_gate(_StubOneShotOcr(box=box, confidence=0.92))
    outcome = gate.process(raw)

    assert outcome.status is PrivacyStatus.CLEAN
    assert outcome.redacted_regions == 1
    assert outcome.sanitized_png_bytes is not None
    assert b"079200012345" not in outcome.sanitized_png_bytes
    with Image.open(io.BytesIO(outcome.sanitized_png_bytes)) as clean_img:
        assert len(clean_img.getexif()) == 0
        clean_arr = np.asarray(clean_img)
        assert int(clean_arr[15:25, 20:50].max()) == 0
        assert int(clean_arr[80:100, 80:100].mean()) == 200


def test_residual_text_or_low_confidence_quarantines_raster() -> None:
    arr = np.full((128, 128, 3), 180, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()

    box = BoundingBox(x0=10, y0=10, x1=50, y1=30)
    res_persistent = _make_gate(_StubOneShotOcr(box=box, persistent=True)).process(raw)
    assert res_persistent.status is PrivacyStatus.QUARANTINE
    assert res_persistent.sanitized_png_bytes is None
    assert "RESIDUAL_TEXT_SECOND_PASS" in res_persistent.reasons

    res_low_conf = _make_gate(_StubOneShotOcr(box=box, confidence=0.40)).process(raw)
    assert res_low_conf.status is PrivacyStatus.QUARANTINE
    assert res_low_conf.sanitized_png_bytes is None
    assert "LOW_OCR_CONFIDENCE" in res_low_conf.reasons


def test_dicom_monochrome1_inversion_and_redaction_count() -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("m1.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.Modality = "DX"
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Rows = 128
    ds.Columns = 128
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    arr = np.full((128, 128), 3000, dtype=np.uint16)
    arr[64:, :] = 500
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)

    box = BoundingBox(x0=8, y0=8, x1=48, y1=28)
    outcome = _make_gate(_StubOneShotOcr(box=box, confidence=0.95)).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.CLEAN
    assert outcome.redacted_regions == 1
    assert outcome.sanitized_png_bytes is not None
    with Image.open(io.BytesIO(outcome.sanitized_png_bytes)) as clean_img:
        gray = np.asarray(clean_img)[..., 0]
        # Under MONOCHROME1, lower raw value (bottom half) renders brighter than higher raw value (top half).
        assert float(gray[80:110, 80:110].mean()) > float(gray[15:45, 80:110].mean())
