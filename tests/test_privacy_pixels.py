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


def _make_gate(ocr_engine: Any, *, low_confidence_action: str | None = None) -> EmbeddedMedDeidGate:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    if low_confidence_action is not None:
        profile = profile.model_copy(
            update={"quarantine": profile.quarantine.model_copy(update={"low_confidence_action": low_confidence_action})}
        )
    return EmbeddedMedDeidGate(
        profile=profile,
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


def test_low_confidence_audit_mode_redacts_and_returns_clean() -> None:
    arr = np.full((128, 128, 3), 180, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()

    box = BoundingBox(x0=10, y0=10, x1=50, y1=30)
    res_low_conf = _make_gate(_StubOneShotOcr(box=box, confidence=0.40)).process(raw)
    assert res_low_conf.status is PrivacyStatus.CLEAN
    assert res_low_conf.redacted_regions == 1
    assert res_low_conf.sanitized_png_bytes is not None
    with Image.open(io.BytesIO(res_low_conf.sanitized_png_bytes)) as clean_img:
        clean_arr = np.asarray(clean_img)
        assert int(clean_arr[10:30, 10:50].max()) == 0
    assert res_low_conf.audit_records[0].get("low_confidence_audited") is True


def test_low_confidence_quarantine_mode_still_blocks() -> None:
    arr = np.full((128, 128, 3), 180, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()

    box = BoundingBox(x0=10, y0=10, x1=50, y1=30)
    res = _make_gate(_StubOneShotOcr(box=box, confidence=0.40), low_confidence_action="quarantine").process(raw)
    assert res.status is PrivacyStatus.QUARANTINE
    assert res.sanitized_png_bytes is None
    assert "LOW_OCR_CONFIDENCE" in res.reasons


def test_persistent_residual_text_still_quarantines_raster() -> None:
    arr = np.full((128, 128, 3), 180, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()

    box = BoundingBox(x0=10, y0=10, x1=50, y1=30)
    res_persistent = _make_gate(_StubOneShotOcr(box=box, persistent=True)).process(raw)
    assert res_persistent.status is PrivacyStatus.QUARANTINE
    assert res_persistent.sanitized_png_bytes is None
    assert "RESIDUAL_TEXT_SECOND_PASS" in res_persistent.reasons


class _TwoStageRevealOcr:
    """Pass 1 finds box1; after box1 is zeroed, pass 2 discovers box2; pass 3 is clean."""

    def __init__(self, box1: BoundingBox, box2: BoundingBox) -> None:
        self._box1 = box1
        self._box2 = box2

    def detect(self, frame: np.ndarray) -> list[OcrDetection]:
        r1 = frame[self._box1.y0 : self._box1.y1, self._box1.x0 : self._box1.x1]
        if r1.size > 0 and int(np.max(r1)) > 0:
            return [OcrDetection(text="PORTABLE", confidence=0.95, box=self._box1)]
        r2 = frame[self._box2.y0 : self._box2.y1, self._box2.x0 : self._box2.x1]
        if r2.size > 0 and int(np.max(r2)) > 0:
            return [OcrDetection(text="↑", confidence=0.85, box=self._box2)]
        return []


def test_recoverable_second_pass_detection_clears_after_bounded_repair() -> None:
    arr = np.full((128, 128, 3), 180, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()

    b1 = BoundingBox(x0=8, y0=8, x1=32, y1=28)
    b2 = BoundingBox(x0=8, y0=80, x1=32, y1=100)
    outcome = _make_gate(_TwoStageRevealOcr(b1, b2)).process(raw)
    assert outcome.status is PrivacyStatus.CLEAN
    assert outcome.redacted_regions == 2
    assert outcome.sanitized_png_bytes is not None
    with Image.open(io.BytesIO(outcome.sanitized_png_bytes)) as clean_img:
        clean_arr = np.asarray(clean_img)
        assert int(clean_arr[8:28, 8:32].max()) == 0
        assert int(clean_arr[80:100, 8:32].max()) == 0


def test_excessive_redacted_area_quarantines_raster() -> None:
    arr = np.full((128, 128, 3), 180, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()

    huge_box = BoundingBox(x0=10, y0=10, x1=100, y1=100)  # > 49% of frame (> 25% cap)
    outcome = _make_gate(_StubOneShotOcr(box=huge_box, confidence=0.95)).process(raw)
    assert outcome.status is PrivacyStatus.QUARANTINE
    assert outcome.sanitized_png_bytes is None
    assert "VALIDATION_FAILED" in outcome.reasons


def test_animated_multiframe_raster_is_quarantined() -> None:
    f1 = Image.new("RGB", (64, 64), (100, 100, 100))
    f2 = Image.new("RGB", (64, 64), (150, 150, 150))
    buf = io.BytesIO()
    f1.save(buf, format="WEBP", save_all=True, append_images=[f2], duration=100, loop=0)
    outcome = _make_gate(_StubOneShotOcr(box=BoundingBox(x0=0, y0=0, x1=10, y1=10))).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.QUARANTINE
    assert outcome.sanitized_png_bytes is None
    assert "UNSUPPORTED_MODALITY" in outcome.reasons


def test_boolean_quarantine_numeric_fields_are_rejected() -> None:
    import pytest
    from pydantic import ValidationError
    from meddeid_vn.config import QuarantineConfig

    with pytest.raises(ValidationError):
        QuarantineConfig(
            ocr_confidence_threshold=0.75,
            require_second_pass_ocr=True,
            quarantine_on_unknown_review_tag=True,
            max_redacted_area_ratio=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        QuarantineConfig(
            ocr_confidence_threshold=0.75,
            require_second_pass_ocr=True,
            quarantine_on_unknown_review_tag=True,
            max_repair_passes=True,  # type: ignore[arg-type]
        )


def test_out_of_bounds_zero_area_ocr_box_quarantines_raster() -> None:
    class _DegenerateBoxOcr:
        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            return [OcrDetection(text="PHI", confidence=0.95, box=BoundingBox(x0=500, y0=500, x1=520, y1=520))]

    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (180, 180, 180)).save(buf, format="PNG")
    outcome = _make_gate(_DegenerateBoxOcr()).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.QUARANTINE
    assert outcome.sanitized_png_bytes is None
    assert "VALIDATION_FAILED" in outcome.reasons


def test_receipt_invalidated_when_effective_policy_changes() -> None:
    import pytest
    from src.safety.privacy_gate import PrivacyGateError

    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (180, 180, 180)).save(buf, format="PNG")
    png = buf.getvalue()
    ocr = _StubOneShotOcr(box=BoundingBox(x0=10, y0=10, x1=20, y1=20), confidence=0.95)
    audit_gate = _make_gate(ocr, low_confidence_action="audit")
    strict_gate = _make_gate(ocr, low_confidence_action="quarantine")
    outcome = audit_gate.process(png)
    assert outcome.status is PrivacyStatus.CLEAN and outcome.sanitized_png_bytes is not None
    receipt = audit_gate.issue_receipt(
        sanitized_sha256=outcome.sanitized_sha256 or "",
        pseudonym_id=outcome.pseudonym_id,
        input_format=outcome.input_format,
        redacted_regions=outcome.redacted_regions,
    )
    with pytest.raises(PrivacyGateError) as exc:
        strict_gate.verify_receipt(receipt, outcome.sanitized_png_bytes)
    assert "RECEIPT_POLICY_MISMATCH" in exc.value.reason_codes


def test_skip_redundant_second_pass_when_pass1_clean_and_verify_when_modified() -> None:
    class _CountingOcr:
        def __init__(self, box: BoundingBox | None = None) -> None:
            self._box = box
            self.calls = 0

        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            self.calls += 1
            if self._box is None:
                return []
            region = frame[self._box.y0 : self._box.y1, self._box.x0 : self._box.x1]
            if region.size > 0 and int(np.max(region)) > 0:
                return [OcrDetection(text="MARKER", confidence=0.95, box=self._box)]
            return []

    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (180, 180, 180)).save(buf, format="PNG")
    png = buf.getvalue()

    clean_ocr = _CountingOcr(box=None)
    assert _make_gate(clean_ocr).process(png).status is PrivacyStatus.CLEAN
    assert clean_ocr.calls == 1

    dirty_ocr = _CountingOcr(box=BoundingBox(x0=10, y0=10, x1=40, y1=30))
    assert _make_gate(dirty_ocr).process(png).status is PrivacyStatus.CLEAN
    assert dirty_ocr.calls == 2


def test_oversized_raster_is_aspect_preserving_downscaled_to_1024() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (2400, 1200), (140, 140, 140)).save(buf, format="PNG")
    outcome = _make_gate(_StubOneShotOcr(box=BoundingBox(x0=10, y0=10, x1=20, y1=20))).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.CLEAN
    assert outcome.sanitized_png_bytes is not None
    with Image.open(io.BytesIO(outcome.sanitized_png_bytes)) as img:
        assert max(img.size) <= 1024
        assert img.size == (1024, 512)


def test_dicom_monochrome1_post_render_catches_inversion_only_text() -> None:
    class _RenderedOnlyOcr:
        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            # Only fires on rendered RGB uint8 where bottom half is brighter than top half.
            if frame.ndim == 3 and float(frame[80:110, 80:110, 0].mean()) > float(frame[15:45, 80:110, 0].mean()):
                region = frame[80:100, 20:50]
                if region.size > 0 and int(np.max(region)) > 0:
                    return [OcrDetection(text="INV_PHI", confidence=0.90, box=BoundingBox(x0=20, y0=80, x1=50, y1=100))]
            return []

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("m1_inv.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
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

    outcome = _make_gate(_RenderedOnlyOcr()).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.CLEAN
    assert outcome.redacted_regions == 1
    assert outcome.sanitized_png_bytes is not None
    with Image.open(io.BytesIO(outcome.sanitized_png_bytes)) as img:
        clean_arr = np.asarray(img)
        assert int(clean_arr[80:100, 20:50].max()) == 0


def test_dicom_cumulative_pass1_and_post_render_area_cap_quarantines() -> None:
    class _SplitStageOcr:
        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            # Pass 1 (2D uint16): top strip (~16% of 128x128 after 6px pad)
            if frame.ndim == 2:
                r1 = frame[0:15, 0:128]
                if r1.size > 0 and int(np.max(r1)) > 0:
                    return [OcrDetection(text="TOP", confidence=0.95, box=BoundingBox(x0=0, y0=0, x1=128, y1=15))]
                return []
            # Post-render (3D RGB uint8 MONOCHROME1): bottom strip (~16% after 6px pad -> cumulative ~32% > 25%)
            r2 = frame[113:128, 0:128]
            if r2.size > 0 and int(np.max(r2)) > 0:
                return [OcrDetection(text="BOT", confidence=0.95, box=BoundingBox(x0=0, y0=113, x1=128, y1=128))]
            return []

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("m1_cap.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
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

    outcome = _make_gate(_SplitStageOcr()).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.QUARANTINE
    assert outcome.sanitized_png_bytes is None
    assert "VALIDATION_FAILED" in outcome.reasons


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


def test_dicom_second_pass_executed_false_when_pass1_clean() -> None:
    from meddeid_vn.pixel import redact_burned_in_text

    class _SwitchOcr:
        def __init__(self, box: BoundingBox | None) -> None:
            self._box = box

        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            if self._box is None:
                return []
            region = frame[self._box.y0 : self._box.y1, self._box.x0 : self._box.x1]
            if region.size > 0 and int(np.max(region)) > 0:
                return [OcrDetection(text="PHI", confidence=0.95, box=self._box)]
            return []

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("sp2.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.Modality = "DX"
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Rows = 128
    ds.Columns = 128
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = np.full((128, 128), 1000, dtype=np.uint16).tobytes()

    profile = load_profile(DEFAULT_PROFILE_PATH)
    _, clean_report = redact_burned_in_text(ds, profile, _SwitchOcr(box=None))
    assert clean_report.second_pass_executed is False
    assert clean_report.redacted_boxes == []

    _, dirty_report = redact_burned_in_text(ds, profile, _SwitchOcr(box=BoundingBox(x0=4, y0=4, x1=24, y1=16)))
    assert dirty_report.second_pass_executed is True
    assert len(dirty_report.redacted_boxes) == 1


def test_dicom_cumulative_redaction_cap_counts_already_zero_pixels_inside_stage3_box() -> None:
    class _ZeroOverlapOcr:
        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            # Stage 3 (2D): box covers top 24 rows (~23% with +6px pad = 30/128), ALL already zero in input!
            if frame.ndim == 2:
                # Only fire once (when bottom half is present and we haven't already redacted below y=24)
                if not hasattr(self, "_seen_2d"):
                    self._seen_2d = True
                    return [OcrDetection(text="ZERO_PHI", confidence=0.95, box=BoundingBox(x0=0, y0=0, x1=128, y1=24))]
                return []
            # Post-render (RGB MONOCHROME1): bottom strip covers ~10% more -> total ~33% > 25%.
            r2 = frame[118:128, 0:128]
            if r2.size > 0 and int(np.max(r2)) > 0:
                return [OcrDetection(text="BOT_PHI", confidence=0.95, box=BoundingBox(x0=0, y0=118, x1=128, y1=128))]
            return []

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("m1_zero_cap.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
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
    # Entire Stage-3 redacted region (including +6px pad rows 0..30) is already zero in the input!
    arr[0:32, :] = 0
    arr[64:, :] = 500
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)

    outcome = _make_gate(_ZeroOverlapOcr()).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.QUARANTINE
    assert outcome.sanitized_png_bytes is None
    assert "VALIDATION_FAILED" in outcome.reasons


def test_oversized_raster_native_border_ocr_catches_small_text_missed_after_downscale() -> None:
    class _NativeStripOnlyOcr:
        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            # Only fires on native top/bottom border tiles (height 185 = ceil(1536 * 0.12), width <= 800).
            if frame.shape[1] <= 800 and frame.shape[0] == 185:
                return [OcrDetection(text="TINY_PHI", confidence=0.95, box=BoundingBox(x0=40, y0=20, x1=120, y1=50))]
            return []

    buf = io.BytesIO()
    Image.new("RGB", (2048, 1536), (180, 180, 180)).save(buf, format="PNG")
    outcome = _make_gate(_NativeStripOnlyOcr()).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.CLEAN
    assert outcome.redacted_regions >= 1
    assert outcome.sanitized_png_bytes is not None
    with Image.open(io.BytesIO(outcome.sanitized_png_bytes)) as img:
        assert img.size == (1024, 768)
        arr = np.asarray(img)
        # Mapped top-left region (x=20..60, y=10..25 at 0.5x scale) must be zeroed.
        assert int(arr[12:23, 22:58].max()) == 0


def test_dicom_unwindowed_monochrome2_enforces_25pct_cap_after_downscale() -> None:
    # 2000x1003 unwindowed MONOCHROME2: box y=0..250 (raw 0..244 + 6px pad) is 250/1003=24.925% (<=25%) at native.
    # After downscaling to 1024x514, ceil(250 * 514 / 1003) = 129 -> 129/514 = 25.097% (>25%) -> MUST QUARANTINE.
    class _NearCapOcr:
        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            r = frame[0:244, :]
            if r.size > 0 and int(np.max(r)) > 0:
                return [OcrDetection(text="NEAR_CAP", confidence=0.95, box=BoundingBox(x0=0, y0=0, x1=2000, y1=244))]
            return []

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("m2_cap.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.Modality = "DX"
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Rows = 1003
    ds.Columns = 2000
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = np.full((1003, 2000), 1000, dtype=np.uint16).tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)

    outcome = _make_gate(_NearCapOcr()).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.QUARANTINE
    assert outcome.sanitized_png_bytes is None
    assert "VALIDATION_FAILED" in outcome.reasons


def test_oversized_raster_native_border_tiles_stay_at_most_800px_and_overlap() -> None:
    seen_shapes: list[tuple[int, int]] = []

    class _TiledBorderOcr:
        def detect(self, frame: np.ndarray) -> list[OcrDetection]:
            h, w = int(frame.shape[0]), int(frame.shape[1])
            seen_shapes.append((h, w))
            # Only detect text straddling x=800 when the tile covers [704, 1504] intact (width 800).
            if h == 216 and w == 800 and int(frame[20:40, 80:120].max()) > 0:
                # Marker placed at native x=784..824, which inside the second tile (x_off=704) is x=80..120.
                return [OcrDetection(text="SEAM_PHI", confidence=0.95, box=BoundingBox(x0=80, y0=20, x1=120, y1=40))]
            return []

    canvas = np.full((1800, 2400, 3), 180, dtype=np.uint8)
    # Paint bright patch only inside native x=784..824, y=20..40 so only the overlapping tile catches it cleanly.
    canvas[20:40, 784:824] = 250
    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="PNG")

    outcome = _make_gate(_TiledBorderOcr()).process(buf.getvalue())
    assert outcome.status is PrivacyStatus.CLEAN
    assert outcome.redacted_regions >= 1
    assert outcome.sanitized_png_bytes is not None
    # Every native border tile (excluding the final full downscaled 1024px image) must be <= 800px.
    native_tile_shapes = [s for s in seen_shapes if max(s) != 1024]
    assert native_tile_shapes
    assert all(max(h, w) <= 800 for h, w in native_tile_shapes)
    with Image.open(io.BytesIO(outcome.sanitized_png_bytes)) as img:
        arr = np.asarray(img)
        # Verify the seam region mapped to 1024x768 (x=784..824 -> 334..352, y=20..40 -> 8..17) is zeroed.
        assert int(arr[10:15, 336:350].max()) == 0
