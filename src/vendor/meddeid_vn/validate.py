"""Stage 4: in-memory DICOM re-read and structural integrity validation."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset
from pydicom.tag import Tag

from meddeid_vn.models import QuarantineReason

PATIENT_IDENTITY_REMOVED_TAG = Tag(0x0012, 0x0062)
DEIDENTIFICATION_METHOD_TAG = Tag(0x0012, 0x0063)


class ValidationReport(BaseModel):
    """PHI-free summary of Stage 4 structural DICOM validation."""

    model_config = ConfigDict(extra="forbid")

    readable: bool = False
    pixel_shape_preserved: bool = False
    photometric_preserved: bool = False
    transfer_syntax_preserved: bool = False
    markers_present: bool = False
    dciodvfy_executed: bool = False
    dciodvfy_passed: bool | None = None
    quarantine_reasons: list[QuarantineReason] = Field(default_factory=list)


def _fail(report: ValidationReport) -> None:
    if QuarantineReason.VALIDATION_FAILED not in report.quarantine_reasons:
        report.quarantine_reasons.append(QuarantineReason.VALIDATION_FAILED)


def _check_dciodvfy(raw_bytes: bytes, report: ValidationReport) -> None:
    binary = shutil.which("dciodvfy")
    if binary is None:
        return
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".dcm", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        proc = subprocess.run(
            [binary, str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        report.dciodvfy_executed = True
        report.dciodvfy_passed = proc.returncode == 0
        if proc.returncode != 0:
            _fail(report)
    except Exception:
        report.dciodvfy_executed = True
        report.dciodvfy_passed = False
        _fail(report)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def validate_dicom_output(
    original: Dataset,
    candidate: Dataset,
    run_dciodvfy: bool = False,
) -> ValidationReport:
    """Validate serialized DICOM round-trip, pixel shape, markers, and transfer syntax."""
    report = ValidationReport()

    buffer = io.BytesIO()
    try:
        dcmwrite(buffer, candidate, enforce_file_format=True)
        raw_bytes = buffer.getvalue()
        reread = dcmread(io.BytesIO(raw_bytes))
        report.readable = True
    except Exception:
        _fail(report)
        return report

    orig_meta = getattr(original, "file_meta", None)
    new_meta = getattr(reread, "file_meta", None)
    orig_ts = str(orig_meta.get("TransferSyntaxUID", "")) if orig_meta else ""
    new_ts = str(new_meta.get("TransferSyntaxUID", "")) if new_meta else ""
    report.transfer_syntax_preserved = (orig_ts == new_ts) if orig_ts else bool(new_ts)
    if not report.transfer_syntax_preserved:
        _fail(report)

    orig_photo = str(original.get("PhotometricInterpretation", "")).strip()
    new_photo = str(reread.get("PhotometricInterpretation", "")).strip()
    report.photometric_preserved = orig_photo == new_photo
    if not report.photometric_preserved:
        _fail(report)

    if "PixelData" in original:
        try:
            orig_arr = original.pixel_array
            new_arr = reread.pixel_array
            report.pixel_shape_preserved = (
                orig_arr.shape == new_arr.shape and orig_arr.dtype == new_arr.dtype
            )
        except Exception:
            report.pixel_shape_preserved = False
    else:
        report.pixel_shape_preserved = "PixelData" not in reread
    if not report.pixel_shape_preserved:
        _fail(report)

    has_removed = (
        PATIENT_IDENTITY_REMOVED_TAG in reread
        and str(reread[PATIENT_IDENTITY_REMOVED_TAG].value).strip() == "YES"
    )
    has_method = (
        DEIDENTIFICATION_METHOD_TAG in reread
        and bool(str(reread[DEIDENTIFICATION_METHOD_TAG].value).strip())
    )
    report.markers_present = has_removed and has_method
    if not report.markers_present:
        _fail(report)

    if run_dciodvfy:
        _check_dciodvfy(raw_bytes, report)

    return report
