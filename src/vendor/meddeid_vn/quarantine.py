"""Stage 5: fail-closed quarantine gate and end-to-end Stages 1-5 orchestrator."""

from __future__ import annotations

from collections.abc import Sequence

from pydicom.dataset import Dataset

from meddeid_vn.config import ProfileConfig
from meddeid_vn.crypto import (
    InvalidProjectKeyError,
    VRLengthError,
    apply_crypto_linkage,
    hash_case_id,
    validate_project_key,
)
from meddeid_vn.metadata import filter_metadata
from meddeid_vn.models import AuditRecord, PipelineResult, PipelineStatus, QuarantineReason
from meddeid_vn.pixel import OcrEngine, redact_burned_in_text
from meddeid_vn.validate import validate_dicom_output

ALLOWED_2D_MODALITIES = frozenset({"CR", "DX", "US", "XA", "RF", "MG", "SC", "OT"})


def evaluate_quarantine_gate(
    hashed_case_id: str,
    profile: ProfileConfig,
    reasons: Sequence[QuarantineReason],
) -> PipelineResult:
    """Single fail-closed decision choke point emitting CLEAN iff no reason fired."""
    deduped = list(dict.fromkeys(reasons))
    status = PipelineStatus.QUARANTINE if deduped else PipelineStatus.CLEAN
    return PipelineResult(
        hashed_case_id=hashed_case_id,
        profile_version=f"{profile.profile_id}@{profile.version}",
        status=status,
        reasons=deduped,
    )


def _audit(
    action: str,
    tag_category: str,
    hashed_case_id: str,
    profile_version: str,
    outcome: PipelineStatus,
    reason: QuarantineReason | None = None,
) -> AuditRecord:
    return AuditRecord(
        action=action,
        tag_category=tag_category,
        hashed_case_id=hashed_case_id,
        outcome=outcome,
        quarantine_reason=reason,
        profile_version=profile_version,
    )


def _extract_anchor(ds: Dataset) -> str | None:
    # Instance-scoped storage anchor (SOPInstanceUID first) so multiple instances
    # from the same patient never overwrite each other; PatientID pseudonym stays in Stage 2.
    for keyword in ("SOPInstanceUID", "StudyInstanceUID", "PatientID"):
        if keyword in ds:
            value = str(ds.get(keyword, "")).strip()
            if value:
                return value
    return None


def run_deid_pipeline(
    ds: Dataset,
    key: bytes,
    profile: ProfileConfig,
    ocr_engine: OcrEngine,
    strict_full_image: bool = False,
    run_dciodvfy: bool = False,
) -> tuple[Dataset | None, PipelineResult, list[AuditRecord]]:
    """Run Stages 1-5 fail-closed; returns (clean_dataset | None, result, phi_free_audits)."""
    profile_version = f"{profile.profile_id}@{profile.version}"
    audits: list[AuditRecord] = []
    reasons: list[QuarantineReason] = []

    try:
        valid_key = validate_project_key(key)
    except InvalidProjectKeyError:
        result = evaluate_quarantine_gate(
            "case_unkeyed",
            profile,
            [QuarantineReason.MISSING_OR_INVALID_KEY],
        )
        audits.append(
            _audit(
                "key_check",
                "crypto_key",
                result.hashed_case_id,
                profile_version,
                PipelineStatus.QUARANTINE,
                QuarantineReason.MISSING_OR_INVALID_KEY,
            )
        )
        return None, result, audits

    anchor = _extract_anchor(ds)
    if anchor is None:
        result = evaluate_quarantine_gate(
            "case_no_anchor",
            profile,
            [QuarantineReason.CORRUPT_INPUT],
        )
        audits.append(
            _audit(
                "ingest",
                "identifiers",
                result.hashed_case_id,
                profile_version,
                PipelineStatus.QUARANTINE,
                QuarantineReason.CORRUPT_INPUT,
            )
        )
        return None, result, audits

    hashed_case_id = hash_case_id(valid_key, anchor)
    modality = str(ds.get("Modality", "")).strip().upper()
    if modality not in ALLOWED_2D_MODALITIES:
        result = evaluate_quarantine_gate(
            hashed_case_id,
            profile,
            [QuarantineReason.UNSUPPORTED_MODALITY],
        )
        audits.append(
            _audit(
                "ingest",
                "modality",
                hashed_case_id,
                profile_version,
                PipelineStatus.QUARANTINE,
                QuarantineReason.UNSUPPORTED_MODALITY,
            )
        )
        return None, result, audits

    # Stage 1: Metadata whitelist
    filtered_ds, meta_report = filter_metadata(ds, profile)
    reasons.extend(meta_report.quarantine_reasons)
    stage1_reason = meta_report.quarantine_reasons[0] if meta_report.quarantine_reasons else None
    audits.append(
        _audit(
            "metadata_whitelist",
            "metadata",
            hashed_case_id,
            profile_version,
            PipelineStatus.QUARANTINE if stage1_reason else PipelineStatus.CLEAN,
            stage1_reason,
        )
    )

    # Stage 2: Crypto longitudinal linkage
    try:
        crypto_ds, _ = apply_crypto_linkage(filtered_ds, valid_key, profile)
        audits.append(
            _audit(
                "crypto_linkage",
                "identifiers_and_uids",
                hashed_case_id,
                profile_version,
                PipelineStatus.CLEAN,
            )
        )
    except InvalidProjectKeyError:
        reasons.append(QuarantineReason.MISSING_OR_INVALID_KEY)
        audits.append(
            _audit(
                "crypto_linkage",
                "crypto_key",
                hashed_case_id,
                profile_version,
                PipelineStatus.QUARANTINE,
                QuarantineReason.MISSING_OR_INVALID_KEY,
            )
        )
        result = evaluate_quarantine_gate(hashed_case_id, profile, reasons)
        return None, result, audits
    except VRLengthError:
        reasons.append(QuarantineReason.VR_LENGTH_OVERFLOW)
        audits.append(
            _audit(
                "crypto_linkage",
                "vr_bounds",
                hashed_case_id,
                profile_version,
                PipelineStatus.QUARANTINE,
                QuarantineReason.VR_LENGTH_OVERFLOW,
            )
        )
        result = evaluate_quarantine_gate(hashed_case_id, profile, reasons)
        return None, result, audits
    except (ValueError, OverflowError):
        reasons.append(QuarantineReason.CORRUPT_INPUT)
        audits.append(
            _audit(
                "crypto_linkage",
                "dates_or_uids",
                hashed_case_id,
                profile_version,
                PipelineStatus.QUARANTINE,
                QuarantineReason.CORRUPT_INPUT,
            )
        )
        result = evaluate_quarantine_gate(hashed_case_id, profile, reasons)
        return None, result, audits

    # Stage 3: Pixel burn-in redaction + mandatory 2nd-pass OCR
    pixel_ds, pixel_report = redact_burned_in_text(
        crypto_ds,
        profile,
        ocr_engine,
        strict_full_image=strict_full_image,
    )
    if pixel_ds is not None:
        pixel_ds._meddeid_redacted_boxes = tuple(pixel_report.redacted_boxes)
        try:
            pixel_ds._meddeid_pixel_shape = (int(ds.Rows), int(ds.Columns))
        except Exception:
            pixel_ds._meddeid_pixel_shape = None
    reasons.extend(pixel_report.quarantine_reasons)
    stage3_reason = pixel_report.quarantine_reasons[0] if pixel_report.quarantine_reasons else None
    audits.append(
        _audit(
            "pixel_redaction",
            "pixel_burn_in",
            hashed_case_id,
            profile_version,
            PipelineStatus.QUARANTINE if stage3_reason else PipelineStatus.CLEAN,
            stage3_reason,
        )
    )

    # Stage 4: Structural validation
    val_report = validate_dicom_output(ds, pixel_ds, run_dciodvfy=run_dciodvfy)
    reasons.extend(val_report.quarantine_reasons)
    stage4_reason = val_report.quarantine_reasons[0] if val_report.quarantine_reasons else None
    audits.append(
        _audit(
            "structural_validation",
            "dicom_file",
            hashed_case_id,
            profile_version,
            PipelineStatus.QUARANTINE if stage4_reason else PipelineStatus.CLEAN,
            stage4_reason,
        )
    )

    # Stage 5: Fail-closed gate
    result = evaluate_quarantine_gate(hashed_case_id, profile, reasons)
    if result.status is PipelineStatus.QUARANTINE:
        return None, result, audits
    return pixel_ds, result, audits
