"""PHI-free pipeline outcome and audit models enforcing fail-closed invariants."""

from __future__ import annotations

try:
    from enum import StrEnum
except ImportError:  # Python 3.10 compatibility for local verify.ps1
    from enum import Enum

    class StrEnum(str, Enum):  # type: ignore[no-redef]
        def __str__(self) -> str:
            return str(self.value)

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PipelineStatus(StrEnum):
    CLEAN = "CLEAN"
    QUARANTINE = "QUARANTINE"


class QuarantineReason(StrEnum):
    CORRUPT_INPUT = "CORRUPT_INPUT"
    UNSUPPORTED_MODALITY = "UNSUPPORTED_MODALITY"
    UNKNOWN_TAG_REVIEW = "UNKNOWN_TAG_REVIEW"
    MISSING_OR_INVALID_KEY = "MISSING_OR_INVALID_KEY"
    VR_LENGTH_OVERFLOW = "VR_LENGTH_OVERFLOW"
    LOW_OCR_CONFIDENCE = "LOW_OCR_CONFIDENCE"
    RESIDUAL_TEXT_SECOND_PASS = "RESIDUAL_TEXT_SECOND_PASS"
    PIXEL_DECODE_OR_OCR_ERROR = "PIXEL_DECODE_OR_OCR_ERROR"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    AUDIT_WRITE_FAILED = "AUDIT_WRITE_FAILED"


class AuditRecord(BaseModel):
    """Structured PHI-free audit log entry; forbids arbitrary extra fields."""

    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=1)
    tag_category: str = Field(min_length=1)
    hashed_case_id: str = Field(min_length=1)
    outcome: PipelineStatus
    quarantine_reason: QuarantineReason | None = None
    profile_version: str = Field(min_length=1)


class PipelineResult(BaseModel):
    """Decision record emitted by Stage 5 (Fail-Closed Quarantine Gate)."""

    model_config = ConfigDict(extra="forbid")

    hashed_case_id: str = Field(min_length=1)
    profile_version: str = Field(min_length=1)
    status: PipelineStatus
    reasons: list[QuarantineReason] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_fail_closed_invariant(self) -> PipelineResult:
        if self.status is PipelineStatus.CLEAN and self.reasons:
            raise ValueError("CLEAN result cannot contain quarantine reasons")
        if self.status is PipelineStatus.QUARANTINE and not self.reasons:
            raise ValueError("QUARANTINE result must include at least one reason code")
        return self
