"""Configuration, DICOM VR invariants, and whitelist profile loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_PATIENT_ID_LEN = 64
MAX_ACCESSION_NUMBER_LEN = 16
MAX_UID_LEN = 64
DEFAULT_SEED = 42

DISCLAIMER_BANNER = (
    "Research & Operational-Support Tooling Only. MedDeID-VN is not a diagnostic medical "
    "device and is not a certified legal compliance solution. It applies DICOM PS3.15 "
    "principles and Safe Harbor concepts. Legal review under Nghị định 13/2023/NĐ-CP and "
    "applicable Vietnamese personal data protection law is required before any use with "
    "real patient data."
)


class DeidentificationMarkers(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_identity_removed: Literal["YES"]
    deidentification_method: str = Field(min_length=1)


class DropClassesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    private_tags: bool
    overlay_60xx: bool
    curve_50xx: bool
    icon_image_0088_0200: bool
    free_text_tags: bool
    dicom_sr_free_text: bool
    recurse_sequences: bool


class CryptoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date_shift_min_days: int
    date_shift_max_days: int
    uid_root: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_date_shift_range(self) -> CryptoConfig:
        if not (self.date_shift_min_days < self.date_shift_max_days < 0):
            raise ValueError("date_shift_min_days must be < date_shift_max_days < 0")
        return self


class QuarantineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ocr_confidence_threshold: float = Field(ge=0.0, le=1.0)
    require_second_pass_ocr: bool
    quarantine_on_unknown_review_tag: bool
    redaction_padding_px: int = Field(default=6, ge=0, le=32)
    low_confidence_action: Literal["quarantine", "audit"] = "quarantine"
    max_repair_passes: int = Field(default=1, ge=0, le=2)
    max_redacted_area_ratio: float = Field(default=0.25, gt=0.0, le=1.0)

    @field_validator("max_repair_passes", "max_redacted_area_ratio", mode="before")
    @classmethod
    def reject_bool_numeric_fields(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for numeric quarantine settings")
        return value


class ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    mode: Literal["whitelist_only"]
    deidentification_markers: DeidentificationMarkers
    drop_classes: DropClassesConfig
    allowed_tags: list[str] = Field(min_length=1)
    review_required_tags: list[str] = Field(default_factory=list)
    crypto: CryptoConfig
    quarantine: QuarantineConfig


def load_profile(path: Path | str) -> ProfileConfig:
    """Load and strictly validate a YAML whitelist de-identification profile."""
    profile_path = Path(path)
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Profile at {profile_path} must be a YAML mapping")
    return ProfileConfig.model_validate(raw)
