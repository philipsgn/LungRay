"""Stage 2: stateless HMAC-SHA256 longitudinal linkage, date shifting, and UID remapping."""

from __future__ import annotations

import copy
import hashlib
import hmac
import os
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict
from pydicom.dataset import Dataset
from pydicom.tag import BaseTag, Tag
from pydicom.uid import UID

from meddeid_vn.config import (
    MAX_ACCESSION_NUMBER_LEN,
    MAX_PATIENT_ID_LEN,
    MAX_UID_LEN,
    ProfileConfig,
)

MIN_KEY_BYTES = 16
_PLACEHOLDER_PREFIX = b"replace-with-"
_FILE_META_MEDIA_STORAGE_SOP_INSTANCE_UID = Tag(0x0002, 0x0003)
_EXTRA_INSTANCE_UID_KEYWORDS = frozenset(
    {
        "FrameOfReferenceUID",
        "SynchronizationFrameOfReferenceUID",
        "TransactionUID",
    }
)


class InvalidProjectKeyError(ValueError):
    """Raised when K_project is missing, weak, or uses a placeholder value."""


class VRLengthError(ValueError):
    """Raised when a generated value exceeds its DICOM VR maximum length."""


class CryptoReport(BaseModel):
    """PHI-free summary of Stage 2 cryptographic transformations."""

    model_config = ConfigDict(extra="forbid")

    hashed_case_id: str
    date_shift_days: int
    uids_remapped: int
    dates_shifted: int
    id_fields_pseudonymized: int


def validate_project_key(key: bytes) -> bytes:
    """Validate K_project without ever echoing secret bytes in error messages."""
    if not key or len(key) < MIN_KEY_BYTES:
        raise InvalidProjectKeyError(f"K_project must be at least {MIN_KEY_BYTES} bytes")
    if key.strip().lower().startswith(_PLACEHOLDER_PREFIX):
        raise InvalidProjectKeyError("K_project must not use the placeholder value")
    return key


def load_project_key(env_var: str = "MEDDEID_K_PROJECT") -> bytes:
    """Load and validate K_project from an environment variable."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        raise InvalidProjectKeyError(f"Environment variable {env_var} is missing or empty")
    return validate_project_key(raw.encode("utf-8"))


def _hmac_digest(key: bytes, namespace: str, value: str) -> bytes:
    valid_key = validate_project_key(key)
    normalized = f"{namespace}:{value.strip()}".encode()
    return hmac.new(valid_key, normalized, hashlib.sha256).digest()


def hash_case_id(key: bytes, raw_identifier: str) -> str:
    """Compute a PHI-free hashed case ID for audit logs and quarantine records."""
    digest = _hmac_digest(key, "case", raw_identifier)
    return f"case_{digest.hex()[:24]}"


def pseudonymize_patient_id(key: bytes, patient_id: str) -> str:
    """Compute deterministic PatientID (VR LO <= 64 chars)."""
    digest = _hmac_digest(key, "patient_id", patient_id)
    token = f"PID_{digest.hex()[:32]}"
    if len(token) > MAX_PATIENT_ID_LEN:
        raise VRLengthError("Pseudonymized PatientID exceeded LO max length (64)")
    return token


def pseudonymize_accession_number(key: bytes, accession_number: str) -> str:
    """Compute deterministic AccessionNumber (VR SH <= 16 chars)."""
    digest = _hmac_digest(key, "accession_number", accession_number)
    token = f"ACC{digest.hex()[:12]}"
    if len(token) > MAX_ACCESSION_NUMBER_LEN:
        raise VRLengthError("Pseudonymized AccessionNumber exceeded SH max length (16)")
    return token


def derive_date_shift_days(key: bytes, patient_id: str, min_days: int, max_days: int) -> int:
    """Derive a deterministic per-patient day offset inside [min_days, max_days]."""
    if not (min_days < max_days < 0):
        raise ValueError("min_days must be < max_days < 0")
    digest = _hmac_digest(key, "date_shift", patient_id)
    span = (max_days - min_days) + 1
    offset = int.from_bytes(digest[:8], "big") % span
    return min_days + offset


def shift_dicom_date(date_str: str, shift_days: int) -> str:
    """Shift a strict YYYYMMDD DICOM DA string by shift_days."""
    cleaned = date_str.strip()
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError("DICOM DA value must strictly match YYYYMMDD")
    parsed = datetime.strptime(cleaned, "%Y%m%d")
    return (parsed + timedelta(days=shift_days)).strftime("%Y%m%d")


def remap_uid(key: bytes, original_uid: str, uid_root: str = "2.25") -> str:
    """Deterministically remap a DICOM UID to <uid_root>.<128-bit integer> (<= 64 chars)."""
    root = uid_root.strip().rstrip(".")
    if not root:
        raise ValueError("uid_root must be non-empty")
    digest = _hmac_digest(key, "uid", original_uid)
    mapped = f"{root}.{int.from_bytes(digest[:16], 'big')}"
    if len(mapped) > MAX_UID_LEN:
        raise VRLengthError("Remapped UID exceeded UI max length (64)")
    return mapped


def _is_instance_uid_tag(tag: BaseTag, keyword: str) -> bool:
    if tag == _FILE_META_MEDIA_STORAGE_SOP_INSTANCE_UID:
        return True
    if keyword in _EXTRA_INSTANCE_UID_KEYWORDS:
        return True
    return keyword.endswith("InstanceUID")


def _choose_patient_anchor(ds: Dataset) -> str:
    for keyword in ("PatientID", "StudyInstanceUID", "SOPInstanceUID"):
        if keyword in ds:
            value = str(ds.get(keyword, "")).strip()
            if value:
                return value
    raise ValueError("Dataset lacks PatientID, StudyInstanceUID, and SOPInstanceUID anchor")


def _transform_dataset_crypto(
    ds: Dataset,
    key: bytes,
    shift_days: int,
    uid_root: str,
    counts: dict[str, int],
) -> None:
    for elem in list(ds):
        keyword = elem.keyword
        if elem.VR == "SQ":
            for item in elem.value:
                _transform_dataset_crypto(item, key, shift_days, uid_root, counts)
            continue
        if elem.VR == "DA":
            raw_date = str(elem.value).strip()
            if raw_date:
                elem.value = shift_dicom_date(raw_date, shift_days)
                counts["dates_shifted"] += 1
            continue
        if elem.VR == "UI" and _is_instance_uid_tag(elem.tag, keyword):
            raw_uid = str(elem.value).strip()
            if raw_uid:
                elem.value = UID(remap_uid(key, raw_uid, uid_root))
                counts["uids_remapped"] += 1


def apply_crypto_linkage(
    ds: Dataset,
    key: bytes,
    profile: ProfileConfig,
) -> tuple[Dataset, CryptoReport]:
    """Return a deep-copied dataset with stateless HMAC IDs, shifted dates, and remapped UIDs."""
    valid_key = validate_project_key(key)
    out = copy.deepcopy(ds)
    anchor = _choose_patient_anchor(out)
    shift_days = derive_date_shift_days(
        valid_key,
        anchor,
        profile.crypto.date_shift_min_days,
        profile.crypto.date_shift_max_days,
    )

    counts = {"uids_remapped": 0, "dates_shifted": 0, "id_fields_pseudonymized": 0}

    if "PatientID" in out and str(out.PatientID).strip():
        out.PatientID = pseudonymize_patient_id(valid_key, str(out.PatientID))
        counts["id_fields_pseudonymized"] += 1

    if "AccessionNumber" in out and str(out.AccessionNumber).strip():
        out.AccessionNumber = pseudonymize_accession_number(valid_key, str(out.AccessionNumber))
        counts["id_fields_pseudonymized"] += 1

    _transform_dataset_crypto(out, valid_key, shift_days, profile.crypto.uid_root, counts)

    file_meta = getattr(out, "file_meta", None)
    if file_meta and _FILE_META_MEDIA_STORAGE_SOP_INSTANCE_UID in file_meta:
        raw_media_uid = str(file_meta[_FILE_META_MEDIA_STORAGE_SOP_INSTANCE_UID].value)
        if raw_media_uid.strip():
            file_meta.MediaStorageSOPInstanceUID = UID(
                remap_uid(valid_key, raw_media_uid, profile.crypto.uid_root)
            )
            counts["uids_remapped"] += 1

    report = CryptoReport(
        hashed_case_id=hash_case_id(valid_key, anchor),
        date_shift_days=shift_days,
        uids_remapped=counts["uids_remapped"],
        dates_shifted=counts["dates_shifted"],
        id_fields_pseudonymized=counts["id_fields_pseudonymized"],
    )
    return out, report
