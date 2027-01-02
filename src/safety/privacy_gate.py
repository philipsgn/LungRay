"""Fail-closed privacy and de-identification gate wrapping vendored MedDeID-VN.

Enforces strict content-based format detection, 2D single-frame CR/DX DICOM
gating, metadata whitelist filtering, HMAC-SHA256 longitudinal pseudonymization,
hybrid ONNX + RapidOCR 2-pass burned-in text redaction (including full-image
redaction on raster PNG/JPEG/WEBP uploads), and stateless HMAC-signed receipts
for downstream /explain and /audit endpoints.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import logging
import math
import os
import secrets
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# Bootstrap vendored MedDeID-VN so local dev, pytest, and Docker share one import path.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_VENDOR_DIR = str((_REPO_ROOT / "src" / "vendor").resolve())
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)

try:
    import pydicom
    from pydicom.dataset import Dataset
    from pydicom.pixel_data_handlers.util import (
        apply_modality_lut,
        apply_voi_lut,
        convert_color_space,
    )
except Exception:  # pragma: no cover - defensive fallback
    pydicom = None  # type: ignore[assignment]
    Dataset = Any  # type: ignore[misc,assignment]
    apply_modality_lut = None  # type: ignore[assignment]
    apply_voi_lut = None  # type: ignore[assignment]
    convert_color_space = None  # type: ignore[assignment]

from meddeid_vn.config import ProfileConfig, load_profile  # noqa: E402
from meddeid_vn.crypto import (  # noqa: E402
    InvalidProjectKeyError,
    hash_case_id,
    validate_project_key,
)
from meddeid_vn.models import PipelineStatus, QuarantineReason  # noqa: E402
from meddeid_vn.pixel import (  # noqa: E402
    DEFAULT_BORDER_FRACTION,
    OcrEngine,
    OcrEngineConfigError,
    build_ocr_engine,
)
from meddeid_vn.quarantine import run_deid_pipeline  # noqa: E402

ALLOWED_CXR_MODALITIES = frozenset({"CR", "DX"})
DEFAULT_PROFILE_PATH = _REPO_ROOT / "configs" / "privacy" / "vn_strict_v1.yaml"
DEFAULT_ONNX_PATH = _REPO_ROOT / "configs" / "privacy" / "meddeid_burnin_vn_v3.onnx"
DEFAULT_MODEL_CARD_PATH = _REPO_ROOT / "configs" / "privacy" / "meddeid_burnin_vn_v3.model_card.json"

PRIVACY_POLICY_VERSION = "meddeid_vn_strict_v1_cxr_2"
DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_DECODED_PIXELS = 25_000_000
DEFAULT_MAX_CONCURRENT_PRIVACY = 2
DEFAULT_PRIVACY_TIMEOUT_SECONDS = 45.0
DEFAULT_RECEIPT_TTL_SECONDS = 900
MIN_RECEIPT_SECRET_BYTES = 16

PUBLIC_DISCLAIMER_EN = (
    "Research support only; not a medical diagnostic device and not a guarantee of complete "
    "anonymization. Do not upload real patient data. Legal review under current Vietnamese "
    "personal data protection law (Law 91/2025/QH15, Decree 356/2025/ND-CP; formerly "
    "Decree 13/2023/ND-CP) is required prior to clinical use."
)
PUBLIC_DISCLAIMER_VI = (
    "Chỉ phục vụ hỗ trợ nghiên cứu; không phải thiết bị chẩn đoán y khoa và không bảo đảm "
    "ẩn danh tuyệt đối 100%. Không tải lên dữ liệu người bệnh thực. Cần rà soát pháp lý theo "
    "quy định bảo vệ dữ liệu cá nhân hiện hành tại Việt Nam (Luật 91/2025/QH15, "
    "Nghị định 356/2025/NĐ-CP; trước đây là Nghị định 13/2023/NĐ-CP) trước khi dùng lâm sàng."
)


class PrivacyStatus(str, Enum):
    CLEAN = "CLEAN"
    QUARANTINE = "QUARANTINE"
    UNAVAILABLE = "UNAVAILABLE"


class PrivacyGateError(Exception):
    """Controlled privacy-gate failure with safe public code and zero PHI."""

    def __init__(
        self,
        http_status: int,
        error_code: str,
        public_message: str,
        reason_codes: tuple[str, ...] = (),
    ) -> None:
        super().__init__(error_code)
        self.http_status = http_status
        self.error_code = error_code
        self.public_message = public_message
        self.reason_codes = reason_codes

    def to_public_payload(self) -> dict[str, Any]:
        return {
            "code": self.error_code,
            "message": self.public_message,
            "reasons": list(self.reason_codes),
        }


@dataclass(frozen=True)
class PrivacyGateOutcome:
    """Result emitted by a PrivacyGate; sanitized pixels exist ONLY when CLEAN."""

    status: PrivacyStatus
    input_format: str
    pseudonym_id: str
    sanitized_png_bytes: bytes | None
    sanitized_sha256: str | None
    redacted_regions: int
    profile_version: str
    reasons: tuple[str, ...] = ()
    audit_records: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.status is PrivacyStatus.CLEAN:
            if not self.sanitized_png_bytes or not self.sanitized_sha256:
                raise ValueError("CLEAN outcome must include sanitized PNG bytes and digest")
            if self.reasons:
                raise ValueError("CLEAN outcome cannot include quarantine reasons")
        else:
            if self.sanitized_png_bytes is not None:
                raise ValueError("Non-CLEAN outcome must not carry pixel bytes")


@dataclass(frozen=True)
class _DisplayLutParams:
    """Strictly numeric display-scaling parameters captured before metadata whitelist drop."""

    photometric: str
    rescale_slope: float | None = None
    rescale_intercept: float | None = None
    window_center: float | None = None
    window_width: float | None = None


class PrivacyGateProtocol(Protocol):
    """Swappable privacy-gate contract (in-process today, HTTP adapter if ever split)."""

    @property
    def is_ready(self) -> bool: ...

    def process(self, raw_bytes: bytes) -> PrivacyGateOutcome: ...

    def issue_receipt(
        self,
        *,
        sanitized_sha256: str,
        pseudonym_id: str,
        input_format: str,
        redacted_regions: int,
        study_id: str | None = None,
        ttl_seconds: int = DEFAULT_RECEIPT_TTL_SECONDS,
    ) -> str: ...

    def verify_receipt(
        self,
        receipt: str,
        image_bytes: bytes,
        *,
        expected_study_id: str | None = None,
    ) -> dict[str, Any]: ...


def detect_upload_format(raw_bytes: bytes) -> str:
    """Detect upload format strictly by magic bytes (never extension or MIME)."""
    if not raw_bytes:
        return "unknown"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "webp"
    if len(raw_bytes) >= 132 and raw_bytes[128:132] == b"DICM":
        return "dicom"
    return "unknown"


def _first_finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        # pydicom MultiValue behaves like a sequence.
        if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            if len(value) == 0:
                return None
            value = value[0]
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def _capture_display_params(ds: Any) -> _DisplayLutParams:
    return _DisplayLutParams(
        photometric=str(ds.get("PhotometricInterpretation", "MONOCHROME2")).strip().upper() or "MONOCHROME2",
        rescale_slope=_first_finite_float(ds.get("RescaleSlope")),
        rescale_intercept=_first_finite_float(ds.get("RescaleIntercept")),
        window_center=_first_finite_float(ds.get("WindowCenter")),
        window_width=_first_finite_float(ds.get("WindowWidth")),
    )


def dicom_dataset_to_rgb(
    ds: Any,
    display_params: _DisplayLutParams | None = None,
) -> np.ndarray:
    """Convert a validated 2D single-frame DICOM dataset to RGB uint8 pixels."""
    if "PixelData" not in ds:
        raise ValueError("DICOM dataset has no PixelData.")
    pixels = np.asarray(ds.pixel_array)
    samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1))
    photometric = (
        display_params.photometric
        if display_params is not None
        else str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip().upper()
    )

    if samples_per_pixel > 1 or (pixels.ndim == 3 and pixels.shape[-1] in (3, 4)):
        if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4):
            raise ValueError(f"Unsupported color DICOM pixel shape: {pixels.shape}")
        if photometric.startswith("YBR") and convert_color_space is not None:
            pixels = convert_color_space(pixels, photometric, "RGB")
        rgb = pixels[..., :3].astype(np.float32)
        finite = np.isfinite(rgb)
        if not finite.any():
            raise ValueError("DICOM color image has no finite pixels.")
        low, high = np.percentile(rgb[finite], (0.5, 99.5))
        if high <= low:
            high = low + 1.0
        scaled = np.clip((rgb - low) * (255.0 / (high - low)), 0, 255)
        return np.ascontiguousarray(scaled.astype(np.uint8))

    if pixels.ndim != 2:
        raise ValueError(f"Expected 2D single-frame grayscale DICOM pixels, got shape {pixels.shape}")

    arr = pixels.astype(np.float32)
    if display_params is not None and (
        display_params.rescale_slope is not None or display_params.rescale_intercept is not None
    ):
        slope = display_params.rescale_slope if display_params.rescale_slope is not None else 1.0
        intercept = display_params.rescale_intercept if display_params.rescale_intercept is not None else 0.0
        arr = arr * slope + intercept
    elif apply_modality_lut is not None:
        arr = np.asarray(apply_modality_lut(pixels, ds), dtype=np.float32)

    if (
        display_params is not None
        and display_params.window_center is not None
        and display_params.window_width is not None
        and display_params.window_width > 0
    ):
        wc = display_params.window_center
        ww = display_params.window_width
        arr = np.clip((arr - (wc - 0.5)) / (ww - 1.0 if ww > 1.0 else 1.0) + 0.5, 0.0, 1.0) * 255.0
    elif "WindowCenter" in ds and "WindowWidth" in ds and apply_voi_lut is not None:
        try:
            arr = np.asarray(apply_voi_lut(arr, ds), dtype=np.float32)
        except Exception:
            pass

    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("DICOM grayscale image has no finite pixels.")
    low, high = np.percentile(arr[finite], (0.5, 99.5))
    if high <= low:
        high = low + 1.0
    scaled = np.clip((arr - low) * (255.0 / (high - low)), 0, 255)
    if photometric == "MONOCHROME1":
        scaled = 255.0 - scaled
    gray = np.ascontiguousarray(scaled.astype(np.uint8))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _downscale_if_oversized(rgb: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Aspect-preserving downscale for oversized inputs so OCR & PNG encoding stay fast."""
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return np.ascontiguousarray(cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA))


def _encode_clean_png(rgb_uint8: np.ndarray) -> bytes:
    """Encode RGB uint8 numpy array into a metadata-free PNG byte buffer."""
    image = Image.fromarray(np.ascontiguousarray(rgb_uint8, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(token: str) -> bytes:
    padding = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode(token + padding)


def _resolve_env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed >= minimum else default
    except ValueError:
        return default


def _resolve_env_float(name: str, default: float, *, minimum: float = 1.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return parsed if np.isfinite(parsed) and parsed >= minimum else default
    except ValueError:
        return default


def _is_production() -> bool:
    return os.getenv("LUNGRAY_ENV", "").strip().lower() == "production"


def _resolve_project_key() -> bytes:
    """Load MEDDEID_K_PROJECT strictly; never fall back to weak or static keys."""
    raw = os.getenv("MEDDEID_K_PROJECT", "").strip()
    if raw:
        return validate_project_key(raw.encode("utf-8"))
    if not _is_production() and os.getenv("LUNGRAY_ALLOW_DEV_EPHEMERAL_PRIVACY_KEY", "").strip() == "1":
        logger.warning(
            "Using ephemeral per-process privacy key because LUNGRAY_ALLOW_DEV_EPHEMERAL_PRIVACY_KEY=1 "
            "(development only; do not use in production)."
        )
        return secrets.token_bytes(32)
    raise InvalidProjectKeyError("MEDDEID_K_PROJECT is missing.")


def _derive_receipt_key(project_key: bytes) -> bytes:
    explicit = os.getenv("LUNGRAY_PRIVACY_RECEIPT_SECRET", "").strip()
    if explicit:
        raw = explicit.encode("utf-8")
        if len(raw) < MIN_RECEIPT_SECRET_BYTES:
            raise InvalidProjectKeyError("LUNGRAY_PRIVACY_RECEIPT_SECRET is too short.")
        return raw
    return hmac.new(project_key, b"lungray:privacy_receipt:v1", hashlib.sha256).digest()


def _verify_onnx_file_integrity(onnx_path: Path, model_card_path: Path | None) -> None:
    if not onnx_path.is_file():
        raise OcrEngineConfigError(f"Privacy detector model missing: {onnx_path.name}")
    if onnx_path.stat().st_size < 1_000_000 or onnx_path.read_bytes()[:40].startswith(b"version https://git-lfs"):
        raise OcrEngineConfigError("Privacy detector artifact is invalid or unresolved LFS pointer.")
    if model_card_path is not None and model_card_path.is_file():
        card = json.loads(model_card_path.read_text(encoding="utf-8"))
        expected = str(card.get("sha256", "")).strip().lower()
        if expected:
            actual = _sha256_hex(onnx_path.read_bytes())
            if actual != expected:
                raise OcrEngineConfigError("Privacy detector SHA-256 verification failed.")


def _sanitize_audit_records(records: list[Any]) -> tuple[dict[str, Any], ...]:
    safe: list[dict[str, Any]] = []
    for rec in records:
        safe.append(
            {
                "action": str(getattr(rec, "action", "")),
                "tag_category": str(getattr(rec, "tag_category", "")),
                "outcome": str(getattr(rec, "outcome", "")),
                "quarantine_reason": (
                    str(rec.quarantine_reason) if getattr(rec, "quarantine_reason", None) is not None else None
                ),
            }
        )
    return tuple(safe)


class EmbeddedMedDeidGate:
    """In-process fail-closed Privacy Gate powered by vendored MedDeID-VN."""

    def __init__(
        self,
        *,
        profile: ProfileConfig,
        project_key: bytes,
        receipt_key: bytes,
        ocr_engine: OcrEngine,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        max_decoded_pixels: int = DEFAULT_MAX_DECODED_PIXELS,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT_PRIVACY,
        timeout_seconds: float = DEFAULT_PRIVACY_TIMEOUT_SECONDS,
        startup_error: str | None = None,
    ) -> None:
        self._profile = profile
        self._project_key = project_key
        self._receipt_key = receipt_key
        self._ocr_engine = ocr_engine
        self._max_upload_bytes = max_upload_bytes
        self._max_decoded_pixels = max_decoded_pixels
        self._timeout_seconds = timeout_seconds
        self._startup_error = startup_error
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrent))
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_concurrent), thread_name_prefix="privacy_gate")
        self._profile_version = f"{profile.profile_id}@{profile.version}"

    @classmethod
    def unavailable(cls, reason: str = "privacy_gate_not_initialized") -> "EmbeddedMedDeidGate":
        """Construct an explicit fail-closed unavailable gate instance."""
        instance = cls.__new__(cls)
        instance._profile = None  # type: ignore[assignment]
        instance._project_key = b""
        instance._receipt_key = b""
        instance._ocr_engine = None  # type: ignore[assignment]
        instance._max_upload_bytes = _resolve_env_int("LUNGRAY_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)
        instance._max_decoded_pixels = _resolve_env_int("LUNGRAY_MAX_DECODED_PIXELS", DEFAULT_MAX_DECODED_PIXELS)
        instance._timeout_seconds = _resolve_env_float("LUNGRAY_PRIVACY_TIMEOUT_SECONDS", DEFAULT_PRIVACY_TIMEOUT_SECONDS)
        instance._startup_error = reason
        instance._semaphore = threading.BoundedSemaphore(1)
        instance._executor = None  # type: ignore[assignment]
        instance._profile_version = PRIVACY_POLICY_VERSION
        return instance

    @classmethod
    def from_env(
        cls,
        *,
        profile_path: Path | str | None = None,
        onnx_path: Path | str | None = None,
        model_card_path: Path | str | None = None,
        ocr_engine: OcrEngine | None = None,
    ) -> "EmbeddedMedDeidGate":
        """Initialize a production fail-closed gate from environment configuration."""
        try:
            resolved_profile = Path(profile_path or os.getenv("MEDDEID_PROFILE_PATH") or DEFAULT_PROFILE_PATH)
            resolved_onnx = Path(onnx_path or os.getenv("MEDDEID_ONNX_MODEL_PATH") or DEFAULT_ONNX_PATH)
            resolved_card = Path(model_card_path or DEFAULT_MODEL_CARD_PATH)

            profile = load_profile(resolved_profile)
            if profile.mode != "whitelist_only" or not profile.quarantine.require_second_pass_ocr:
                raise ValueError("Privacy profile must enforce whitelist_only and second-pass OCR.")

            project_key = _resolve_project_key()
            receipt_key = _derive_receipt_key(project_key)

            if ocr_engine is None:
                _verify_onnx_file_integrity(resolved_onnx, resolved_card)
                conf = _resolve_env_float("MEDDEID_ONNX_CONF_THRESHOLD", 0.75, minimum=0.05)
                conf = min(conf, 1.0)
                ocr_engine = build_ocr_engine(
                    "hybrid_onnx",
                    resolved_onnx,
                    scan_border_strips=True,
                    conf_threshold=conf,
                )

            return cls(
                profile=profile,
                project_key=project_key,
                receipt_key=receipt_key,
                ocr_engine=ocr_engine,
                max_upload_bytes=_resolve_env_int("LUNGRAY_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES),
                max_decoded_pixels=_resolve_env_int("LUNGRAY_MAX_DECODED_PIXELS", DEFAULT_MAX_DECODED_PIXELS),
                max_concurrent=_resolve_env_int("LUNGRAY_MAX_CONCURRENT_PRIVACY", DEFAULT_MAX_CONCURRENT_PRIVACY),
                timeout_seconds=_resolve_env_float("LUNGRAY_PRIVACY_TIMEOUT_SECONDS", DEFAULT_PRIVACY_TIMEOUT_SECONDS),
            )
        except Exception as exc:
            # Never log secret material or raw env values.
            logger.error("Privacy gate failed to initialize (%s); operating in fail-closed unavailable mode.", type(exc).__name__)
            return cls.unavailable(reason=type(exc).__name__)

    @property
    def is_ready(self) -> bool:
        return (
            self._startup_error is None
            and self._profile is not None
            and self._ocr_engine is not None
            and len(self._project_key) >= 16
        )

    @property
    def max_upload_bytes(self) -> int:
        return self._max_upload_bytes

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def _ensure_ready(self) -> None:
        if not self.is_ready:
            raise PrivacyGateError(
                http_status=503,
                error_code="PRIVACY_UNAVAILABLE",
                public_message="Privacy verification is temporarily unavailable. Analysis has stopped.",
                reason_codes=("PRIVACY_GATE_UNAVAILABLE",),
            )

    def process(self, raw_bytes: bytes) -> PrivacyGateOutcome:
        """Validate, de-identify, redact, and re-verify an uploaded image fail-closed."""
        self._ensure_ready()

        if len(raw_bytes) > self._max_upload_bytes:
            raise PrivacyGateError(
                http_status=413,
                error_code="UPLOAD_TOO_LARGE",
                public_message="The uploaded file exceeds the maximum allowed size.",
                reason_codes=("UPLOAD_TOO_LARGE",),
            )

        detected = detect_upload_format(raw_bytes)
        if detected == "unknown":
            raise PrivacyGateError(
                http_status=415,
                error_code="UNSUPPORTED_FORMAT",
                public_message="Unsupported file format. Please upload a 2D chest radiograph (.dcm, .png, .jpg, or .webp).",
                reason_codes=("UNSUPPORTED_FORMAT",),
            )

        acquired = self._semaphore.acquire(timeout=min(self._timeout_seconds, 10.0))
        if not acquired:
            raise PrivacyGateError(
                http_status=503,
                error_code="PRIVACY_UNAVAILABLE",
                public_message="Privacy verification is busy. Please try again shortly.",
                reason_codes=("PRIVACY_CONCURRENCY_LIMIT",),
            )
        released_lock = threading.Lock()
        released = False

        def _release_once() -> None:
            nonlocal released
            with released_lock:
                if not released:
                    released = True
                    self._semaphore.release()

        def _run_with_permit() -> PrivacyGateOutcome:
            try:
                return self._process_impl(raw_bytes, detected)
            finally:
                _release_once()

        try:
            future = self._executor.submit(_run_with_permit)
        except Exception:
            _release_once()
            raise
        try:
            return future.result(timeout=self._timeout_seconds)
        except FuturesTimeoutError:
            if future.cancel():
                _release_once()
            raise PrivacyGateError(
                http_status=503,
                error_code="PRIVACY_UNAVAILABLE",
                public_message="Privacy verification timed out. Analysis has stopped.",
                reason_codes=("PRIVACY_TIMEOUT",),
            ) from None

    def _process_impl(self, raw_bytes: bytes, detected_format: str) -> PrivacyGateOutcome:
        if detected_format == "dicom":
            return self._process_dicom(raw_bytes)
        return self._process_raster(raw_bytes, detected_format)

    def _quarantine(
        self,
        *,
        input_format: str,
        pseudonym_id: str,
        reasons: tuple[str, ...],
        audit_records: tuple[dict[str, Any], ...] = (),
    ) -> PrivacyGateOutcome:
        return PrivacyGateOutcome(
            status=PrivacyStatus.QUARANTINE,
            input_format=input_format,
            pseudonym_id=pseudonym_id,
            sanitized_png_bytes=None,
            sanitized_sha256=None,
            redacted_regions=0,
            profile_version=self._profile_version,
            reasons=reasons or (QuarantineReason.CORRUPT_INPUT.value,),
            audit_records=audit_records,
        )

    def _process_dicom(self, raw_bytes: bytes) -> PrivacyGateOutcome:
        fallback_case_id = hash_case_id(self._project_key, _sha256_hex(raw_bytes))
        if pydicom is None:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value,),
            )

        try:
            # Strict Part-10 parsing (no permissive force=True).
            ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=False)
        except Exception:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.CORRUPT_INPUT.value,),
            )

        modality = str(ds.get("Modality", "")).strip().upper()
        if modality not in ALLOWED_CXR_MODALITIES:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.UNSUPPORTED_MODALITY.value,),
            )

        # Reject multi-frame/3D volumes and oversized pixel buffers before decoding.
        try:
            num_frames = int(ds.get("NumberOfFrames", 1) or 1)
            rows = int(ds.get("Rows", 0) or 0)
            cols = int(ds.get("Columns", 0) or 0)
        except (TypeError, ValueError):
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.CORRUPT_INPUT.value,),
            )
        if num_frames != 1:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.UNSUPPORTED_MODALITY.value,),
            )
        if rows <= 0 or cols <= 0 or (rows * cols) > self._max_decoded_pixels:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.CORRUPT_INPUT.value,),
            )
        if "PixelData" not in ds:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.CORRUPT_INPUT.value,),
            )

        display_params = _capture_display_params(ds)

        # Normalize compressed DICOM transfer syntaxes in-memory before Stage 3 pixel redaction
        # so Stage 4 structural round-trip validation preserves transfer syntax consistency.
        try:
            transfer_syntax = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
            if transfer_syntax is not None and transfer_syntax.is_compressed:
                ds.decompress()
            arr = np.asarray(ds.pixel_array)
            samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)
            if not (arr.ndim == 2 or (arr.ndim == 3 and samples_per_pixel > 1 and arr.shape[-1] in (3, 4))):
                return self._quarantine(
                    input_format="dicom",
                    pseudonym_id=fallback_case_id,
                    reasons=(QuarantineReason.UNSUPPORTED_MODALITY.value,),
                )
            # Re-verify decoded dimensions against header spoofing / decompression bombs.
            if int(arr.shape[0]) <= 0 or int(arr.shape[1]) <= 0 or (int(arr.shape[0]) * int(arr.shape[1])) > self._max_decoded_pixels:
                return self._quarantine(
                    input_format="dicom",
                    pseudonym_id=fallback_case_id,
                    reasons=(QuarantineReason.CORRUPT_INPUT.value,),
                )
        except Exception:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value,),
            )

        try:
            clean_ds, result, audits = run_deid_pipeline(
                ds,
                self._project_key,
                self._profile,
                self._ocr_engine,
                strict_full_image=True,
                run_dciodvfy=False,
            )
        except Exception:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=fallback_case_id,
                reasons=(QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value,),
            )

        safe_audits = _sanitize_audit_records(audits)
        if result.status is not PipelineStatus.CLEAN or clean_ds is None:
            reasons = tuple(r.value for r in result.reasons) or (QuarantineReason.VALIDATION_FAILED.value,)
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=result.hashed_case_id or fallback_case_id,
                reasons=reasons,
                audit_records=safe_audits,
            )

        try:
            rgb = dicom_dataset_to_rgb(clean_ds, display_params=display_params)
            rgb = _downscale_if_oversized(rgb, max_side=1024)
        except Exception:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=result.hashed_case_id or fallback_case_id,
                reasons=(QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value,),
                audit_records=safe_audits,
            )

        # Carry the exact Stage-3 redaction mask across MONOCHROME1 inversion / windowing / resizing.
        stage3_boxes = getattr(clean_ds, "_meddeid_redacted_boxes", None)
        src_shape = getattr(clean_ds, "_meddeid_pixel_shape", None)
        initial_post_mask: np.ndarray | None = None
        if stage3_boxes is not None:
            redacted_regions = len(stage3_boxes)
            if stage3_boxes:
                dst_h, dst_w = int(rgb.shape[0]), int(rgb.shape[1])
                if src_shape is None or len(src_shape) != 2 or src_shape[0] <= 0 or src_shape[1] <= 0:
                    after_arr = np.asarray(clean_ds.pixel_array)
                    src_h, src_w = int(after_arr.shape[0]), int(after_arr.shape[1])
                else:
                    src_h, src_w = int(src_shape[0]), int(src_shape[1])
                sx = dst_w / float(src_w)
                sy = dst_h / float(src_h)
                initial_post_mask = np.zeros((dst_h, dst_w), dtype=bool)
                for box in stage3_boxes:
                    x0 = max(0, math.floor(int(box.x0) * sx))
                    y0 = max(0, math.floor(int(box.y0) * sy))
                    x1 = min(dst_w, math.ceil(int(box.x1) * sx))
                    y1 = min(dst_h, math.ceil(int(box.y1) * sy))
                    if x1 > x0 and y1 > y0:
                        initial_post_mask[y0:y1, x0:x1] = True
                rgb[initial_post_mask] = 0
        else:
            # Fallback only when Stage-3 box metadata is unavailable.
            zeroed_mask_2d: np.ndarray | None = None
            try:
                before_arr = np.asarray(ds.pixel_array)
                after_arr = np.asarray(clean_ds.pixel_array)
                zeroed_mask = (before_arr != 0) & (after_arr == 0)
                redacted_regions = int(np.any(zeroed_mask))
                if redacted_regions:
                    zeroed_mask_2d = (zeroed_mask if zeroed_mask.ndim == 2 else np.any(zeroed_mask, axis=-1)).astype(np.uint8)
                    num_labels, _ = cv2.connectedComponents(zeroed_mask_2d)
                    redacted_regions = max(1, int(num_labels) - 1)
            except Exception:
                redacted_regions = 0

            if zeroed_mask_2d is not None:
                mask_resized = (
                    zeroed_mask_2d
                    if zeroed_mask_2d.shape == rgb.shape[:2]
                    else cv2.resize(zeroed_mask_2d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                )
                initial_post_mask = mask_resized > 0
                rgb[initial_post_mask] = 0

        # Enforce the cumulative redaction area cap on the delivered DICOM pixels even
        # for unwindowed MONOCHROME2 images that skip the post-render OCR pass.
        max_redacted_area_ratio = float(getattr(self._profile.quarantine, "max_redacted_area_ratio", 0.25))
        if initial_post_mask is not None and float(initial_post_mask.mean()) > max_redacted_area_ratio:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=result.hashed_case_id or fallback_case_id,
                reasons=(QuarantineReason.VALIDATION_FAILED.value,),
                audit_records=safe_audits,
            )

        # Re-verify rendered RGB whenever MONOCHROME1 inversion or windowing LUT changed contrast.
        photometric = str(getattr(clean_ds, "PhotometricInterpretation", "") or "").upper()
        windowed = bool(
            (display_params is not None and display_params.window_center is not None and display_params.window_width is not None)
            or ("WindowCenter" in ds and "WindowWidth" in ds)
        )
        if photometric == "MONOCHROME1" or windowed:
            post_boxes, post_reasons, post_low_conf = self._redact_and_verify_rgb(rgb, initial_mask=initial_post_mask)
            if post_reasons:
                return self._quarantine(
                    input_format="dicom",
                    pseudonym_id=result.hashed_case_id or fallback_case_id,
                    reasons=tuple(post_reasons),
                    audit_records=safe_audits
                    + (
                        {
                            "action": "dicom_post_render_redaction",
                            "tag_category": "pixel_burn_in",
                            "outcome": PipelineStatus.QUARANTINE.value,
                            "quarantine_reason": post_reasons[0],
                            "low_confidence_audited": post_low_conf,
                        },
                    ),
                )
            redacted_regions += post_boxes

        try:
            sanitized_png = _encode_clean_png(rgb)
        except Exception:
            return self._quarantine(
                input_format="dicom",
                pseudonym_id=result.hashed_case_id or fallback_case_id,
                reasons=(QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value,),
                audit_records=safe_audits,
            )

        return PrivacyGateOutcome(
            status=PrivacyStatus.CLEAN,
            input_format="dicom",
            pseudonym_id=result.hashed_case_id,
            sanitized_png_bytes=sanitized_png,
            sanitized_sha256=_sha256_hex(sanitized_png),
            redacted_regions=redacted_regions,
            profile_version=result.profile_version,
            audit_records=safe_audits,
        )

    def _scan_native_raster_borders(
        self,
        native_rgb: np.ndarray,
        dst_rgb: np.ndarray,
    ) -> tuple[int, np.ndarray, list[str], bool]:
        """Scan overlapping <=800px native-resolution border tiles so neither OCR nor ONNX downscales."""
        _TILE_MAX = 800
        _TILE_OVERLAP = 96

        def _tile_axis(start: int, end: int) -> list[tuple[int, int]]:
            if end - start <= _TILE_MAX:
                return [(start, end)]
            step = _TILE_MAX - _TILE_OVERLAP
            windows: list[tuple[int, int]] = []
            pos = start
            while pos + _TILE_MAX < end:
                windows.append((pos, pos + _TILE_MAX))
                pos += step
            windows.append((max(start, end - _TILE_MAX), end))
            return windows

        nat_h, nat_w = int(native_rgb.shape[0]), int(native_rgb.shape[1])
        dst_h, dst_w = int(dst_rgb.shape[0]), int(dst_rgb.shape[1])
        threshold = self._profile.quarantine.ocr_confidence_threshold
        pad = self._profile.quarantine.redaction_padding_px
        low_conf_action = getattr(self._profile.quarantine, "low_confidence_action", "quarantine")
        max_redacted_area_ratio = float(getattr(self._profile.quarantine, "max_redacted_area_ratio", 0.25))
        sx = dst_w / float(nat_w)
        sy = dst_h / float(nat_h)

        bh = max(1, min(nat_h, math.ceil(nat_h * DEFAULT_BORDER_FRACTION)))
        bw = max(1, min(nat_w, math.ceil(nat_w * DEFAULT_BORDER_FRACTION)))
        # Include overlap across horizontal/vertical border joints so corner-straddling text stays intact.
        bands: list[tuple[int, int, int, int]] = [
            (0, 0, nat_w, bh),
            (0, max(0, nat_h - bh), nat_w, nat_h),
        ]
        if nat_h > 2 * bh:
            v_y0 = max(0, bh - _TILE_OVERLAP)
            v_y1 = min(nat_h, nat_h - bh + _TILE_OVERLAP)
            bands.append((0, v_y0, bw, v_y1))
            if nat_w > 2 * bw:
                bands.append((max(0, nat_w - bw), v_y0, nat_w, v_y1))

        native_mask = np.zeros((dst_h, dst_w), dtype=bool)
        reasons: list[str] = []
        low_confidence_audited = False
        redacted_boxes = 0

        for bx0, by0, bx1, by1 in bands:
            for ty0, ty1 in _tile_axis(by0, by1):
                for tx0, tx1 in _tile_axis(bx0, bx1):
                    if tx1 <= tx0 or ty1 <= ty0:
                        continue
                    tile = native_rgb[ty0:ty1, tx0:tx1]
                    try:
                        detections = self._ocr_engine.detect(tile)
                    except Exception:
                        return redacted_boxes, native_mask, [QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value], low_confidence_audited
                    for det in detections:
                        if det.confidence < threshold:
                            if low_conf_action == "quarantine":
                                if QuarantineReason.LOW_OCR_CONFIDENCE.value not in reasons:
                                    reasons.append(QuarantineReason.LOW_OCR_CONFIDENCE.value)
                            else:
                                low_confidence_audited = True
                        nx0 = max(0, tx0 + int(det.box.x0) - pad)
                        ny0 = max(0, ty0 + int(det.box.y0) - pad)
                        nx1 = min(nat_w, tx0 + int(det.box.x1) + pad)
                        ny1 = min(nat_h, ty0 + int(det.box.y1) + pad)
                        if nx1 <= nx0 or ny1 <= ny0:
                            if QuarantineReason.VALIDATION_FAILED.value not in reasons:
                                reasons.append(QuarantineReason.VALIDATION_FAILED.value)
                            continue
                        dx0 = max(0, math.floor(nx0 * sx))
                        dy0 = max(0, math.floor(ny0 * sy))
                        dx1 = min(dst_w, math.ceil(nx1 * sx))
                        dy1 = min(dst_h, math.ceil(ny1 * sy))
                        if dx1 <= dx0 or dy1 <= dy0:
                            if QuarantineReason.VALIDATION_FAILED.value not in reasons:
                                reasons.append(QuarantineReason.VALIDATION_FAILED.value)
                            continue
                        region = native_mask[dy0:dy1, dx0:dx1]
                        if int(np.count_nonzero(~region)) > 0:
                            redacted_boxes += 1
                        region[:] = True
                        dst_rgb[dy0:dy1, dx0:dx1] = 0

        if float(native_mask.mean()) > max_redacted_area_ratio:
            if QuarantineReason.VALIDATION_FAILED.value not in reasons:
                reasons.append(QuarantineReason.VALIDATION_FAILED.value)

        return redacted_boxes, native_mask, reasons, low_confidence_audited

    def _redact_and_verify_rgb(
        self,
        rgb: np.ndarray,
        *,
        initial_mask: np.ndarray | None = None,
        force_second_pass: bool = False,
    ) -> tuple[int, list[str], bool]:
        """Redact burned-in text on RGB uint8 pixels in-place with bounded repair and skip-if-clean pass 2."""
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        threshold = self._profile.quarantine.ocr_confidence_threshold
        pad = self._profile.quarantine.redaction_padding_px
        low_conf_action = getattr(self._profile.quarantine, "low_confidence_action", "quarantine")
        max_repair_passes = int(getattr(self._profile.quarantine, "max_repair_passes", 1))
        max_redacted_area_ratio = float(getattr(self._profile.quarantine, "max_redacted_area_ratio", 0.25))
        reasons: list[str] = []
        low_confidence_audited = False
        redacted_boxes = 0
        if initial_mask is not None and initial_mask.shape == (height, width):
            redacted_mask = np.asarray(initial_mask, dtype=bool).copy()
        else:
            redacted_mask = np.zeros((height, width), dtype=bool)

        def _apply_rgb_redactions(dets: list[Any]) -> int:
            nonlocal redacted_boxes, low_confidence_audited
            new_pixels = 0
            for det in dets:
                if det.confidence < threshold:
                    if low_conf_action == "quarantine":
                        if QuarantineReason.LOW_OCR_CONFIDENCE.value not in reasons:
                            reasons.append(QuarantineReason.LOW_OCR_CONFIDENCE.value)
                    else:
                        low_confidence_audited = True
                x0 = max(0, int(det.box.x0) - pad)
                y0 = max(0, int(det.box.y0) - pad)
                x1 = min(width, int(det.box.x1) + pad)
                y1 = min(height, int(det.box.y1) + pad)
                if x1 <= x0 or y1 <= y0:
                    if QuarantineReason.VALIDATION_FAILED.value not in reasons:
                        reasons.append(QuarantineReason.VALIDATION_FAILED.value)
                    continue
                region_mask = redacted_mask[y0:y1, x0:x1]
                new_pixels += int(np.count_nonzero(~region_mask))
                region_mask[:] = True
                rgb[y0:y1, x0:x1] = 0
                redacted_boxes += 1
            return new_pixels

        try:
            detections = self._ocr_engine.detect(rgb)
        except Exception:
            return 0, [QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value], False

        if detections:
            _apply_rgb_redactions(detections)

        # Skip redundant pass 2 when pass 1 found zero detections and pixels are unchanged.
        if (detections or force_second_pass) and self._profile.quarantine.require_second_pass_ocr:
            repairs_used = 0
            while True:
                try:
                    residual = self._ocr_engine.detect(rgb)
                except Exception:
                    return redacted_boxes, [QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR.value], low_confidence_audited
                if not residual:
                    break
                if repairs_used >= max_repair_passes:
                    if QuarantineReason.RESIDUAL_TEXT_SECOND_PASS.value not in reasons:
                        reasons.append(QuarantineReason.RESIDUAL_TEXT_SECOND_PASS.value)
                    break
                new_pixels = _apply_rgb_redactions(residual)
                if new_pixels <= 0:
                    if QuarantineReason.RESIDUAL_TEXT_SECOND_PASS.value not in reasons:
                        reasons.append(QuarantineReason.RESIDUAL_TEXT_SECOND_PASS.value)
                    break
                repairs_used += 1

        if float(redacted_mask.mean()) > max_redacted_area_ratio:
            if QuarantineReason.VALIDATION_FAILED.value not in reasons:
                reasons.append(QuarantineReason.VALIDATION_FAILED.value)

        return redacted_boxes, reasons, low_confidence_audited

    def _process_raster(self, raw_bytes: bytes, input_format: str) -> PrivacyGateOutcome:
        pseudonym_id = hash_case_id(self._project_key, _sha256_hex(raw_bytes))
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                # Reject animated/multi-frame rasters explicitly.
                if int(getattr(img, "n_frames", 1) or 1) > 1:
                    return self._quarantine(
                        input_format=input_format,
                        pseudonym_id=pseudonym_id,
                        reasons=(QuarantineReason.UNSUPPORTED_MODALITY.value,),
                    )
                # Reject decompression bombs before allocating full pixels.
                w, h = img.size
                if w <= 0 or h <= 0 or (w * h) > self._max_decoded_pixels:
                    return self._quarantine(
                        input_format=input_format,
                        pseudonym_id=pseudonym_id,
                        reasons=(QuarantineReason.CORRUPT_INPUT.value,),
                    )
                oriented = ImageOps.exif_transpose(img)
                # Copy strictly into RGB pixel array to strip EXIF, XMP, ICC, and PNG text chunks.
                rgb = np.array(oriented.convert("RGB"), dtype=np.uint8, copy=True)
        except Exception:
            return self._quarantine(
                input_format=input_format,
                pseudonym_id=pseudonym_id,
                reasons=(QuarantineReason.CORRUPT_INPUT.value,),
            )

        native_rgb = rgb
        rgb = _downscale_if_oversized(native_rgb, max_side=1024)
        native_boxes = 0
        native_mask: np.ndarray | None = None
        native_low_conf = False
        if rgb.shape[:2] != native_rgb.shape[:2]:
            native_boxes, native_mask, native_reasons, native_low_conf = self._scan_native_raster_borders(
                native_rgb,
                rgb,
            )
            if native_reasons:
                return self._quarantine(
                    input_format=input_format,
                    pseudonym_id=pseudonym_id,
                    reasons=tuple(native_reasons),
                    audit_records=(
                        {
                            "action": "raster_pixel_redaction",
                            "tag_category": "pixel_burn_in",
                            "outcome": PipelineStatus.QUARANTINE.value,
                            "quarantine_reason": native_reasons[0],
                            "low_confidence_audited": native_low_conf,
                        },
                    ),
                )

        post_boxes, reasons, post_low_conf = self._redact_and_verify_rgb(
            rgb,
            initial_mask=native_mask,
            force_second_pass=bool(native_boxes),
        )
        redacted_boxes = native_boxes + post_boxes
        low_confidence_audited = native_low_conf or post_low_conf

        if reasons:
            return self._quarantine(
                input_format=input_format,
                pseudonym_id=pseudonym_id,
                reasons=tuple(reasons),
                audit_records=(
                    {
                        "action": "raster_pixel_redaction",
                        "tag_category": "pixel_burn_in",
                        "outcome": PipelineStatus.QUARANTINE.value,
                        "quarantine_reason": reasons[0],
                    },
                ),
            )

        sanitized_png = _encode_clean_png(rgb)
        return PrivacyGateOutcome(
            status=PrivacyStatus.CLEAN,
            input_format=input_format,
            pseudonym_id=pseudonym_id,
            sanitized_png_bytes=sanitized_png,
            sanitized_sha256=_sha256_hex(sanitized_png),
            redacted_regions=redacted_boxes,
            profile_version=self._profile_version,
            audit_records=(
                {
                    "action": "raster_pixel_redaction",
                    "tag_category": "pixel_burn_in",
                    "outcome": PipelineStatus.CLEAN.value,
                    "quarantine_reason": None,
                    "low_confidence_audited": low_confidence_audited,
                },
            ),
        )

    def _effective_policy_version(self) -> str:
        profile_digest = _sha256_hex(
            json.dumps(self._profile.model_dump(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        )[:12]
        return f"{PRIVACY_POLICY_VERSION}:{self._profile_version}:{profile_digest}"

    def issue_receipt(
        self,
        *,
        sanitized_sha256: str,
        pseudonym_id: str,
        input_format: str,
        redacted_regions: int,
        study_id: str | None = None,
        ttl_seconds: int = DEFAULT_RECEIPT_TTL_SECONDS,
    ) -> str:
        """Issue a short-lived HMAC-signed receipt bound to sanitized PNG bytes."""
        self._ensure_ready()
        payload = {
            "sha256": sanitized_sha256,
            "pid": pseudonym_id,
            "fmt": input_format,
            "red": int(max(0, redacted_regions)),
            "sid": study_id or "",
            "pv": self._effective_policy_version(),
            "exp": int(time.time()) + max(1, int(ttl_seconds)),
        }
        encoded = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        sig = _b64u_encode(hmac.new(self._receipt_key, encoded.encode("ascii"), hashlib.sha256).digest())
        return f"{encoded}.{sig}"

    def verify_receipt(
        self,
        receipt: str,
        image_bytes: bytes,
        *,
        expected_study_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify receipt signature, expiry, policy version, study binding, and exact pixel digest."""
        self._ensure_ready()
        if not receipt or "." not in receipt:
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("INVALID_RECEIPT",))
        parts = receipt.split(".")
        if len(parts) != 2:
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("INVALID_RECEIPT",))
        encoded, provided_sig = parts
        expected_sig = _b64u_encode(hmac.new(self._receipt_key, encoded.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(provided_sig, expected_sig):
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("INVALID_RECEIPT",))
        try:
            payload = json.loads(_b64u_decode(encoded).decode("utf-8"))
        except Exception:
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("INVALID_RECEIPT",)) from None
        if not isinstance(payload, dict):
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("INVALID_RECEIPT",))
        if payload.get("pv") != self._effective_policy_version():
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("RECEIPT_POLICY_MISMATCH",))
        if _sha256_hex(image_bytes) != payload.get("sha256"):
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("RECEIPT_DIGEST_MISMATCH",))
        if expected_study_id is not None and payload.get("sid") != expected_study_id:
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification failed.", ("RECEIPT_STUDY_MISMATCH",))
        # Check TTL strictly last so RECEIPT_EXPIRED guarantees signature, policy, digest, and study all matched.
        if int(payload.get("exp", 0)) <= int(time.time()):
            raise PrivacyGateError(422, "PRIVACY_BLOCKED", "Privacy verification expired.", ("RECEIPT_EXPIRED",))
        return payload
