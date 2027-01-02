"""Stage 3: ROI selection, Vietnamese burn-in OCR/regex, safe-mode redaction, and 2nd-pass check."""

from __future__ import annotations

import copy
import importlib
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydicom.dataset import Dataset
from pydicom.tag import Tag

from meddeid_vn.config import ProfileConfig
from meddeid_vn.models import QuarantineReason

BURNED_IN_ANNOTATION_TAG = Tag(0x0028, 0x0301)
DEFAULT_BORDER_FRACTION = 0.12

_VN_PHI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vn_label",
        re.compile(
            r"\b(?:họ\s*(?:và\s*)?tên|ngày\s*sinh|mã\s*(?:bn|bệnh\s*nhân)|cccd|cmnd|bhyt)\b",
            re.IGNORECASE,
        ),
    ),
    ("cccd", re.compile(r"\b\d{12}\b")),
    ("bhyt", re.compile(r"\b[A-Z]{2}\d{13}\b")),
    ("dob", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}\b")),
)


class BoundingBox(BaseModel):
    """Axis-aligned pixel box [x0, x1) x [y0, y1)."""

    model_config = ConfigDict(extra="forbid")

    x0: int = Field(ge=0)
    y0: int = Field(ge=0)
    x1: int = Field(ge=0)
    y1: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> BoundingBox:
        if self.x0 > self.x1 or self.y0 > self.y1:
            raise ValueError("BoundingBox coordinates must satisfy x0 <= x1 and y0 <= y1")
        return self


class OcrDetection(BaseModel):
    """Single OCR detection span (used transiently in memory; never logged)."""

    model_config = ConfigDict(extra="forbid")

    box: BoundingBox
    text: str
    confidence: float = Field(ge=0.0, le=1.0)


class PixelReport(BaseModel):
    """PHI-free summary of Stage 3 pixel burn-in detection and redaction."""

    model_config = ConfigDict(extra="forbid")

    frames_processed: int = 0
    rois_checked: int = 0
    boxes_redacted: int = 0
    redacted_boxes: list[BoundingBox] = Field(default_factory=list)
    matched_phi_categories: list[str] = Field(default_factory=list)
    second_pass_executed: bool = False
    burned_in_annotation: str = "YES"
    quarantine_reasons: list[QuarantineReason] = Field(default_factory=list)


class OcrEngine(Protocol):
    """Minimal protocol for pluggable CPU OCR engines (RapidOCR/PaddleOCR/stubs)."""

    def detect(self, frame: NDArray[Any]) -> list[OcrDetection]: ...


def _to_uint8_ocr_frame(frame: NDArray[Any]) -> NDArray[np.uint8]:
    """Normalize arbitrary DICOM frame dtypes safely to uint8 [0, 255] for OCR."""
    if frame.dtype == np.uint8:
        return frame
    arr = frame.astype(np.float32, copy=False)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if max_val <= min_val:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - min_val) * (255.0 / (max_val - min_val))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


class RapidOcrAdapter:
    """Lazy wrapper around rapidocr-onnxruntime to keep core installs lightweight."""

    def __init__(self, scan_border_strips: bool = True) -> None:
        module = importlib.import_module("rapidocr_onnxruntime")
        self._engine: Any = module.RapidOCR()
        self._scan_border_strips = scan_border_strips

    def _run_raw(self, frame_u8: NDArray[np.uint8], y_offset: int = 0) -> list[OcrDetection]:
        result, _ = self._engine(frame_u8)
        if not result:
            return []
        detections: list[OcrDetection] = []
        for item in result:
            quad, text, score = item[0], str(item[1]), float(item[2])
            xs = [int(pt[0]) for pt in quad]
            ys = [int(pt[1]) + y_offset for pt in quad]
            detections.append(
                OcrDetection(
                    box=BoundingBox(
                        x0=max(0, min(xs)),
                        y0=max(0, min(ys)),
                        x1=max(0, max(xs)),
                        y1=max(0, max(ys)),
                    ),
                    text=text,
                    confidence=max(0.0, min(1.0, score)),
                )
            )
        return detections

    def detect(self, frame: NDArray[Any]) -> list[OcrDetection]:
        frame_u8 = _to_uint8_ocr_frame(frame)
        detections = self._run_raw(frame_u8, y_offset=0)
        height = int(frame_u8.shape[0])
        if self._scan_border_strips and height >= 256:
            band_y = max(32, int(height * DEFAULT_BORDER_FRACTION))
            gap = 32
            width = int(frame_u8.shape[1])
            # Pad to >= min(width, 736) so RapidOCR runs at 1:1 scale instead of upscaling 96px.
            canvas_h = max(2 * band_y + gap, min(width, 736))
            canvas = np.zeros((canvas_h, *frame_u8.shape[1:]), dtype=np.uint8)
            canvas[0:band_y] = frame_u8[0:band_y]
            bottom_start = band_y + gap
            bottom_end = bottom_start + band_y
            canvas[bottom_start:bottom_end] = frame_u8[height - band_y : height]

            shift = height - band_y - bottom_start
            for det in self._run_raw(canvas, y_offset=0):
                mid_y = (det.box.y0 + det.box.y1) // 2
                if mid_y < band_y + gap // 2:
                    y0 = max(0, min(band_y, det.box.y0))
                    y1 = max(y0, min(band_y, det.box.y1))
                elif det.box.y0 < bottom_end:
                    y0 = max(height - band_y, det.box.y0 + shift)
                    y1 = min(height, det.box.y1 + shift)
                else:
                    continue
                if y1 > y0:
                    detections.append(
                        OcrDetection(
                            box=BoundingBox(x0=det.box.x0, y0=y0, x1=det.box.x1, y1=y1),
                            text=det.text,
                            confidence=det.confidence,
                        )
                    )
        return detections


def _letterbox_to_rgb_chw(
    frame_u8: NDArray[np.uint8],
    input_size: int,
) -> tuple[NDArray[np.float32], float, float, float]:
    """Resize preserving aspect ratio onto a square zero-padded float32 NCHW tensor."""
    if frame_u8.ndim == 2:
        rgb = np.stack([frame_u8, frame_u8, frame_u8], axis=-1)
    elif frame_u8.ndim == 3 and frame_u8.shape[2] == 3:
        rgb = frame_u8
    else:
        raise ValueError(f"Unsupported frame shape for ONNX detector: {frame_u8.shape}")

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    scale = min(input_size / max(1, h), input_size / max(1, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    # Nearest-neighbor index grid avoids adding OpenCV/Pillow hard dependencies in core.
    row_idx = np.clip((np.arange(new_h) / scale).astype(np.int64), 0, h - 1)
    col_idx = np.clip((np.arange(new_w) / scale).astype(np.int64), 0, w - 1)
    resized = rgb[row_idx[:, None], col_idx[None, :]]

    pad_y = (input_size - new_h) // 2
    pad_x = (input_size - new_w) // 2
    canvas = np.zeros((input_size, input_size, 3), dtype=np.float32)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized.astype(np.float32) / 255.0
    tensor = np.transpose(canvas, (2, 0, 1))[None, ...]
    return tensor, scale, float(pad_x), float(pad_y)


def _nms_xyxy(
    boxes: NDArray[np.float32],
    scores: NDArray[np.float32],
    iou_threshold: float,
) -> list[int]:
    """Greedy pure-NumPy non-maximum suppression returning kept indices."""
    if boxes.shape[0] == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[idx, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[idx, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[idx, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[idx, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, float((boxes[idx, 2] - boxes[idx, 0]) * (boxes[idx, 3] - boxes[idx, 1])))
        area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
            0.0, boxes[rest, 3] - boxes[rest, 1]
        )
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        order = rest[iou <= iou_threshold]
    return keep


DEFAULT_ONNX_CONF_THRESHOLD = 0.75


class OnnxBurnInDetector:
    """Optional Kaggle-trained YOLOv8n ONNX detector conforming to OcrEngine."""

    def __init__(
        self,
        model_path: Path | str,
        conf_threshold: float = DEFAULT_ONNX_CONF_THRESHOLD,
        iou_threshold: float = 0.45,
        input_size: int = 800,
        session: Any | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._input_size = input_size
        if session is not None:
            self._session: Any = session
        else:
            if not self._model_path.exists():
                raise FileNotFoundError(f"ONNX model not found: {self._model_path}")
            ort = importlib.import_module("onnxruntime")
            self._session = ort.InferenceSession(str(self._model_path))
        self._input_name: str = str(self._session.get_inputs()[0].name)

    def detect(self, frame: NDArray[Any]) -> list[OcrDetection]:
        frame_u8 = _to_uint8_ocr_frame(frame)
        height, width = int(frame_u8.shape[0]), int(frame_u8.shape[1])
        tensor, scale, pad_x, pad_y = _letterbox_to_rgb_chw(frame_u8, self._input_size)
        raw_out = np.asarray(self._session.run(None, {self._input_name: tensor})[0], np.float32)

        if raw_out.ndim == 3:
            if raw_out.shape[0] != 1:
                raise ValueError(f"Malformed ONNX detector batch size={raw_out.shape[0]}")
            raw_out = raw_out[0]
        if raw_out.ndim != 2:
            raise ValueError(f"Malformed ONNX detector output ndim={raw_out.ndim}")
        # Support both YOLOv8 ONNX layouts: (5, N) and (N, 5).
        if raw_out.shape[0] == 5 and raw_out.shape[1] != 5:
            preds = raw_out.T
        elif raw_out.shape[1] == 5:
            preds = raw_out
        else:
            raise ValueError(f"Malformed ONNX detector output shape={raw_out.shape}")
        if preds.size == 0:
            return []
        if not np.all(np.isfinite(preds)):
            raise ValueError("Malformed ONNX detector output contains non-finite values")

        scores = preds[:, 4]
        mask = scores >= self._conf_threshold
        if not np.any(mask):
            return []
        filtered = preds[mask]
        f_scores = scores[mask]

        cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
        x0 = np.clip((cx - bw * 0.5 - pad_x) / scale, 0.0, float(width))
        y0 = np.clip((cy - bh * 0.5 - pad_y) / scale, 0.0, float(height))
        x1 = np.clip((cx + bw * 0.5 - pad_x) / scale, 0.0, float(width))
        y1 = np.clip((cy + bh * 0.5 - pad_y) / scale, 0.0, float(height))
        boxes_xyxy = np.stack([x0, y0, x1, y1], axis=1).astype(np.float32)

        keep = _nms_xyxy(boxes_xyxy, f_scores, self._iou_threshold)
        detections: list[OcrDetection] = []
        for idx in keep:
            bx0, by0, bx1, by1 = boxes_xyxy[idx]
            if bx1 <= bx0 or by1 <= by0:
                continue
            detections.append(
                OcrDetection(
                    box=BoundingBox(
                        x0=int(round(float(bx0))),
                        y0=int(round(float(by0))),
                        x1=int(round(float(bx1))),
                        y1=int(round(float(by1))),
                    ),
                    text="[ONNX_BURNIN_BOX]",
                    confidence=max(0.0, min(1.0, float(f_scores[idx]))),
                )
            )
        return detections


class HybridBurnInOcrEngine:
    """Fail-closed union of a primary OCR engine and an auxiliary burn-in detector."""

    def __init__(self, primary: OcrEngine, detector: OcrEngine) -> None:
        self._primary = primary
        self._detector = detector

    def detect(self, frame: NDArray[Any]) -> list[OcrDetection]:
        combined = list(self._primary.detect(frame))
        combined.extend(self._detector.detect(frame))
        return combined


OcrMode = Literal["rapidocr", "hybrid_onnx", "noop"]


class OcrEngineConfigError(ValueError):
    """Raised when an OCR engine mode or ONNX artifact path is invalid."""


class NoOpOcrEngine:
    """Deterministic empty OCR engine (unit tests/dry metadata runs only)."""

    def detect(self, frame: NDArray[Any]) -> list[OcrDetection]:
        return []


def _validate_conf_threshold(value: float) -> float:
    if not math.isfinite(value) or not (0.0 < value <= 1.0):
        raise OcrEngineConfigError("conf_threshold must lie in (0.0, 1.0]")
    return value


def build_ocr_engine(
    mode: OcrMode = "rapidocr",
    onnx_model_path: str | Path | None = None,
    *,
    scan_border_strips: bool = True,
    conf_threshold: float = DEFAULT_ONNX_CONF_THRESHOLD,
) -> OcrEngine:
    """Construct a Stage 3 OCR engine strategy from an explicit mode and artifact path."""
    if mode == "noop":
        return NoOpOcrEngine()
    if mode == "rapidocr":
        return RapidOcrAdapter(scan_border_strips=scan_border_strips)
    if mode == "hybrid_onnx":
        valid_conf = _validate_conf_threshold(conf_threshold)
        raw_path = str(onnx_model_path).strip() if onnx_model_path is not None else ""
        if not raw_path or not Path(raw_path).is_file():
            raise OcrEngineConfigError(
                "hybrid_onnx mode requires an existing ONNX model file"
            )
        try:
            detector = OnnxBurnInDetector(model_path=raw_path, conf_threshold=valid_conf)
        except Exception as exc:
            raise OcrEngineConfigError("Failed to initialize ONNX burn-in detector") from exc
        return HybridBurnInOcrEngine(
            primary=RapidOcrAdapter(scan_border_strips=scan_border_strips),
            detector=detector,
        )
    raise OcrEngineConfigError(f"Unsupported OCR mode: {mode}")


HYBRID_AUTO_MODALITIES = frozenset({"CR", "DX"})


def resolve_ocr_mode_for_modality(
    raw_mode: str,
    onnx_model_path: str | Path | None,
    modality: str | None = None,
) -> OcrMode:
    """Resolve OCR mode; auto keeps non-CR/DX on RapidOCR and fails closed if weights missing."""
    normalized_mode = raw_mode.strip().lower() or "rapidocr"
    raw_path = str(onnx_model_path).strip() if onnx_model_path is not None else ""
    if normalized_mode == "auto":
        if raw_path and not Path(raw_path).is_file():
            raise OcrEngineConfigError("Configured ONNX model file not found in auto mode")
        norm_mod = modality.strip().upper() if modality else ""
        if norm_mod and norm_mod not in HYBRID_AUTO_MODALITIES:
            return "rapidocr"
        return "hybrid_onnx" if raw_path else "rapidocr"
    if normalized_mode == "rapidocr":
        return "rapidocr"
    if normalized_mode == "hybrid_onnx":
        return "hybrid_onnx"
    if normalized_mode == "noop":
        return "noop"
    raise OcrEngineConfigError(f"Unsupported OCR mode: {normalized_mode}")


def build_ocr_engine_from_env(
    mode: str | None = None,
    onnx_model_path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    scan_border_strips: bool = True,
    conf_threshold: float | None = None,
    modality: str | None = None,
) -> tuple[OcrEngine, OcrMode]:
    """Resolve and build a Stage 3 OCR engine from explicit args or environment variables."""
    mapping = env if env is not None else os.environ
    raw_mode = (
        mode if mode is not None else mapping.get("MEDDEID_OCR_MODE", "rapidocr")
    ).strip().lower() or "rapidocr"
    raw_path: str | Path | None
    if onnx_model_path is not None:
        raw_path = str(onnx_model_path).strip() or None
    else:
        raw_path = mapping.get("MEDDEID_ONNX_MODEL_PATH", "").strip() or None

    if conf_threshold is not None:
        resolved_conf = _validate_conf_threshold(conf_threshold)
    else:
        raw_conf = mapping.get("MEDDEID_ONNX_CONF_THRESHOLD", "").strip()
        if raw_conf:
            try:
                resolved_conf = _validate_conf_threshold(float(raw_conf))
            except ValueError as exc:
                raise OcrEngineConfigError(
                    "MEDDEID_ONNX_CONF_THRESHOLD must be a float in (0.0, 1.0]"
                ) from exc
        else:
            resolved_conf = DEFAULT_ONNX_CONF_THRESHOLD

    resolved_mode = resolve_ocr_mode_for_modality(
        raw_mode,
        raw_path,
        modality=modality,
    )

    engine = build_ocr_engine(
        mode=resolved_mode,
        onnx_model_path=raw_path,
        scan_border_strips=scan_border_strips,
        conf_threshold=resolved_conf,
    )
    return engine, resolved_mode


def match_vietnamese_phi_patterns(text: str) -> list[str]:
    """Return matched Vietnamese PHI pattern categories only (never raw matched text)."""
    return [name for name, pattern in _VN_PHI_PATTERNS if pattern.search(text)]


def _clamp_box(x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> BoundingBox | None:
    cx0 = max(0, min(width, x0))
    cy0 = max(0, min(height, y0))
    cx1 = max(0, min(width, x1))
    cy1 = max(0, min(height, y1))
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return BoundingBox(x0=cx0, y0=cy0, x1=cx1, y1=cy1)


def compute_active_rois(
    ds: Dataset,
    height: int,
    width: int,
    strict_full_image: bool = False,
) -> list[BoundingBox]:
    """Compute active burn-in scan ROIs for ultrasound (0018,6011) or 2D X-ray images."""
    if height <= 0 or width <= 0:
        return []
    if strict_full_image:
        return [BoundingBox(x0=0, y0=0, x1=width, y1=height)]

    modality = str(ds.get("Modality", "")).strip().upper()
    if modality == "US" and "SequenceOfUltrasoundRegions" in ds:
        regions = ds.SequenceOfUltrasoundRegions
        xs0: list[int] = []
        ys0: list[int] = []
        xs1: list[int] = []
        ys1: list[int] = []
        for item in regions:
            if all(
                k in item
                for k in (
                    "RegionLocationMinX0",
                    "RegionLocationMinY0",
                    "RegionLocationMaxX1",
                    "RegionLocationMaxY1",
                )
            ):
                xs0.append(int(item.RegionLocationMinX0))
                ys0.append(int(item.RegionLocationMinY0))
                xs1.append(int(item.RegionLocationMaxX1))
                ys1.append(int(item.RegionLocationMaxY1))
        if xs0 and ys0 and xs1 and ys1:
            ux0 = max(0, min(width, min(xs0)))
            uy0 = max(0, min(height, min(ys0)))
            ux1 = max(0, min(width, max(xs1)))
            uy1 = max(0, min(height, max(ys1)))
            candidates = (
                _clamp_box(0, 0, width, uy0, width, height),
                _clamp_box(0, uy1, width, height, width, height),
                _clamp_box(0, uy0, ux0, uy1, width, height),
                _clamp_box(ux1, uy0, width, uy1, width, height),
            )
            return [box for box in candidates if box is not None]

    band_y = max(1, int(height * DEFAULT_BORDER_FRACTION))
    band_x = max(1, int(width * DEFAULT_BORDER_FRACTION))
    border_candidates = (
        _clamp_box(0, 0, width, band_y, width, height),
        _clamp_box(0, height - band_y, width, height, width, height),
        _clamp_box(0, band_y, band_x, height - band_y, width, height),
        _clamp_box(width - band_x, band_y, width, height - band_y, width, height),
    )
    return [box for box in border_candidates if box is not None]


def _boxes_intersect(a: BoundingBox, b: BoundingBox) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def _append_unique(target: list[QuarantineReason], reason: QuarantineReason) -> None:
    if reason not in target:
        target.append(reason)


def _split_frames(arr: NDArray[Any], samples_per_pixel: int) -> tuple[list[NDArray[Any]], bool]:
    if arr.ndim == 2:
        return [arr], False
    if arr.ndim == 3 and samples_per_pixel > 1:
        return [arr], False
    if arr.ndim in (3, 4):
        return [arr[i] for i in range(arr.shape[0])], True
    raise ValueError(f"Unsupported pixel array rank: {arr.ndim}")


def redact_burned_in_text(
    ds: Dataset,
    profile: ProfileConfig,
    ocr_engine: OcrEngine,
    strict_full_image: bool = False,
) -> tuple[Dataset, PixelReport]:
    """Redact all OCR-detected text spans in active ROIs and run mandatory 2nd-pass OCR."""
    out = copy.deepcopy(ds)
    report = PixelReport()

    try:
        raw_arr = np.array(out.pixel_array, copy=True)
        samples_per_pixel = int(out.get("SamplesPerPixel", 1))
        frames, is_multiframe = _split_frames(raw_arr, samples_per_pixel)
    except Exception:
        _append_unique(report.quarantine_reasons, QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR)
        out.add_new(BURNED_IN_ANNOTATION_TAG, "CS", "YES")
        report.burned_in_annotation = "YES"
        return out, report

    height, width = int(frames[0].shape[0]), int(frames[0].shape[1])
    rois = compute_active_rois(out, height=height, width=width, strict_full_image=strict_full_image)
    report.rois_checked = len(rois)
    threshold = profile.quarantine.ocr_confidence_threshold
    pad = profile.quarantine.redaction_padding_px
    low_conf_action = getattr(profile.quarantine, "low_confidence_action", "quarantine")
    max_repair_passes = int(getattr(profile.quarantine, "max_repair_passes", 1))
    max_redacted_area_ratio = float(getattr(profile.quarantine, "max_redacted_area_ratio", 0.25))
    matched_categories: set[str] = set()

    def _apply_redactions(
        frame_arr: NDArray[Any],
        mask: NDArray[Any],
        dets: list[OcrDetection],
    ) -> int:
        new_pixels = 0
        for det in dets:
            if not any(_boxes_intersect(det.box, roi) for roi in rois):
                continue
            matched_categories.update(match_vietnamese_phi_patterns(det.text))
            if det.confidence < threshold:
                if low_conf_action == "quarantine":
                    _append_unique(report.quarantine_reasons, QuarantineReason.LOW_OCR_CONFIDENCE)
                elif "LOW_CONF_AUDITED" not in matched_categories:
                    matched_categories.add("LOW_CONF_AUDITED")
            clipped = _clamp_box(
                det.box.x0 - pad,
                det.box.y0 - pad,
                det.box.x1 + pad,
                det.box.y1 + pad,
                width,
                height,
            )
            if clipped is None:
                _append_unique(report.quarantine_reasons, QuarantineReason.VALIDATION_FAILED)
                continue
            region_mask = mask[clipped.y0 : clipped.y1, clipped.x0 : clipped.x1]
            new_pixels += int(np.count_nonzero(~region_mask))
            region_mask[:] = True
            frame_arr[clipped.y0 : clipped.y1, clipped.x0 : clipped.x1] = 0
            report.boxes_redacted += 1
            report.redacted_boxes.append(clipped)
        return new_pixels

    for frame in frames:
        report.frames_processed += 1
        redacted_mask = np.zeros((height, width), dtype=bool)
        try:
            detections = ocr_engine.detect(frame)
        except Exception:
            _append_unique(report.quarantine_reasons, QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR)
            break

        new_pass1_pixels = _apply_redactions(frame, redacted_mask, detections)

        if profile.quarantine.require_second_pass_ocr:
            # Skip redundant pass 2 when pass 1 found zero ROI text and made no pixel edits.
            if new_pass1_pixels > 0 or any(_boxes_intersect(det.box, roi) for det in detections for roi in rois):
                report.second_pass_executed = True
                repairs_used = 0
                while True:
                    try:
                        residual = ocr_engine.detect(frame)
                    except Exception:
                        _append_unique(
                            report.quarantine_reasons,
                            QuarantineReason.PIXEL_DECODE_OR_OCR_ERROR,
                        )
                        break
                    roi_residual = [det for det in residual if any(_boxes_intersect(det.box, roi) for roi in rois)]
                    if not roi_residual:
                        break
                    if repairs_used >= max_repair_passes:
                        _append_unique(
                            report.quarantine_reasons,
                            QuarantineReason.RESIDUAL_TEXT_SECOND_PASS,
                        )
                        break
                    new_pixels = _apply_redactions(frame, redacted_mask, roi_residual)
                    if new_pixels <= 0:
                        _append_unique(
                            report.quarantine_reasons,
                            QuarantineReason.RESIDUAL_TEXT_SECOND_PASS,
                        )
                        break
                    repairs_used += 1

        if float(redacted_mask.mean()) > max_redacted_area_ratio:
            _append_unique(report.quarantine_reasons, QuarantineReason.VALIDATION_FAILED)

    modified = np.stack(frames, axis=0) if is_multiframe else frames[0]
    out.PixelData = modified.astype(raw_arr.dtype, copy=False).tobytes()
    report.matched_phi_categories = sorted(matched_categories)

    status_flag = "YES" if report.quarantine_reasons else "NO"
    out.add_new(BURNED_IN_ANNOTATION_TAG, "CS", status_flag)
    report.burned_in_annotation = status_flag
    return out, report
