"""Counterfactual shortcut-learning sensitivity audit for CXR classifiers.

Unlike post-masking in-lung energy ratios (which become artificially high when
pixels outside the mask are zeroed before measuring CAM energy), counterfactual
perturbation directly measures how much model probabilities shift when corner
markers (R/L, watermarks) or extrathoracic backgrounds are removed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np


def mask_extrathoracic_background(
    image_rgb: np.ndarray,
    lung_mask_binary: np.ndarray,
    fill_value: float = 0.0,
) -> np.ndarray:
    img = np.asarray(image_rgb).copy()
    mask = np.asarray(lung_mask_binary) > 0
    if img.ndim == 3:
        if mask.shape != img.shape[:2]:
            raise ValueError(f"Mask shape {mask.shape} != image spatial shape {img.shape[:2]}")
        img[~mask] = fill_value
    elif img.ndim == 2:
        if mask.shape != img.shape:
            raise ValueError(f"Mask shape {mask.shape} != image shape {img.shape}")
        img[~mask] = fill_value
    else:
        raise ValueError(f"Expected 2D/3D image, got shape {img.shape}")
    return img


def mask_corner_markers(
    image_rgb: np.ndarray,
    corner_frac: float = 0.14,
    fill_value: float = 0.0,
) -> np.ndarray:
    if not (0.0 < corner_frac < 0.5):
        raise ValueError(f"corner_frac must be in (0, 0.5), got {corner_frac}")
    img = np.asarray(image_rgb).copy()
    h, w = img.shape[:2]
    ch = max(1, int(round(h * corner_frac)))
    cw = max(1, int(round(w * corner_frac)))
    img[:ch, :cw] = fill_value
    img[:ch, w - cw :] = fill_value
    img[h - ch :, :cw] = fill_value
    img[h - ch :, w - cw :] = fill_value
    return img


def evaluate_counterfactual_sensitivity(
    predict_fn: Callable[[np.ndarray], float],
    images: list[np.ndarray],
    lung_masks: list[np.ndarray],
    threshold: float = 0.5,
    corner_frac: float = 0.14,
    fill_value: float = 0.0,
    delta_alert_threshold: float = 0.05,
    flip_alert_threshold: float = 0.10,
) -> dict[str, Any]:
    if len(images) != len(lung_masks):
        raise ValueError("images and lung_masks must have equal length")
    if not images:
        raise ValueError("images cannot be empty")

    bg_deltas: list[float] = []
    corner_deltas: list[float] = []
    bg_flips = 0
    corner_flips = 0
    orig_probs: list[float] = []

    for img, mask in zip(images, lung_masks):
        p_orig = float(predict_fn(img))
        p_bg = float(predict_fn(mask_extrathoracic_background(img, mask, fill_value=fill_value)))
        p_corner = float(predict_fn(mask_corner_markers(img, corner_frac=corner_frac, fill_value=fill_value)))

        if not all(0 <= p <= 1 for p in (p_orig, p_bg, p_corner)):
            raise ValueError("Invalid classifier probability")
        orig_probs.append(p_orig)
        bg_deltas.append(abs(p_orig - p_bg))
        corner_deltas.append(abs(p_orig - p_corner))

        pred_orig = p_orig >= threshold
        if (p_bg >= threshold) != pred_orig:
            bg_flips += 1
        if (p_corner >= threshold) != pred_orig:
            corner_flips += 1

    n = len(images)
    mean_bg = float(np.mean(bg_deltas))
    max_bg = float(np.max(bg_deltas))
    flip_rate_bg = bg_flips / n
    mean_corner = float(np.mean(corner_deltas))
    max_corner = float(np.max(corner_deltas))
    flip_rate_corner = corner_flips / n

    shortcut_risk_flag = (
        mean_corner >= delta_alert_threshold or flip_rate_corner >= flip_alert_threshold
    )

    return {
        "samples": n,
        "threshold": threshold,
        "corner_frac": corner_frac,
        "mean_orig_prob": round(float(np.mean(orig_probs)), 6),
        "mean_abs_delta_bg": round(mean_bg, 6),
        "max_abs_delta_bg": round(max_bg, 6),
        "flip_rate_bg": round(flip_rate_bg, 6),
        "mean_abs_delta_corners": round(mean_corner, 6),
        "max_abs_delta_corners": round(max_corner, 6),
        "flip_rate_corners": round(flip_rate_corner, 6),
        "shortcut_risk_flag": bool(shortcut_risk_flag),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run counterfactual shortcut sensitivity audit.")
    parser.add_argument("--checkpoint", required=True, help="Classifier checkpoint (.pth).")
    parser.add_argument("--trusted-checkpoint", action="store_true", help="Allow pickle metadata only for a trusted checkpoint")
    parser.add_argument("--backbone", default="convnext_tiny", help="Backbone name.")
    parser.add_argument("--image-dir", required=True, help="Directory of CXR images to audit.")
    parser.add_argument("--mask-dir", default=None, help="Optional directory of matching binary lung masks.")
    parser.add_argument("--head", choices=("head_a", "head_b", "head_c"), default="head_c")
    parser.add_argument("--class-index", type=int, default=0)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5195)
    parser.add_argument("--corner-frac", type=float, default=0.14)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cv2
    import torch
    from src.models.multi_task_net import MultiTaskChestXrayNet

    device = torch.device(args.device)
    model = MultiTaskChestXrayNet(backbone_name=args.backbone, pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=not args.trusted_checkpoint)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    img_paths = [
        p for p in sorted(Path(args.image_dir).rglob("*")) if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ][: args.max_samples]
    if not img_paths:
        raise SystemExit("No images found.")

    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for p in img_paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        gray_r = cv2.resize(gray, (args.img_size, args.img_size), interpolation=cv2.INTER_AREA)
        images.append(np.stack([gray_r, gray_r, gray_r], axis=-1).astype(np.float32) / 255.0)
        if args.mask_dir:
            mp = Path(args.mask_dir) / p.name
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                masks.append((cv2.resize(m, (args.img_size, args.img_size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8))
                continue
        # Fallback central thoracic ellipse if no mask directory is supplied
        yy, xx = np.ogrid[: args.img_size, : args.img_size]
        cy, cx = args.img_size * 0.5, args.img_size * 0.5
        ry, rx = args.img_size * 0.36, args.img_size * 0.36
        masks.append((((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0).astype(np.uint8))

    def predict_fn(rgb01: np.ndarray) -> float:
        norm = ((rgb01 - mean) / std).transpose(2, 0, 1)[None, ...]
        tensor = torch.from_numpy(norm).to(device)
        with torch.no_grad():
            out = model(tensor, task_id=args.head)
            logits = out[args.head] if isinstance(out, dict) else out
            probs = torch.sigmoid(logits)
            return float(probs[0, args.class_index].item())

    if not images:
        raise ValueError("No readable images")
    report = evaluate_counterfactual_sensitivity(
        predict_fn=predict_fn,
        images=images,
        lung_masks=masks,
        threshold=args.threshold,
        corner_frac=args.corner_frac,
    )
    report["pipeline"] = "raw_classifier"
    report["mask_source"] = "provided_or_ellipse" if args.mask_dir else "ellipse_proxy"
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved counterfactual shortcut audit to {out_path} (shortcut_risk_flag={report['shortcut_risk_flag']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
