"""Stress-audit Dense-UNet anatomical gate bypass rates on pathological CXRs.

Matches the exact coverage and hemithoracic symmetry rules used by
`src/models/dense_unet.py` (`apply_dilated_soft_mask`).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def evaluate_mask_gate_health(
    mask_binary: np.ndarray,
    min_hard_coverage: float = 0.05,
    min_soft_coverage: float = 0.18,
    min_symmetry_ratio: float = 0.20,
    symmetry_coverage_ceiling: float = 0.25,
) -> dict[str, Any]:
    arr = np.asarray(mask_binary)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D mask, got shape {arr.shape}")
    binary = (arr > 0).astype(np.float32)
    coverage = float(binary.mean())
    mid = binary.shape[1] // 2
    left_sum = float(binary[:, :mid].sum())
    right_sum = float(binary[:, mid:].sum())
    max_side = max(left_sum, right_sum)
    min_side = min(left_sum, right_sum)
    symmetry_ratio = float(min_side / max_side) if max_side > 0.0 else 0.0

    if coverage < min_hard_coverage:
        status = "hard_bypass"
    elif symmetry_ratio < min_symmetry_ratio and coverage < symmetry_coverage_ceiling:
        status = "symmetry_bypass"
    elif coverage < min_soft_coverage:
        status = "soft_bypass"
    else:
        status = "passed"

    return {
        "coverage": round(coverage, 6),
        "symmetry_ratio": round(symmetry_ratio, 6),
        "status": status,
        "bypassed": status != "passed",
    }


def summarize_gate_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "total_samples": 0,
            "passed": 0,
            "hard_bypass": 0,
            "soft_bypass": 0,
            "symmetry_bypass": 0,
            "total_bypass_rate": 0.0,
            "hard_bypass_rate": 0.0,
            "soft_bypass_rate": 0.0,
            "symmetry_bypass_rate": 0.0,
            "mean_coverage": 0.0,
            "min_coverage": 0.0,
            "per_pathology": {},
        }

    counts = {"passed": 0, "hard_bypass": 0, "soft_bypass": 0, "symmetry_bypass": 0}
    coverages: list[float] = []
    by_path: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "bypassed": 0})

    for rec in records:
        st = rec["status"]
        counts[st] = counts.get(st, 0) + 1
        coverages.append(float(rec["coverage"]))
        label = str(rec.get("pathology", "")).strip()
        if label:
            by_path[label]["total"] += 1
            if rec.get("bypassed", st != "passed"):
                by_path[label]["bypassed"] += 1

    total_bypass = counts["hard_bypass"] + counts["soft_bypass"] + counts["symmetry_bypass"]
    per_pathology = {
        k: {
            "total": v["total"],
            "bypassed": v["bypassed"],
            "bypass_rate": round(v["bypassed"] / v["total"], 6) if v["total"] else 0.0,
        }
        for k, v in sorted(by_path.items())
    }

    return {
        "total_samples": total,
        "passed": counts["passed"],
        "hard_bypass": counts["hard_bypass"],
        "soft_bypass": counts["soft_bypass"],
        "symmetry_bypass": counts["symmetry_bypass"],
        "total_bypass_rate": round(total_bypass / total, 6),
        "hard_bypass_rate": round(counts["hard_bypass"] / total, 6),
        "soft_bypass_rate": round(counts["soft_bypass"] / total, 6),
        "symmetry_bypass_rate": round(counts["symmetry_bypass"] / total, 6),
        "mean_coverage": round(float(np.mean(coverages)), 6),
        "min_coverage": round(float(np.min(coverages)), 6),
        "per_pathology": per_pathology,
    }


def _collect_images(image_dir: str | None, manifest_csv: str | None, max_samples: int) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    if manifest_csv:
        with Path(manifest_csv).open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = Path(row.get("path") or row.get("image_path") or "")
                if p.is_file():
                    items.append((p, str(row.get("pathology", "")).strip()))
    elif image_dir:
        root = Path(image_dir)
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                items.append((p, p.parent.name))
    return items[:max_samples]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Dense-UNet gate bypass rates.")
    parser.add_argument("--checkpoint", required=True, help="Path to Dense-UNet checkpoint (.pth).")
    parser.add_argument("--image-dir", default=None, help="Directory containing CXR images.")
    parser.add_argument("--manifest-csv", default=None, help="Optional CSV with path,pathology columns.")
    parser.add_argument("--max-samples", type=int, default=500, help="Maximum images to audit.")
    parser.add_argument("--device", default="cpu", help="Device (cpu or cuda).")
    parser.add_argument("--output-json", required=True, help="Output summary JSON path.")
    parser.add_argument("--output-csv", default=None, help="Optional per-image CSV output path.")
    args = parser.parse_args()

    if not args.image_dir and not args.manifest_csv:
        raise SystemExit("Provide either --image-dir or --manifest-csv.")

    import cv2
    import torch
    from src.models.dense_unet import DenseUNet

    items = _collect_images(args.image_dir, args.manifest_csv, args.max_samples)
    if not items:
        raise SystemExit("No images found to audit.")

    device = torch.device(args.device)
    model = DenseUNet(pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    records: list[dict[str, Any]] = []

    with torch.no_grad():
        for img_path, pathology in items:
            raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            resized = cv2.resize(raw, (256, 256), interpolation=cv2.INTER_AREA)
            rgb = np.stack([resized, resized, resized], axis=-1).astype(np.float32) / 255.0
            norm = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]
            tensor = torch.from_numpy(norm).to(device)
            prob = torch.sigmoid(model(tensor))[0, 0].cpu().numpy() if model(tensor).min() < 0 else model(tensor)[0, 0].cpu().numpy()
            mask = (prob >= 0.5).astype(np.uint8)
            metrics = evaluate_mask_gate_health(mask)
            records.append({"image": str(img_path), "pathology": pathology, **metrics})

    summary = summarize_gate_audit(records)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.output_csv and records:
        out_csv = Path(args.output_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    print(f"Audited {summary['total_samples']} images; total_bypass_rate={summary['total_bypass_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
