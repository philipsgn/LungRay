"""Validation Youden Calibration & Held-Out Test Evaluation for ConvNeXt-Tiny.

Runs strictly in inference mode (no training, no gradient updates) against a
trained ConvNeXt-Tiny checkpoint to:
1. Export a compact weights-only inference checkpoint and compute its SHA-256.
2. Calibrate 16 Youden's J decision thresholds on the validation splits ONLY.
3. Evaluate one-shot independent held-out test metrics across NIH-14 (Head A),
   TB (Head B), and COVIDx (Head C) and save JSON + CSV reports atomically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path in (str(PROJECT_ROOT), str(CURRENT_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import train_kaggle  # noqa: E402
from train_multitask_kaggle import calibrate_thresholds, collect_probabilities  # noqa: E402
from src.data.dataset import ChestXrayDataset  # noqa: E402
from src.data.ingestion import (  # noqa: E402
    audit_split_coverage,
    build_recursive_file_map,
    load_covid_dataframe,
    resolve_dataset_paths,
)
from src.data.transforms import get_val_transforms  # noqa: E402
from src.models.multi_task_net import MultiTaskChestXrayNet  # noqa: E402
from src.models.trainer import atomic_output, multitask_collate_fn  # noqa: E402
from src.utils.threshold_tuning import NIH_PATHOLOGY_NAMES, save_thresholds_json  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_convnext_checkpoint(explicit: Optional[str] = None) -> Path:
    """Finds the trained ConvNeXt-Tiny checkpoint from explicit path, Kaggle, or repo."""
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"ConvNeXt checkpoint not found: {candidate}")
        return candidate

    candidates: List[Path] = [
        Path("/kaggle/working/convnext_tiny/best_convnext_tiny.pth"),
        PROJECT_ROOT / "checkpoints" / "best_convnext_tiny.pth",
        PROJECT_ROOT / "results" / "10_12_convnext_tiny" / "convnext_tiny" / "best_convnext_tiny.pth",
    ]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for name in ("best_convnext_tiny.pth", "best_convnext_tiny_inference.pth"):
            candidates.extend(sorted(kaggle_input.rglob(name)))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Unable to find best_convnext_tiny.pth. Pass --checkpoint explicitly or mount the training output dataset."
    )


def export_inference_checkpoint(source_path: Path, dest_path: Path) -> Dict[str, Any]:
    """Strips optimizer/history states into a compact verified inference checkpoint."""
    source_sha = _sha256_file(source_path)
    raw = torch.load(source_path, map_location="cpu", weights_only=False)
    state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
    state_cpu = {key: value.detach().cpu().clone() for key, value in state.items()}
    payload = {
        "epoch": raw.get("epoch") if isinstance(raw, dict) else None,
        "stage": raw.get("stage", "validated") if isinstance(raw, dict) else "validated",
        "backbone_name": raw.get("backbone_name", "convnext_tiny") if isinstance(raw, dict) else "convnext_tiny",
        "img_size": int(raw.get("img_size", 512)) if isinstance(raw, dict) else 512,
        "best_val_score": raw.get("best_val_score") if isinstance(raw, dict) else None,
        "val_metrics": raw.get("val_metrics") if isinstance(raw, dict) else None,
        "source_training_checkpoint_sha256": source_sha,
        "model_state_dict": state_cpu,
    }
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(str(dest_path)) as temporary:
        torch.save(payload, temporary)
    return {
        "inference_checkpoint_path": str(dest_path.resolve()),
        "checkpoint_sha256": _sha256_file(dest_path),
        "source_training_checkpoint_sha256": source_sha,
        "epoch": payload["epoch"],
        "best_val_score": payload["best_val_score"],
        "val_metrics": payload["val_metrics"],
        "size_bytes": dest_path.stat().st_size,
    }


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Computes AUROC, sensitivity, specificity, and F1 at a fixed threshold."""
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.asarray(y_prob, dtype=np.float64).ravel()
    positives = int(np.sum(y_t == 1))
    negatives = int(np.sum(y_t == 0))
    preds = (y_p >= float(threshold)).astype(np.int32)
    tp = int(np.sum((preds == 1) & (y_t == 1)))
    tn = int(np.sum((preds == 0) & (y_t == 0)))
    fp = int(np.sum((preds == 1) & (y_t == 0)))
    fn = int(np.sum((preds == 0) & (y_t == 1)))
    auroc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else None
    sensitivity = float(tp / positives) if positives > 0 else None
    specificity = float(tn / negatives) if negatives > 0 else None
    f1_denom = 2 * tp + fp + fn
    f1 = float(2 * tp / f1_denom) if f1_denom > 0 else 0.0
    return {
        "samples": int(y_t.size),
        "positives": positives,
        "negatives": negatives,
        "threshold": round(float(threshold), 4),
        "auroc": round(auroc, 6) if auroc is not None else None,
        "sensitivity": round(sensitivity, 6) if sensitivity is not None else None,
        "specificity": round(specificity, 6) if specificity is not None else None,
        "f1": round(f1, 6),
    }


def _build_eval_loaders(
    paths: Dict[str, object],
    batch_size: int,
    allow_missing: bool,
) -> Dict[str, DataLoader]:
    """Builds audited validation and held-out test loaders for all 3 heads."""
    for split_key in ("nih_split_csv", "tb_split_csv"):
        split_path = paths.get(split_key)
        if not split_path or not os.path.exists(str(split_path)):
            raise FileNotFoundError(f"Required split CSV not found: {split_path}")

    df_nih = pd.read_csv(str(paths["nih_split_csv"]))
    df_tb = pd.read_csv(str(paths["tb_split_csv"]))
    df_covid = load_covid_dataframe(
        str(paths["covid_dir"]),
        split_dirs=[str(paths["split_dir"]), str(PROJECT_ROOT / "dataset" / "splits")],
    )

    train_kaggle.validate_training_splits(df_nih, "NIH", ["Patient ID", "Patient_ID", "patient_id"])
    train_kaggle.validate_training_splits(df_covid, "COVIDx", ["patient_id", "Patient_ID"])

    nih_col = train_kaggle._select_column(df_nih, ["Image Index", "filename", "image_id"])
    tb_col = train_kaggle._select_column(df_tb, ["filename", "Image Index", "image_id"])
    covid_col = train_kaggle._select_column(df_covid, ["filename", "Image Index", "image_id"])
    nih_label_col = train_kaggle._select_column(df_nih, ["Finding Labels", "label"])
    tb_label_col = train_kaggle._select_column(df_tb, ["label", "Finding Labels"])
    covid_label_col = train_kaggle._select_column(df_covid, ["label", "Finding Labels"])

    file_maps = {
        "NIH": build_recursive_file_map(str(paths["nih_dir"])),
        "COVIDx": build_recursive_file_map(str(paths["covid_dir"])),
        "TB": build_recursive_file_map(str(paths["tb_dir"])),
    }
    for name, frame in (("NIH", df_nih), ("COVIDx", df_covid), ("TB", df_tb)):
        _, total, pct = audit_split_coverage(frame, file_maps[name], name)
        if not allow_missing and total > 0 and pct < 100.0:
            raise AssertionError(f"{name} split coverage is {pct:.2f}% (< 100.00%).")

    val_transforms = get_val_transforms(image_size=512)
    ignore_missing = bool(allow_missing)
    num_workers = max(0, int(os.environ.get("LUNGRAY_NUM_WORKERS", "2" if os.name != "nt" else "0")))
    loader_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
        "prefetch_factor": 2 if num_workers > 0 else None,
        "worker_init_fn": train_kaggle._dataloader_worker_init if num_workers > 0 else None,
        "collate_fn": multitask_collate_fn,
    }

    loaders: Dict[str, DataLoader] = {}
    specs = [
        ("a", df_nih, str(paths["nih_dir"]), nih_col, nih_label_col, 0, 14, bool(paths["nih_pre_resized"]), file_maps["NIH"]),
        ("b", df_tb, str(paths["tb_dir"]), tb_col, tb_label_col, 1, 1, bool(paths["tb_pre_resized"]), file_maps["TB"]),
        ("c", df_covid, str(paths["covid_dir"]), covid_col, covid_label_col, 2, 1, bool(paths["covid_pre_resized"]), file_maps["COVIDx"]),
    ]
    for split_name in ("val", "test"):
        for suffix, df, img_dir, img_col, lbl_col, task_id, n_classes, pre_res, fmap in specs:
            subset = df[df["split"] == split_name].reset_index(drop=True)
            ds = ChestXrayDataset(
                df=subset,
                image_dir=img_dir,
                image_col=img_col,
                label_col=lbl_col,
                task_id=task_id,
                num_classes=n_classes,
                transforms=val_transforms,
                pre_resized=pre_res,
                ignore_missing=ignore_missing,
                file_map=fmap,
            )
            loader = DataLoader(ds, **loader_kwargs)
            if not allow_missing and len(loader) == 0:
                raise AssertionError(f"{split_name}_loader_{suffix} has zero batches.")
            loaders[f"{split_name}_loader_{suffix}"] = loader
    return loaders


def parse_args(argv=None) -> argparse.Namespace:
    default_out = "/kaggle/working/convnext_eval" if os.path.isdir("/kaggle") else str(PROJECT_ROOT / "results" / "10_12_convnext_tiny")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained best_convnext_tiny.pth")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=str, default=default_out)
    parser.add_argument("--thresholds-out", type=str, default=None)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    started = time.monotonic()
    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if os.path.isdir("/kaggle") and not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU required for full validation calibration and test evaluation")

    checkpoint_path = discover_convnext_checkpoint(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds_out = Path(args.thresholds_out) if args.thresholds_out else (output_dir / "optimal_thresholds_convnext.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ConvNeXt Eval] checkpoint={checkpoint_path} | device={device} | output_dir={output_dir}", flush=True)

    inference_meta = export_inference_checkpoint(
        checkpoint_path, output_dir / "best_convnext_tiny_inference.pth"
    )
    print(
        f"[Export] Weights-only inference checkpoint: {inference_meta['inference_checkpoint_path']} "
        f"({inference_meta['size_bytes'] / (1024 ** 2):.2f} MB | sha256={inference_meta['checkpoint_sha256']})",
        flush=True,
    )

    model = MultiTaskChestXrayNet(
        backbone_name="convnext_tiny",
        pretrained=False,
        img_size=512,
        num_classes_c=1,
        head_norm="layernorm",
    )
    state = torch.load(inference_meta["inference_checkpoint_path"], map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    paths = resolve_dataset_paths()
    loaders = _build_eval_loaders(paths, batch_size=args.batch_size, allow_missing=args.allow_missing)

    print("[Step 1/2] Calibrating Youden's J thresholds on validation splits ONLY...", flush=True)
    thresholds = calibrate_thresholds(model, loaders, device)
    thresholds["backbone"] = "convnext_tiny"
    thresholds["checkpoint"] = "best_convnext_tiny.pth"
    thresholds["checkpoint_sha256"] = inference_meta["checkpoint_sha256"]
    thresholds["source_training_checkpoint_sha256"] = inference_meta["source_training_checkpoint_sha256"]
    thresholds["epoch"] = inference_meta["epoch"]
    thresholds["calibration_split"] = "validation_all"
    thresholds["note"] = "Thresholds calibrated strictly on validation; independent test set never used for selection."

    thresholds_out.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(str(thresholds_out)) as temporary:
        save_thresholds_json(thresholds, temporary)
    print(f"[Calibration] Saved {thresholds_out}", flush=True)

    print("[Step 2/2] Running one-shot independent held-out test evaluation...", flush=True)
    probs_a, labels_a = collect_probabilities(model, loaders["test_loader_a"], "head_a", device)
    head_a_thresh = thresholds.get("head_a_nih_14", {})
    per_class_rows: List[Dict[str, Any]] = []
    if probs_a.size > 0 and labels_a.ndim == 2:
        for idx, name in enumerate(NIH_PATHOLOGY_NAMES):
            metrics = compute_binary_classification_metrics(
                labels_a[:, idx], probs_a[:, idx], float(head_a_thresh.get(name, 0.50))
            )
            per_class_rows.append({"pathology": name, **metrics})

    eligible_aucs = [row["auroc"] for row in per_class_rows if row["auroc"] is not None]
    macro_auc_a = float(np.mean(eligible_aucs)) if eligible_aucs else 0.0

    probs_b, labels_b = collect_probabilities(model, loaders["test_loader_b"], "head_b", device)
    tb_thresh = float(thresholds.get("head_b_tb", {}).get("threshold", 0.50))
    metrics_b = (
        compute_binary_classification_metrics(labels_b.ravel(), probs_b.ravel(), tb_thresh)
        if probs_b.size > 0
        else {"samples": 0, "auroc": None, "f1": 0.0}
    )

    probs_c, labels_c = collect_probabilities(model, loaders["test_loader_c"], "head_c", device)
    covid_thresh = float(thresholds.get("head_c_covid", {}).get("threshold", 0.50))
    metrics_c = (
        compute_binary_classification_metrics(labels_c.ravel(), probs_c.ravel(), covid_thresh)
        if probs_c.size > 0
        else {"samples": 0, "auroc": None, "f1": 0.0}
    )

    auc_b = float(metrics_b["auroc"] or 0.0)
    auc_c = float(metrics_c["auroc"] or 0.0)
    s_test = 0.40 * macro_auc_a + 0.30 * auc_b + 0.30 * auc_c

    per_class_csv = output_dir / "convnext_tiny_per_class_test_auroc.csv"
    with atomic_output(str(per_class_csv)) as temporary:
        pd.DataFrame(per_class_rows).to_csv(temporary, index=False)

    report = {
        "backbone": "convnext_tiny",
        "img_size": 512,
        "epoch": inference_meta["epoch"],
        "checkpoint_sha256": inference_meta["checkpoint_sha256"],
        "source_training_checkpoint_sha256": inference_meta["source_training_checkpoint_sha256"],
        "thresholds_path": str(thresholds_out.resolve()),
        "validation_metadata": inference_meta["val_metrics"],
        "independent_test": {
            "head_a_macro_auroc": round(macro_auc_a, 6),
            "head_a_samples": int(len(labels_a)),
            "head_a_mean_f1": round(float(np.mean([r["f1"] for r in per_class_rows])) if per_class_rows else 0.0, 6),
            "head_b_tb": metrics_b,
            "head_c_covid": metrics_c,
            "s_test_weighted": round(s_test, 6),
        },
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    report_path = output_dir / "convnext_tiny_independent_test_report.json"
    with atomic_output(str(report_path)) as temporary:
        Path(temporary).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== CONVNEXT-TINY INDEPENDENT TEST REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
