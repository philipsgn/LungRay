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
KAGGLE_INPUT = Path("/kaggle/input")
for path in (str(PROJECT_ROOT), str(CURRENT_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import train_kaggle  # noqa: E402
from train_multitask_kaggle import (  # noqa: E402
    calibrate_thresholds,
    collect_probabilities,
    load_frozen_anatomical_gate,
)
from src.data.dataset import ChestXrayDataset  # noqa: E402
from src.data.ingestion import (  # noqa: E402
    audit_split_coverage,
    build_recursive_file_map,
    load_covid_dataframe,
    resolve_dataset_paths,
)
from src.data.transforms import get_val_transforms  # noqa: E402
from src.explainability.grad_cam import MultiScaleGradCAMPlusPlus  # noqa: E402
from src.models.dense_unet import apply_mask_coverage_failsafe  # noqa: E402
from src.models.multi_task_net import MultiTaskChestXrayNet  # noqa: E402
from src.models.trainer import atomic_output, multitask_collate_fn  # noqa: E402
from src.utils.threshold_tuning import NIH_PATHOLOGY_NAMES, save_thresholds_json  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_convnext_checkpoint(explicit: Optional[str] = None, run_tag: str = "convnext_tiny") -> Path:
    """Finds the trained ConvNeXt-Tiny or AG-ConvNeXt-Tiny checkpoint from explicit path, Kaggle, or repo."""
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"ConvNeXt checkpoint not found: {candidate}")
        return candidate

    candidates: List[Path] = [
        Path(f"/kaggle/working/{run_tag}/best_{run_tag}.pth"),
        PROJECT_ROOT / "checkpoints" / f"best_{run_tag}.pth",
        PROJECT_ROOT / "results" / "11_12_ag_convnext_tiny" / "ag_convnext_tiny" / f"best_{run_tag}.pth",
        PROJECT_ROOT / "results" / "10_12_convnext_tiny" / "convnext_tiny" / f"best_{run_tag}.pth",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if KAGGLE_INPUT.is_dir():
        for name in (f"best_{run_tag}.pth", f"best_{run_tag}_inference.pth"):
            mounted = sorted(KAGGLE_INPUT.rglob(name))
            if len(mounted) > 1:
                raise RuntimeError("Multiple ConvNeXt checkpoints found; select --checkpoint explicitly")
            if mounted:
                return mounted[0]
    raise FileNotFoundError(
        f"Unable to find best_{run_tag}.pth. Pass --checkpoint explicitly or mount the training output dataset."
    )


def discover_anatomical_gate_checkpoint(
    explicit: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Path:
    """Finds frozen Dense-UNet gate weights and validates SHA-256 when provided."""
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"Anatomical gate checkpoint not found: {candidate}")
    else:
        candidates: List[Path] = [
            PROJECT_ROOT / "checkpoints" / "dense_unet_best.pth",
            Path("/kaggle/working/dense_unet_best.pth"),
        ]
        candidate = next((p for p in candidates if p.is_file()), None)
        if candidate is None and KAGGLE_INPUT.is_dir():
            mounted = sorted(KAGGLE_INPUT.rglob("dense_unet_best.pth"))
            if expected_sha256 and len(mounted) > 1:
                matched = [p for p in mounted if _sha256_file(p) == expected_sha256.lower()]
                if len(matched) == 1:
                    mounted = matched
            if len(mounted) > 1:
                raise RuntimeError("Multiple dense_unet_best.pth files found; pass --anatomical-gate-checkpoint explicitly")
            if mounted:
                candidate = mounted[0]
        if candidate is None:
            raise FileNotFoundError(
                "Missing dense_unet_best.pth for gated AG-ConvNeXt evaluation; pass --anatomical-gate-checkpoint explicitly."
            )

    if expected_sha256:
        actual = _sha256_file(candidate)
        if actual != expected_sha256.lower():
            raise ValueError(
                f"Anatomical gate SHA-256 mismatch for {candidate}: {actual} != {expected_sha256}"
            )
    return candidate


def export_inference_checkpoint(source_path: Path, dest_path: Path) -> Dict[str, Any]:
    """Strips optimizer/history states into a compact verified inference checkpoint."""
    if source_path.resolve() == dest_path.resolve():
        raise ValueError("Inference export must not overwrite the source training checkpoint")
    source_sha = _sha256_file(source_path)
    raw = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError("Checkpoint must contain a state dictionary")
    if raw.get("backbone_name", "convnext_tiny") != "convnext_tiny" or int(raw.get("img_size", 512)) != 512:
        raise ValueError("Expected a convnext_tiny checkpoint trained at 512px")
    if raw.get("stage", "validated") != "validated":
        raise ValueError("Use a validated best checkpoint, not pending trained/last weights")
    if raw.get("head_norm", "layernorm") != "layernorm":
        raise ValueError("ConvNeXt evaluation requires the training LayerNorm projection")
    state = raw.get("model_state_dict", raw.get("state_dict", raw))
    if not isinstance(state, dict) or not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Checkpoint state must contain only named tensors")
    if any(not torch.isfinite(value).all().item() for value in state.values() if value.is_floating_point()):
        raise ValueError("Checkpoint contains non-finite weights")
    # Validate before the atomic publication: incompatible weights must never replace a good export.
    validation_model = MultiTaskChestXrayNet(
        backbone_name="convnext_tiny", pretrained=False, img_size=512,
        num_classes_c=1, head_norm="layernorm",
    )
    validation_model.load_state_dict(state, strict=True)
    del validation_model
    state_cpu = {key: value.detach().cpu().clone() for key, value in state.items()}
    payload = {
        "epoch": raw.get("epoch") if isinstance(raw, dict) else None,
        "stage": raw.get("stage", "validated") if isinstance(raw, dict) else "validated",
        "backbone_name": raw.get("backbone_name", "convnext_tiny") if isinstance(raw, dict) else "convnext_tiny",
        "img_size": int(raw.get("img_size", 512)) if isinstance(raw, dict) else 512,
        "best_val_score": raw.get("best_val_score") if isinstance(raw, dict) else None,
        "val_metrics": raw.get("val_metrics") if isinstance(raw, dict) else None,
        "source_training_checkpoint_sha256": source_sha,
        "head_norm": "layernorm",
        "model_state_dict": state_cpu,
    }
    if isinstance(raw, dict) and raw.get("input_pipeline_identity") is not None:
        payload["input_pipeline_identity"] = raw["input_pipeline_identity"]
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
        "input_pipeline_identity": payload.get("input_pipeline_identity"),
        "size_bytes": dest_path.stat().st_size,
    }


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Computes AUROC, sensitivity, specificity, and F1 at a fixed threshold."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_prob, dtype=np.float64).ravel()
    if y_t.size == 0 or y_t.size != y_p.size:
        raise ValueError("Labels/probabilities must be nonempty and have equal lengths")
    if not np.isin(y_t, (0, 1)).all():
        raise ValueError("Labels must be binary 0/1 before integer conversion")
    if not np.isfinite(y_p).all() or ((y_p < 0) | (y_p > 1)).any():
        raise ValueError("Probabilities must be finite and lie in [0, 1]")
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and lie in [0, 1]")
    y_t = y_t.astype(np.int32)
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
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "auroc": round(auroc, 6) if auroc is not None else None,
        "sensitivity": round(sensitivity, 6) if sensitivity is not None else None,
        "specificity": round(specificity, 6) if specificity is not None else None,
        "f1": round(f1, 6),
    }


def _weighted_test_score(auc_a: Optional[float], auc_b: Optional[float], auc_c: Optional[float]) -> Optional[float]:
    """An undefined head AUROC is missing evidence, never an invented zero."""
    if any(value is None or not np.isfinite(value) for value in (auc_a, auc_b, auc_c)):
        return None
    return 0.40 * auc_a + 0.30 * auc_b + 0.30 * auc_c


def _validate_tb_splits(df: pd.DataFrame) -> None:
    """Reject image leakage, invalid labels and incomplete TB evaluation partitions."""
    filename = train_kaggle._select_column(df, ["filename", "Image Index", "image_id"])
    label = train_kaggle._select_column(df, ["label", "Finding Labels"])
    if "split" not in df or set(df["split"].unique()) != {"train", "val", "test"}:
        raise ValueError("TB requires explicit train/val/test splits")
    for column in (filename, label):
        if df[column].isna().any() or df[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"TB: missing {column} metadata")
    if not pd.to_numeric(df[label], errors="coerce").isin([0, 1]).all():
        raise ValueError("TB requires binary 0/1 labels")
    if df.groupby(filename)["split"].nunique().gt(1).any():
        raise ValueError("TB image leakage across partitions")
    if df.groupby(filename)[label].nunique().gt(1).any():
        raise ValueError("TB conflicting labels for the same image")
    for patient in ("patient_id", "Patient_ID", "Patient ID"):
        if patient in df:
            if df[patient].isna().any() or df[patient].astype(str).str.strip().eq("").any():
                raise ValueError("TB: missing patient metadata")
            if df.assign(_patient=df[patient].astype(str).str.strip()).groupby("_patient")["split"].nunique().gt(1).any():
                raise ValueError("TB patient leakage across partitions")
            break


def _build_eval_loaders(
    paths: Dict[str, object],
    batch_size: int,
    allow_missing: bool,
) -> Dict[str, DataLoader]:
    """Builds audited validation and held-out test loaders for all 3 heads."""
    if allow_missing:
        raise ValueError("--allow-missing is unsafe for independent evaluation: mock/filtered cohorts are forbidden")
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
    _validate_tb_splits(df_tb)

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
    num_workers = int(os.environ.get("LUNGRAY_NUM_WORKERS", "2" if os.name != "nt" else "0"))
    if num_workers < 0:
        raise ValueError("LUNGRAY_NUM_WORKERS must be nonnegative")
    train_kaggle.cv2.setNumThreads(0)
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


def evaluate_covid_in_lung_energy(
    model: MultiTaskChestXrayNet,
    loader: DataLoader,
    input_preprocessor: Any,
    device: torch.device,
    max_samples: int = 50,
) -> Dict[str, Any]:
    """Measures MultiScaleGradCAM++ COVID activation energy inside the Dense-UNet lung mask."""
    if max_samples <= 0 or input_preprocessor is None:
        return {"samples_audited": 0}
    model.eval()
    ratios: List[float] = []
    with MultiScaleGradCAMPlusPlus(model) as explainer:
        for batch in loader:
            if len(ratios) >= max_samples:
                break
            images = batch["images"].to(device)
            labels = batch["labels"]
            lbl_arr = torch.stack(labels).cpu().numpy() if isinstance(labels, list) else labels.cpu().numpy()
            pos_indices = [i for i, v in enumerate(lbl_arr.ravel()) if int(round(float(v))) == 1]
            if not pos_indices:
                continue
            for idx in pos_indices:
                if len(ratios) >= max_samples:
                    break
                raw_x = images[idx : idx + 1]
                gated_x = input_preprocessor(raw_x)
                with torch.no_grad():
                    gate_in = torch.nn.functional.interpolate(
                        raw_x,
                        size=(input_preprocessor.gate_input_size, input_preprocessor.gate_input_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                    mask_256 = input_preprocessor.gate_model.predict_mask_batch(gate_in, threshold=0.50, as_tensor=True)
                    mask_native = torch.nn.functional.interpolate(
                        mask_256.float(), size=raw_x.shape[-2:], mode="nearest"
                    )
                    mask_native = apply_mask_coverage_failsafe(mask_native)
                heatmap = explainer.generate(
                    gated_x, head_name="head_c", target_class_idx=0, fusion_weights=(0.4, 0.6)
                )
                mask_np = (mask_native[0, 0].cpu().numpy() > 0.5).astype(np.float32)
                total = float(np.sum(np.maximum(heatmap, 0.0)))
                ratio = float(np.sum(np.maximum(heatmap, 0.0) * mask_np) / total) if total > 1e-8 else 0.0
                ratios.append(ratio)

    if not ratios:
        return {"samples_audited": 0}
    return {
        "samples_audited": len(ratios),
        "mean_in_lung_energy": round(float(np.mean(ratios)), 4),
        "min_in_lung_energy": round(float(np.min(ratios)), 4),
        "pass_ge_80_pct_rate": round(float(np.mean([r >= 0.80 for r in ratios])), 4),
    }


def parse_args(argv=None) -> argparse.Namespace:
    default_out = "/kaggle/working/convnext_eval" if os.path.isdir("/kaggle") else str(PROJECT_ROOT / "results" / "10_12_convnext_tiny")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained checkpoint")
    parser.add_argument("--run-tag", type=str, default="convnext_tiny", help="Output tag (e.g., convnext_tiny or ag_convnext_tiny)")
    parser.add_argument("--anatomical-gate-checkpoint", type=str, default=None, help="Frozen Dense-UNet gate path when evaluating AG-ConvNeXt")
    parser.add_argument("--eval-xai-lung-samples", type=int, default=50, help="COVIDx positive samples for Grad-CAM++ lung energy audit (0=skip)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=str, default=default_out)
    parser.add_argument("--thresholds-out", type=str, default=None)
    parser.add_argument("--allow-missing", action="store_true", help="Deprecated: refused to prevent mock images in clinical evaluation")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    started = time.monotonic()
    args = parse_args(argv)
    if args.allow_missing:
        raise ValueError("--allow-missing is unsafe for independent evaluation; attach the complete audited dataset")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    run_tag = args.run_tag.strip() or "convnext_tiny"
    if run_tag in {".", ".."} or Path(run_tag).name != run_tag:
        raise ValueError(f"Invalid --run-tag: {args.run_tag!r}")
    if os.path.isdir("/kaggle") and not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU required for full validation calibration and test evaluation")

    checkpoint_path = discover_convnext_checkpoint(args.checkpoint, run_tag=run_tag)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    default_thresh_name = "optimal_thresholds_convnext.json" if run_tag == "convnext_tiny" else f"optimal_thresholds_{run_tag}.json"
    thresholds_out = Path(args.thresholds_out) if args.thresholds_out else (output_dir / default_thresh_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ConvNeXt Eval] run_tag={run_tag} | checkpoint={checkpoint_path} | device={device} | output_dir={output_dir}", flush=True)

    inference_meta = export_inference_checkpoint(
        checkpoint_path, output_dir / f"best_{run_tag}_inference.pth"
    )
    print(
        f"[Export] Weights-only inference checkpoint: {inference_meta['inference_checkpoint_path']} "
        f"({inference_meta['size_bytes'] / (1024 ** 2):.2f} MB | sha256={inference_meta['checkpoint_sha256']})",
        flush=True,
    )

    pipeline_identity = inference_meta.get("input_pipeline_identity")
    input_preprocessor = None
    gate_ckpt_resolved = None
    if pipeline_identity is not None or args.anatomical_gate_checkpoint:
        gate_ckpt_resolved = discover_anatomical_gate_checkpoint(
            args.anatomical_gate_checkpoint,
            expected_sha256=(pipeline_identity or {}).get("gate_sha256"),
        )
        input_preprocessor = load_frozen_anatomical_gate(str(gate_ckpt_resolved), device)
        print(f"[Anatomical Gate] Loaded frozen Dense-UNet from {gate_ckpt_resolved}", flush=True)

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
    if input_preprocessor is not None:
        thresholds = calibrate_thresholds(model, loaders, device, None, None, input_preprocessor)
    else:
        thresholds = calibrate_thresholds(model, loaders, device)
    thresholds["backbone"] = "convnext_tiny"
    thresholds["run_tag"] = run_tag
    thresholds["checkpoint"] = f"best_{run_tag}.pth"
    thresholds["checkpoint_sha256"] = inference_meta["checkpoint_sha256"]
    thresholds["source_training_checkpoint_sha256"] = inference_meta["source_training_checkpoint_sha256"]
    thresholds["epoch"] = inference_meta["epoch"]
    thresholds["calibration_split"] = "validation_all"
    if pipeline_identity is not None:
        thresholds["input_pipeline_identity"] = pipeline_identity
    thresholds["note"] = "Thresholds calibrated strictly on validation; independent test set never used for selection."

    thresholds_out.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(str(thresholds_out)) as temporary:
        save_thresholds_json(thresholds, temporary)
    print(f"[Calibration] Saved {thresholds_out}", flush=True)

    print("[Step 2/2] Running one-shot independent held-out test evaluation...", flush=True)
    def _collect_test(loader_key: str, head_name: str):
        if input_preprocessor is not None:
            return collect_probabilities(model, loaders[loader_key], head_name, device, None, None, input_preprocessor)
        return collect_probabilities(model, loaders[loader_key], head_name, device)

    probs_a, labels_a = _collect_test("test_loader_a", "head_a")
    head_a_thresh = thresholds.get("head_a_nih_14", {})
    per_class_rows: List[Dict[str, Any]] = []
    if probs_a.size > 0 and labels_a.ndim == 2:
        for idx, name in enumerate(NIH_PATHOLOGY_NAMES):
            metrics = compute_binary_classification_metrics(
                labels_a[:, idx], probs_a[:, idx], float(head_a_thresh.get(name, 0.50))
            )
            per_class_rows.append({"pathology": name, **metrics})

    eligible_aucs = [row["auroc"] for row in per_class_rows if row["auroc"] is not None]
    macro_auc_a = float(np.mean(eligible_aucs)) if eligible_aucs else None

    probs_b, labels_b = _collect_test("test_loader_b", "head_b")
    tb_thresh = float(thresholds.get("head_b_tb", {}).get("threshold", 0.50))
    metrics_b = (
        compute_binary_classification_metrics(labels_b.ravel(), probs_b.ravel(), tb_thresh)
        if probs_b.size > 0
        else {"samples": 0, "auroc": None, "f1": 0.0}
    )

    probs_c, labels_c = _collect_test("test_loader_c", "head_c")
    covid_thresh = float(thresholds.get("head_c_covid", {}).get("threshold", 0.50))
    metrics_c = (
        compute_binary_classification_metrics(labels_c.ravel(), probs_c.ravel(), covid_thresh)
        if probs_c.size > 0
        else {"samples": 0, "auroc": None, "f1": 0.0}
    )

    s_test = _weighted_test_score(macro_auc_a, metrics_b.get("auroc"), metrics_c.get("auroc"))

    per_class_csv = output_dir / f"{run_tag}_per_class_test_auroc.csv"
    with atomic_output(str(per_class_csv)) as temporary:
        pd.DataFrame(per_class_rows).to_csv(temporary, index=False)

    report: Dict[str, Any] = {
        "backbone": "convnext_tiny",
        "run_tag": run_tag,
        "img_size": 512,
        "epoch": inference_meta["epoch"],
        "checkpoint_sha256": inference_meta["checkpoint_sha256"],
        "source_training_checkpoint_sha256": inference_meta["source_training_checkpoint_sha256"],
        "thresholds_path": str(thresholds_out.resolve()),
        "validation_metadata": inference_meta["val_metrics"],
        "evaluation_protocol": {
            "view": "single_original",
            "temperature": 1.0,
            "precision": "cuda_autocast" if device.type == "cuda" else "cpu_float32",
            "cpu_cuda_parity_measured": False,
            "allow_missing": False,
        },
        "independent_test": {
            "head_a_macro_auroc": round(macro_auc_a, 6) if macro_auc_a is not None else None,
            "head_a_eligible_auroc_classes": len(eligible_aucs),
            "head_a_samples": int(len(labels_a)),
            "head_a_mean_f1": round(float(np.mean([r["f1"] for r in per_class_rows])) if per_class_rows else 0.0, 6),
            "head_b_tb": metrics_b,
            "head_c_covid": metrics_c,
            "s_test_weighted": round(s_test, 6) if s_test is not None else None,
        },
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    if pipeline_identity is not None:
        report["input_pipeline_identity"] = pipeline_identity
        report["anatomical_gate_checkpoint"] = str(gate_ckpt_resolved)
    if input_preprocessor is not None and args.eval_xai_lung_samples > 0 and "test_loader_c" in loaders:
        report["head_c_xai_lung_audit"] = evaluate_covid_in_lung_energy(
            model, loaders["test_loader_c"], input_preprocessor, device, max_samples=args.eval_xai_lung_samples
        )

    report_path = output_dir / f"{run_tag}_independent_test_report.json"
    with atomic_output(str(report_path)) as temporary:
        Path(temporary).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    print(f"=== {run_tag.upper()} INDEPENDENT TEST REPORT ===", flush=True)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
