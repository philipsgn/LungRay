"""Frozen RAD-DINO, three linear heads; validation-only comparative study.

Usage (offline Hugging Face snapshot attached to Kaggle):
    python kaggle/train_raddino_probing.py --model-dir /kaggle/input/rad-dino/snapshot
Install the optional `probing` dependencies first. No random encoder fallback.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "kaggle"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from train_multitask_kaggle import calibrate_thresholds, collect_probabilities  # noqa: E402
import train_kaggle  # noqa: E402
from src.data.ingestion import resolve_dataset_paths  # noqa: E402
from src.models.losses import MaskedMultiTaskLoss  # noqa: E402
from src.models.trainer import MultiTaskTrainer, RuntimeBudgetExceeded, atomic_output  # noqa: E402
from src.utils.threshold_tuning import save_thresholds_json  # noqa: E402


class RadDinoTransform:
    """Use the checkpoint's resize/crop/normalization, not ImageNet transforms."""
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        return {"image": self.processor(images=image, return_tensors="pt")["pixel_values"][0]}


class RadDinoLinearProbe(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.backbone = encoder
        self.backbone_name = "microsoft/rad-dino"
        self.num_classes_c = 1
        self.img_size = getattr(encoder.config, "image_size", 518)
        if encoder.config.hidden_size != 768:
            raise ValueError("RAD-DINO probing requires a 768-dimensional encoder")
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head_a = nn.Linear(768, 14)
        self.head_b = nn.Linear(768, 1)
        self.head_c = nn.Linear(768, 1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(pixel_values=images).last_hidden_state[:, 0, :]
        return {name: getattr(self, name)(features) for name in ("head_a", "head_b", "head_c")}

    @torch.no_grad()
    def predict(self, images):
        return {name: torch.sigmoid(value) for name, value in self(images).items()}


def load_encoder(model_dir=None, allow_download=False):
    try:
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        raise RuntimeError("RAD-DINO requires the optional transformers/probing dependencies; install compatible wheels before starting the GPU session") from exc
    candidates = [str(model_dir)] if model_dir else ["microsoft/rad-dino"]
    if model_dir is None and Path("/kaggle/input").exists():
        candidates = [str(path.parent) for path in Path("/kaggle/input").rglob("config.json")
                      if "rad-dino" in str(path).lower() or "raddino" in str(path).lower()] + candidates
    errors = []
    for source in candidates:
        try:
            processor = AutoImageProcessor.from_pretrained(source, local_files_only=not allow_download)
            encoder = AutoModel.from_pretrained(source, local_files_only=not allow_download)
            return processor, encoder, source
        except (OSError, ValueError, ImportError) as error:
            errors.append(f"{source}: {error}")
    raise RuntimeError("Attach a complete RAD-DINO snapshot (config, processor and weights). Checked: " + " | ".join(errors))


def export_validation_metrics(model, loaders, device, directory, runtime_check=None):
    rows = []
    for head, key in (("head_a", "val_loader_a"), ("head_b", "val_loader_b"), ("head_c", "val_loader_c")):
        probs, labels = collect_probabilities(model, loaders[key], head, device, runtime_check=runtime_check)
        labels = labels.reshape(len(labels), -1)
        probs = probs.reshape(len(probs), -1)
        eligible = [index for index in range(labels.shape[1]) if len(np.unique(labels[:, index])) == 2]
        scores = [roc_auc_score(labels[:, index], probs[:, index]) for index in eligible]
        rows.append(dict(split="validation", head=head, samples=len(labels), eligible_classes=len(eligible),
                         total_classes=labels.shape[1], auroc=float(np.mean(scores)) if scores else float("nan")))
        with atomic_output(str(directory / f"validation_{head}_predictions.npz")) as temporary:
            with open(temporary, "wb") as handle:
                np.savez_compressed(handle, probabilities=probs, labels=labels)
    with atomic_output(str(directory / "raddino_validation_auroc.csv")) as temporary:
        pd.DataFrame(rows).to_csv(temporary, index=False)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--allow-download", action="store_true", help="Enable Hugging Face network downloads")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-batches", type=int, default=0, help="0 means a full training epoch")
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience (epochs without improvement > min-delta)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.001,
        help="Minimum S_val improvement required to reset early stopping",
    )
    parser.add_argument(
        "--max-runtime-minutes",
        type=float,
        default=180.0,
        help="Quota-safe wall-clock time budget in minutes (0 = disabled)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path (e.g. last_model.pth) to resume training from",
    )
    return parser.parse_args(argv)


def main(argv=None):
    run_started = time.monotonic()
    args = parse_args(argv)
    if args.epochs < 1 or args.batch_size < 3:
        raise ValueError("epochs must be positive; batch-size must include three tasks")
    if args.patience < 1 or not math.isfinite(args.min_delta) or args.min_delta < 0.0 or not math.isfinite(args.max_runtime_minutes) or args.max_runtime_minutes < 0:
        raise ValueError("patience must be >= 1 and min-delta must be >= 0")
    if os.path.isdir("/kaggle") and not torch.cuda.is_available():
        raise RuntimeError("Enable Kaggle GPU before starting RAD-DINO probing")

    if args.resume and not Path(args.resume).is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
    processor, encoder, source = load_encoder(args.model_dir, args.allow_download)
    model = RadDinoLinearProbe(encoder)
    paths = resolve_dataset_paths()
    output = Path(paths["output_dir"]) / "raddino_probing"
    results = Path(paths["results_dir"]) / "raddino_probing"
    results.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        gpu_desc = f"{torch.cuda.get_device_name(0)} ({vram_gb:.2f} GB VRAM)"
    else:
        gpu_desc = "CPU"
    max_runtime_budget = (
        float(args.max_runtime_minutes)
        if args.max_runtime_minutes is not None and args.max_runtime_minutes > 0
        else None
    )
    print(
        "[Config] "
        f"backbone=microsoft/rad-dino (source={source}) | img_size={model.img_size} | "
        f"epochs={args.epochs} | batch_size={args.batch_size} | lr={args.lr:.2e} | "
        f"patience={args.patience} | min_delta={args.min_delta:.4f} | "
        f"max_runtime={f'{max_runtime_budget:.1f}m' if max_runtime_budget else 'disabled'} | "
        f"resume={args.resume or 'fresh'} | device={device} ({gpu_desc})",
        flush=True,
    )

    loaders = train_kaggle.build_dataloaders(
        paths,
        args.batch_size,
        False,
        train_transform=RadDinoTransform(processor),
        val_transform=RadDinoTransform(processor),
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )
    trainer = MultiTaskTrainer(
        model,
        MaskedMultiTaskLoss(head_a_criterion="bce", head_c_criterion="bce"),
        optimizer=optimizer,
        lr_scheduler=scheduler,
        device=device,
        mixed_precision=True,
        early_stopping_patience=args.patience,
        early_stopping_min_delta=args.min_delta,
        max_runtime_minutes=max_runtime_budget,
        checkpoint_dir=str(output),
        results_dir=str(results),
        max_batches_per_epoch=args.max_batches or None,
    )
    trainer.runtime_started = run_started
    manifest = dict(
        model_source=source,
        processor=processor.to_dict(),
        encoder_frozen=True,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        patience=args.patience,
        min_delta=args.min_delta,
        max_runtime_minutes=max_runtime_budget,
        evaluation_split="validation",
        independent_test_evaluated=False,
    )
    if not args.resume and any((output / name).is_file() for name in ("best_raddino_probing.pth", "last_model.pth")):
        raise FileExistsError("Existing RAD-DINO run; use --resume or a fresh output directory")
    manifest_tmp = results / "run_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(manifest_tmp, results / "run_manifest.json")

    history_df = trainer.fit(
        loaders["train_loader"],
        loaders["val_loader_a"],
        loaders["val_loader_b"],
        loaders["val_loader_c"],
        epochs=args.epochs,
        save_name="best_raddino_probing.pth",
        resume_from=args.resume,
    )

    best_path = output / "best_raddino_probing.pth"
    thresholds_path = None
    calibration_status = "pending"
    if trainer.stop_reason == "quota" or trainer.runtime_exhausted():
        calibration_status = "deferred_quota"
        print("[Quota Guard] RAD-DINO metrics/calibration deferred; completed checkpoints preserved.", flush=True)
    elif not best_path.is_file():
        raise RuntimeError("No best checkpoint was produced; evaluation is aborted")
    else:
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best["model_state_dict"], strict=True)
        print(f"[Calibration] Loaded {best_path}", flush=True)
        try:
            export_validation_metrics(model, loaders, trainer.device, results, runtime_check=trainer.check_runtime)
            thresholds = calibrate_thresholds(model, loaders, trainer.device, runtime_check=trainer.check_runtime)
            trainer.check_runtime()
            thresholds["calibration_split"] = "validation_all"
            thresholds["checkpoint"] = str(best_path.resolve())
            thresholds_path = results / "optimal_thresholds_raddino.json"
            with atomic_output(str(thresholds_path)) as temporary:
                save_thresholds_json(thresholds, temporary)
            calibration_status = "completed"
            print(f"[Calibration] Saved {thresholds_path}", flush=True)
        except RuntimeBudgetExceeded:
            trainer.stop_reason = "quota"
            thresholds_path = None
            calibration_status = "deferred_quota"
            print("[Quota Guard] Post-training evaluation interrupted; thresholds deferred.", flush=True)

    run_summary = {
        "backbone": "microsoft/rad-dino",
        "model_source": source,
        "epochs_completed": int(len(history_df)),
        "best_val_score": round(float(trainer.best_val_score), 6),
        "checkpoint_path": str(best_path.resolve()) if best_path.is_file() else None,
        "stop_reason": trainer.stop_reason,
        "calibration_status": calibration_status,
        "thresholds_path": str(thresholds_path.resolve()) if thresholds_path else None,
        "validation_auroc_csv": str((results / "raddino_validation_auroc.csv").resolve()) if calibration_status == "completed" else None,
    }
    summary_path = results / "raddino_run_summary.json"
    summary_tmp = results / "raddino_run_summary.json.tmp"
    summary_tmp.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    os.replace(summary_tmp, summary_path)
    print(f"[Summary] Saved RAD-DINO run summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
