"""
LungRay Optimized Multi-Task Training Script for Kaggle GPU
===========================================================
``kaggle/train_multitask_kaggle.py`` (TASK-013)

Production training entrypoint for the 3-Head CADx network with:
- Clinically tuned head criteria: class-weighted Focal Loss (default) or
  Asymmetric Loss for Head A, BCE for Head B, Focal/ASL/BCE for Head C.
- AMP, Cosine Annealing, early stopping, atomic checkpoints, and resume support
  via :class:`src.models.trainer.MultiTaskTrainer`.
- Post-training decision-threshold calibration on the validation splits using
  Youden's J statistic (per-NIH-pathology tau_c, tau_B for TB, tau_C for COVID).
- Dataset construction, 60:25:15 balanced sampler, and curve plotting are reused
  from ``kaggle/train_kaggle.py`` to keep a single source of truth.

Usage:
    python kaggle/train_multitask_kaggle.py --head-a-criterion focal
    python kaggle/train_multitask_kaggle.py --head-a-criterion asl --resume
"""
import argparse
import hashlib
import json
import math
import time
import os
import sys
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
for path in (project_root, current_dir):
    if path not in sys.path:
        sys.path.insert(0, path)

import train_kaggle  # noqa: E402  (shared dataloader/plotting pipeline)

from src.data.ingestion import resolve_dataset_paths  # noqa: E402
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.models.dense_unet import DenseUNet, apply_dilated_soft_mask_tensor  # noqa: E402
from src.models.losses import MaskedMultiTaskLoss  # noqa: E402
from src.models.multi_task_net import MultiTaskChestXrayNet  # noqa: E402
from src.models.trainer import MultiTaskTrainer, RuntimeBudgetExceeded, atomic_output  # noqa: E402
from src.utils.threshold_tuning import (  # noqa: E402
    NIH_PATHOLOGY_NAMES,
    find_best_threshold_youden,
    save_thresholds_json,
    tune_multilabel_thresholds,
)


NIH_POSITIVE_COUNTS = [
    11559, 2776, 13317, 19894, 5782, 6331, 1431,
    5302, 4667, 2303, 2516, 1686, 3385, 227,
]
NIH_TOTAL_IMAGES = 112120


def build_pos_weights(clamp: float = 50.0) -> torch.Tensor:
    """Class-balanced positive weights for the 14 NIH pathologies.

    ``pos_weight_c = (N_neg / N_pos)`` clipped at ``clamp`` so ultra-rare
    findings (Hernia: 227/112120) do not destabilize early optimization.
    """
    counts = torch.tensor(NIH_POSITIVE_COUNTS, dtype=torch.float32).clamp(min=1.0)
    weights = (float(NIH_TOTAL_IMAGES) - counts) / counts
    return weights.clamp(max=float(clamp))


def build_criterion(args: argparse.Namespace) -> MaskedMultiTaskLoss:
    """Builds the masked multi-task criterion for the requested strategies."""
    kwargs = {
        "weights": {"head_a": 1.0, "head_b": 0.8, "head_c": 0.8},
        "head_a_criterion": args.head_a_criterion,
        "focal_gamma": args.focal_gamma,
        "focal_alpha": args.focal_alpha,
        "asl_gamma_neg": args.asl_gamma_neg,
        "asl_gamma_pos": args.asl_gamma_pos,
        "asl_clip": args.asl_clip,
        "head_c_criterion": args.head_c_criterion,
    }

    if args.head_a_criterion == "bce":
        kwargs["pos_weight_a"] = build_pos_weights(args.pos_weight_clamp)
    elif args.head_a_criterion == "focal":
        kwargs["focal_pos_weight_a"] = build_pos_weights(args.pos_weight_clamp)

    return MaskedMultiTaskLoss(**kwargs)


class FrozenAnatomicalGatePreprocessor:
    """Applies a frozen Dense-UNet soft lung mask in [0, 1] pixel space before ImageNet normalization."""

    def __init__(self, gate_model: DenseUNet, gate_input_size: int = 256):
        self.gate_model = gate_model.eval()
        for parameter in self.gate_model.parameters():
            parameter.requires_grad_(False)
        self.gate_input_size = int(gate_input_size)
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, normalized_images: torch.Tensor) -> torch.Tensor:
        self.gate_model.eval()
        device = normalized_images.device
        gate_param = next(self.gate_model.parameters(), None)
        if gate_param is not None and gate_param.device != device:
            self.gate_model.to(device)

        mean = self._mean.to(device=device, dtype=normalized_images.dtype)
        std = self._std.to(device=device, dtype=normalized_images.dtype)

        # Match serving's pixel-space ordering; tensor and OpenCV mask kernels differ.
        pixel_images = (normalized_images * std + mean).clamp_(0.0, 1.0)

        gate_input = F.interpolate(
            normalized_images,
            size=(self.gate_input_size, self.gate_input_size),
            mode="bilinear",
            align_corners=False,
        )
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            masks_256 = self.gate_model.predict_mask_batch(gate_input, threshold=0.50, as_tensor=True)

        masks_native = F.interpolate(
            masks_256.to(dtype=pixel_images.dtype),
            size=pixel_images.shape[-2:],
            mode="nearest",
        )
        gated_pixels = apply_dilated_soft_mask_tensor(pixel_images, masks_native)
        return (gated_pixels - mean) / std


def _extract_state_dict(payload: object) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict) and isinstance(payload.get("model_state_dict"), dict):
        return payload["model_state_dict"]
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        return payload["state_dict"]
    if isinstance(payload, dict):
        return payload
    raise ValueError("Checkpoint payload does not contain a valid state dictionary")


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_anatomical_gate(checkpoint_path: str, device: torch.device) -> FrozenAnatomicalGatePreprocessor:
    """Loads Dense-UNet strictly on CPU, freezes all weights, moves to target device, and returns preprocessor."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    gate_model = DenseUNet(pretrained=False)
    gate_model.load_state_dict(_extract_state_dict(payload), strict=True)
    gate_model.to(device)
    gate_model.eval()
    for parameter in gate_model.parameters():
        parameter.requires_grad_(False)
    return FrozenAnatomicalGatePreprocessor(gate_model, gate_input_size=256)


def load_initial_weights(model: MultiTaskChestXrayNet, checkpoint_path: str, expected_backbone: str) -> None:
    """Loads warm-start classifier weights on CPU with strict=True before moving to GPU/optimizer setup."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and payload.get("backbone_name") and payload.get("backbone_name") != expected_backbone:
        raise ValueError(
            f"Init checkpoint backbone mismatch: expected {expected_backbone!r}, got {payload.get('backbone_name')!r}"
        )
    if isinstance(payload, dict):
        for key, actual in (("img_size", getattr(model, "img_size", None)),
                            ("head_norm", getattr(model, "head_norm_name", None))):
            if key in payload and payload[key] is not None and payload[key] != actual:
                raise ValueError(f"Init checkpoint {key} mismatch: {payload[key]!r} != {actual!r}")
    model.load_state_dict(_extract_state_dict(payload), strict=True)


@torch.no_grad()
def collect_probabilities(
    model: MultiTaskChestXrayNet,
    loader,
    head_name: str,
    device: torch.device,
    max_batches: Optional[int] = None,
    runtime_check=None,
    input_preprocessor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collects (probabilities, labels) for one head from a single-task loader."""
    model.eval()
    all_probs = []
    all_labels = []

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        if runtime_check is not None:
            runtime_check()
        images = batch["images"].to(device)
        if input_preprocessor is not None:
            images = input_preprocessor(images)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            probs = model.predict(images)[head_name].float().cpu().numpy()
        labels = batch["labels"]
        if isinstance(labels, list):
            labels = torch.stack(labels).cpu().numpy()
        else:
            labels = labels.cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels)
        if batch_idx == 0 or (batch_idx + 1) % 50 == 0 or batch_idx + 1 == len(loader):
            print(f"[Calibration] {head_name}: batch {batch_idx + 1}/{len(loader)}", flush=True)

    if not all_probs:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def calibrate_thresholds(
    model: MultiTaskChestXrayNet,
    loaders: Dict[str, object],
    device: torch.device,
    max_batches: Optional[int] = None,
    runtime_check=None,
    input_preprocessor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, object]:
    """Derives clinical decision thresholds with Youden's J statistic."""
    thresholds: Dict[str, object] = {
        "version": "TASK-013",
        "default_fallback_threshold": 0.50,
    }

    probs_a, labels_a = collect_probabilities(
        model, loaders["val_loader_a"], "head_a", device, max_batches, runtime_check, input_preprocessor
    )
    if probs_a.size > 0:
        thresholds["head_a_nih_14"] = tune_multilabel_thresholds(
            labels_a,
            probs_a,
            class_names=NIH_PATHOLOGY_NAMES,
            method="youden",
        )

    binary_specs = [
        ("val_loader_b", "head_b", "head_b_tb", "Tuberculosis"),
        ("val_loader_c", "head_c", "head_c_covid", "COVID-19"),
    ]
    for loader_key, head_name, output_key, positive_class in binary_specs:
        probs, labels = collect_probabilities(
            model, loaders[loader_key], head_name, device, max_batches, runtime_check, input_preprocessor
        )
        if probs.size == 0:
            continue
        best_threshold, best_j = find_best_threshold_youden(
            labels.ravel(), probs.ravel()
        )
        thresholds[output_key] = {
            "threshold": round(float(best_threshold), 4),
            "youden_j": round(float(best_j), 4),
            "positive_class": positive_class,
        }

    return thresholds


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LungRay Optimized Multi-Task Training on Kaggle GPU"
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-backbone", type=float, default=None, help="Differential learning rate for backbone")
    parser.add_argument("--lr-heads", type=float, default=None, help="Differential learning rate for classification heads")
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument(
        "--backbone",
        type=str,
        default="convnext_tiny",
        choices=["convnext_tiny", "densenet121", "resnet50"],
        help="Shared encoder architecture: convnext_tiny, densenet121, resnet50",
    )
    parser.add_argument(
        "--head-norm",
        type=str,
        default="layernorm",
        choices=["layernorm", "batchnorm", "none"],
    )
    parser.add_argument(
        "--head-a-criterion",
        type=str,
        default="focal",
        choices=["bce", "focal", "asl"],
    )
    parser.add_argument(
        "--head-c-criterion",
        type=str,
        default="focal",
        choices=["bce", "focal", "asl"],
    )
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--asl-gamma-neg", type=float, default=4.0)
    parser.add_argument("--asl-gamma-pos", type=float, default=1.0)
    parser.add_argument("--asl-clip", type=float, default=0.05)
    parser.add_argument(
        "--pos-weight-clamp",
        type=float,
        default=50.0,
        help="Upper bound for per-class NIH positive weights",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=600,
        help="Cap training batches per epoch for Kaggle limits (0 = full epoch)",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=120,
        help="Cap validation batches per head for monitoring (0 = full)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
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
        default=300.0,
        help="Quota-safe wall-clock time budget in minutes (0 = disabled)",
    )
    parser.add_argument(
        "--save-name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional isolated run directory tag (defaults to backbone name, e.g., ag_convnext_tiny)",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="Warm-start model checkpoint loaded with strict=True on CPU before optimization",
    )
    parser.add_argument(
        "--anatomical-gate-checkpoint",
        type=str,
        default=None,
        help="Frozen Dense-UNet checkpoint path for on-the-fly dilated soft lung masking",
    )
    parser.add_argument("--grad-checkpointing", action="store_true", help="Trade compute for lower training activation memory")
    parser.add_argument("--from-scratch", action="store_true", help="Explicitly train without pretrained weights")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument(
        "--thresholds-out",
        type=str,
        default=None,
        help="Defaults to configs/optimal_thresholds_convnext.json for ConvNeXt",
    )
    return parser.parse_args(argv)



def build_optimizer(model, args):
    """Resolve each LR independently so a partial override retains two groups."""
    convnext = "convnext" in args.backbone
    backbone_lr = args.lr_backbone if args.lr_backbone is not None else (2e-5 if convnext else args.lr)
    heads_lr = args.lr_heads if args.lr_heads is not None else (1e-4 if convnext else args.lr)
    decay = args.weight_decay if args.weight_decay is not None else (1e-2 if convnext else 1e-5)
    heads = list(model.head_a.parameters()) + list(model.head_b.parameters()) + list(model.head_c.parameters())
    head_ids = {id(parameter) for parameter in heads}
    backbone = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    return torch.optim.AdamW([
        {"params": backbone, "lr": backbone_lr, "name": "backbone"},
        {"params": heads, "lr": heads_lr, "name": "heads"},
    ], weight_decay=decay)

def main() -> None:
    run_started = time.monotonic()
    args = parse_args()

    if args.epochs < 1 or args.batch_size < 3:
        raise ValueError("epochs must be positive and batch-size must include all three tasks")
    if args.patience < 1 or not math.isfinite(args.min_delta) or args.min_delta < 0.0 or not math.isfinite(args.max_runtime_minutes) or args.max_runtime_minutes < 0:
        raise ValueError("patience must be >= 1 and min-delta must be >= 0")
    if args.resume and args.init_checkpoint:
        raise ValueError("--resume cannot be combined with --init-checkpoint")
    run_tag = (args.run_tag.strip() if args.run_tag is not None else args.backbone)
    if not run_tag or run_tag in {".", ".."} or Path(run_tag).name != run_tag:
        raise ValueError(f"Invalid --run-tag: {args.run_tag!r}")
    if args.init_checkpoint and not os.path.isfile(args.init_checkpoint):
        raise FileNotFoundError(f"Init checkpoint not found: {args.init_checkpoint}")
    if args.anatomical_gate_checkpoint and not os.path.isfile(args.anatomical_gate_checkpoint):
        raise FileNotFoundError(f"Anatomical gate checkpoint not found: {args.anatomical_gate_checkpoint}")
    if os.path.isdir("/kaggle") and not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU required; enable a GPU accelerator before training")
    paths = resolve_dataset_paths()
    paths["output_dir"] = os.path.join(str(paths["output_dir"]), run_tag)
    paths["results_dir"] = os.path.join(str(paths["results_dir"]), run_tag)
    args.save_name = args.save_name or f"best_{run_tag}.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        gpu_desc = f"{torch.cuda.get_device_name(0)} ({vram_gb:.2f} GB VRAM)"
    else:
        gpu_desc = "CPU"
    resume_path = (
        os.path.join(str(paths["output_dir"]), "last_model.pth")
        if args.resume
        else None
    )
    if resume_path and not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    if not args.resume and any(os.path.isfile(os.path.join(str(paths["output_dir"]), name)) for name in (args.save_name, "last_model.pth")):
        raise FileExistsError("Existing training checkpoints; use --resume or select a new run directory")
    max_runtime_budget = (
        float(args.max_runtime_minutes)
        if args.max_runtime_minutes is not None and args.max_runtime_minutes > 0
        else None
    )
    print(
        "[Config] "
        f"backbone={args.backbone} | run_tag={run_tag} | img_size=512 | epochs={args.epochs} | "
        f"batch_size={args.batch_size} | patience={args.patience} | "
        f"min_delta={args.min_delta:.4f} | "
        f"max_runtime={f'{max_runtime_budget:.1f}m' if max_runtime_budget else 'disabled'} | "
        f"init={args.init_checkpoint or 'none'} | "
        f"gate={args.anatomical_gate_checkpoint or 'none'} | "
        f"resume={resume_path or 'fresh'} | device={device} ({gpu_desc})",
        flush=True,
    )

    loaders = train_kaggle.build_dataloaders(
        paths, batch_size=args.batch_size, allow_missing=args.allow_missing
    )

    model = MultiTaskChestXrayNet(
        backbone_name=args.backbone,
        pretrained=not args.from_scratch and not args.resume and not args.init_checkpoint,
        img_size=512,
        num_classes_c=1,
        head_norm=args.head_norm,
    )
    if args.init_checkpoint and not args.resume:
        load_initial_weights(model, args.init_checkpoint, args.backbone)
        print(f"[Warm-Start] Loaded initial weights (strict=True) from {args.init_checkpoint}", flush=True)
    if args.grad_checkpointing:
        setter = getattr(model.backbone, "set_grad_checkpointing", None)
        if not callable(setter):
            raise ValueError("Selected backbone does not support gradient checkpointing")
        setter(True)
    criterion = build_criterion(args)

    if not args.from_scratch and not args.resume and not args.init_checkpoint and not getattr(model.backbone, "pretrained_loaded", False):
        raise RuntimeError("Pretrained encoder unavailable. Attach offline weights or explicitly use --from-scratch.")
    # Strict CPU warm-start is complete; establish final parameter objects before optimizer construction.
    model = model.to(device)
    input_preprocessor = None
    input_pipeline_identity = None
    if args.anatomical_gate_checkpoint:
        input_preprocessor = load_frozen_anatomical_gate(args.anatomical_gate_checkpoint, device)
        input_pipeline_identity = {
            "version": 1,
            "gate_sha256": _sha256_file(args.anatomical_gate_checkpoint),
            "gate_input_size": input_preprocessor.gate_input_size,
            "masking": "pixel_space_dilated_soft_mask_tensor_v1",
        }
        print(f"[Anatomical Gate] Loaded frozen Dense-UNet (strict=True) from {args.anatomical_gate_checkpoint}", flush=True)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )

    trainer = MultiTaskTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        device=device,
        mixed_precision=True,
        early_stopping_patience=args.patience,
        early_stopping_min_delta=args.min_delta,
        max_runtime_minutes=max_runtime_budget,
        checkpoint_dir=str(paths["output_dir"]),
        results_dir=str(paths["results_dir"]),
        max_batches_per_epoch=args.max_batches if args.max_batches > 0 else None,
        max_val_batches_per_head=(
            args.max_val_batches if args.max_val_batches > 0 else None
        ),
        log_interval=50,
        input_preprocessor=input_preprocessor,
        input_pipeline_identity=input_pipeline_identity,
    )

    trainer.runtime_started = run_started

    print(
        f"[Criterion] Head A={args.head_a_criterion} | Head B=bce | "
        f"Head C={args.head_c_criterion} | head_norm={args.head_norm}",
        flush=True,
    )
    print(f"\n[MultiTaskTrainer] Launching {args.epochs} epochs on {device}...", flush=True)

    history_df = trainer.fit(
        train_loader=loaders["train_loader"],
        val_loader_a=loaders["val_loader_a"],
        val_loader_b=loaders["val_loader_b"],
        val_loader_c=loaders["val_loader_c"],
        epochs=args.epochs,
        save_name=args.save_name,
        resume_from=resume_path,
    )

    best_path = os.path.join(str(paths["output_dir"]), args.save_name)
    thresholds_path = None
    calibration_status = "disabled" if args.no_calibrate else "pending"
    if not os.path.isfile(best_path):
        if trainer.stop_reason != "quota":
            raise RuntimeError("No best checkpoint was produced; calibration is aborted")
        calibration_status = "deferred_quota_no_validated_checkpoint"
        best_path = None
    elif trainer.stop_reason == "quota" or trainer.runtime_exhausted():
        calibration_status = "deferred_quota"
        print("[Quota Guard] Preserved best/last; full-validation calibration deferred.", flush=True)
    else:
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print(f"[Calibration] Loaded best checkpoint from {best_path}", flush=True)
        train_kaggle.plot_and_save_curves(history_df, os.path.join(str(paths["results_dir"]), "multitask_training_curves.png"))
        if not args.no_calibrate:
            try:
                thresholds = calibrate_thresholds(
                    model,
                    loaders,
                    device,
                    runtime_check=trainer.check_runtime,
                    input_preprocessor=input_preprocessor,
                )
                trainer.check_runtime()
                thresholds_out = args.thresholds_out or os.path.join("configs", f"optimal_thresholds_{run_tag}.json")
                thresholds["backbone"] = args.backbone
                thresholds["run_tag"] = run_tag
                thresholds["checkpoint"] = os.path.abspath(best_path)
                thresholds["checkpoint_sha256"] = _sha256_file(best_path)
                thresholds["calibration_split"] = "validation_all"
                if args.init_checkpoint:
                    thresholds["init_checkpoint"] = os.path.abspath(args.init_checkpoint)
                if args.anatomical_gate_checkpoint:
                    thresholds["anatomical_gate_checkpoint"] = os.path.abspath(args.anatomical_gate_checkpoint)
                thresholds["input_pipeline_identity"] = input_pipeline_identity
                os.makedirs(os.path.dirname(os.path.abspath(thresholds_out)), exist_ok=True)
                with atomic_output(thresholds_out) as temporary:
                    save_thresholds_json(thresholds, temporary)
                thresholds_path = os.path.abspath(thresholds_out)
                calibration_status = "completed"
                print(f"[Calibration] Optimal thresholds saved to {thresholds_out}", flush=True)
            except RuntimeBudgetExceeded:
                trainer.stop_reason = "quota"
                calibration_status = "deferred_quota"
                print("[Quota Guard] Calibration interrupted; no partial threshold artifact published.", flush=True)

    run_summary = {
        "backbone": args.backbone,
        "run_tag": run_tag,
        "epochs_completed": int(len(history_df)),
        "best_val_score": round(float(trainer.best_val_score), 6),
        "checkpoint_path": os.path.abspath(best_path) if best_path else None,
        "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
        "anatomical_gate_checkpoint": os.path.abspath(args.anatomical_gate_checkpoint) if args.anatomical_gate_checkpoint else None,
        "input_pipeline_identity": input_pipeline_identity,
        "stop_reason": trainer.stop_reason,
        "calibration_status": calibration_status,
        "thresholds_path": thresholds_path,
    }
    summary_path = os.path.join(str(paths["results_dir"]), "run_summary.json")
    summary_tmp = f"{summary_path}.tmp"
    with open(summary_tmp, "w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2)
    os.replace(summary_tmp, summary_path)
    print(f"[Summary] Saved run summary to {summary_path}", flush=True)

    print("[Done] Optimized Multi-Task Training pipeline executed successfully!", flush=True)


if __name__ == "__main__":
    main()
