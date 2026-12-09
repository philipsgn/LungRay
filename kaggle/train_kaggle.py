"""
LungRay Multi-Task Baseline Training Script for Kaggle Cloud (kaggle/train_kaggle.py)
====================================================================================
Designed for Kaggle GPU environments (NVIDIA P100 / 2x T4).

- Resolves the concrete Kaggle dataset mounts (``lungray-nih-512``,
  ``lungray-covidx-512``, TB database) including nested
  ``/kaggle/input/datasets/<user>/<slug>`` layouts.
- Loads COVIDx CXR-4 from its official ``train.txt`` / ``test.txt`` manifests and
  creates a patient-stratified 10% validation split.
- Trains the DenseNet-121 3-Head network with the fixed 60:25:15 sampler and
  masked multi-task loss under PyTorch mixed precision.
"""
import argparse
import os
import sys
from typing import Dict

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.dataset import ChestXrayDataset
from src.data.ingestion import (
    audit_split_coverage,
    build_recursive_file_map,
    load_covid_dataframe,
    resolve_dataset_paths,
)
from src.data.sampler import WeightedMultiTaskBatchSampler
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.losses import MaskedMultiTaskLoss
from src.models.multi_task_net import MultiTaskChestXrayNet
from src.models.trainer import MultiTaskTrainer, multitask_collate_fn


def _select_column(df: pd.DataFrame, candidates: list) -> str:
    """Returns the first existing column from ``candidates``."""
    for column in candidates:
        if column in df.columns:
            return column
    raise KeyError(f"None of the candidate columns {candidates} exist in {list(df.columns)}")


def plot_and_save_curves(history_df: pd.DataFrame, output_path: str) -> None:
    """Renders publication-ready training loss and validation AUC curves."""
    if history_df.empty:
        print("[Plotting] Empty history; skipping curve export.", flush=True)
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        history_df["epoch"], history_df["train_loss"], label="Train Loss (Total)", color="#000000", lw=2
    )
    if "train_loss_a" in history_df:
        axes[0].plot(
            history_df["epoch"], history_df["train_loss_a"],
            label="Loss Head A (NIH)", ls="--", color="#333333",
        )
    if "train_loss_b" in history_df:
        axes[0].plot(
            history_df["epoch"], history_df["train_loss_b"],
            label="Loss Head B (TB)", ls="--", color="#666666",
        )
    if "train_loss_c" in history_df:
        axes[0].plot(
            history_df["epoch"], history_df["train_loss_c"],
            label="Loss Head C (COVIDx)", ls="--", color="#999999",
        )
    axes[0].set_title("Training Loss across Heads", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        history_df["epoch"], history_df["val_combined_score"],
        label="Combined S_val", color="#000000", lw=2.5,
    )
    if "val_auc_a" in history_df:
        axes[1].plot(
            history_df["epoch"], history_df["val_auc_a"],
            label="Macro AUC Head A", ls=":", color="#333333",
        )
    if "val_auc_b" in history_df:
        axes[1].plot(
            history_df["epoch"], history_df["val_auc_b"],
            label="AUC Head B (TB)", ls=":", color="#666666",
        )
    if "val_auc_c" in history_df:
        axes[1].plot(
            history_df["epoch"], history_df["val_auc_c"],
            label="AUC Head C (COVIDx)", ls=":", color="#999999",
        )
    axes[1].set_title("Multi-Task Validation AUC Performance", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Plotting] Training curves exported to {output_path}", flush=True)



def validate_training_splits(df, dataset, patient_columns):
    """Reject missing identifiers and patient leakage before reading image data."""
    patient_column = _select_column(df, patient_columns)
    required = [patient_column, "split"] + (["data_source"] if dataset == "COVIDx" else [])
    for column in required:
        if column not in df or df[column].isna().any() or df[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{dataset}: empty {column} metadata")
    if set(df["split"].unique()) != {"train", "val", "test"}:
        raise ValueError(f"{dataset}: explicit train/val/test partitions required")
    patients = df[patient_column].astype(str).str.strip()
    if df.assign(_patient=patients).groupby("_patient")["split"].nunique().gt(1).any():
        raise ValueError(f"{dataset}: patient leakage across partitions")
    if dataset == "NIH":
        counts = df.assign(_patient=patients).groupby("split")["_patient"].nunique()
        fractions = counts / counts.sum()
        tolerance = max(0.03, 2 / counts.sum())
        if any(abs(fractions[split] - target) > tolerance
               for split, target in (("train", 0.7), ("val", 0.1), ("test", 0.2))):
            raise ValueError(f"NIH: expected patient allocation near 70/10/20, got {fractions.to_dict()}")
    if dataset == "COVIDx":
        if "patient_id_provenance" in df and df["patient_id_provenance"].ne("manifest").any():
            raise ValueError("COVIDx: patient IDs inferred from filenames cannot verify patient leakage")
        if "data_source" not in df:
            raise ValueError("COVIDx: verified data_source metadata required")
        if df["data_source"].astype(str).str.strip().str.lower().isin({"unknown", "unspecified", "covidx_cxr4"}).any():
            raise ValueError("COVIDx: acquisition source metadata required; generic dataset-name source is insufficient")
        for split, frame in df.groupby("split"):
            if set(frame["label"].unique()) != {0, 1}:
                raise ValueError(f"COVIDx {split}: both binary labels required")
        print("[Split audit] COVIDx source/label distribution:", flush=True)
        print(df.groupby(["split", "data_source", "label"]).size().to_string(), flush=True)
    file_col = next((c for c in ("filename", "Image Index", "image_id") if c in df), None)
    if file_col and df.groupby(file_col)["split"].nunique().gt(1).any():
        raise ValueError(f"{dataset}: image leakage across partitions")
    print(f"[Split audit] {dataset}: disjoint patient partitions verified", flush=True)

def _dataloader_worker_init(worker_id: int) -> None:
    """Top-level callable is picklable under Linux/Windows spawn workers."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def build_dataloaders(
    paths: Dict[str, object], batch_size: int, allow_missing: bool,
    train_transform=None, val_transform=None,
) -> Dict[str, DataLoader]:
    """Builds the unified train loader and one validation loader per head."""
    required_splits = [paths["nih_split_csv"], paths["tb_split_csv"]]
    for split_path in required_splits:
        if not split_path or not os.path.exists(str(split_path)):
            raise FileNotFoundError(f"[ERROR] Required split CSV not found: {split_path}")

    df_nih = pd.read_csv(str(paths["nih_split_csv"]))
    df_tb = pd.read_csv(str(paths["tb_split_csv"]))
    df_covid = load_covid_dataframe(
        str(paths["covid_dir"]),
        split_dirs=[str(paths["split_dir"]), os.path.join(project_root, "dataset", "splits")],
    )

    validate_training_splits(df_nih, "NIH", ["Patient ID", "Patient_ID", "patient_id"])
    validate_training_splits(df_covid, "COVIDx", ["patient_id", "Patient_ID"])

    nih_col = _select_column(df_nih, ["Image Index", "filename", "image_id"])
    tb_col = _select_column(df_tb, ["filename", "Image Index", "image_id"])
    covid_col = _select_column(df_covid, ["filename", "Image Index", "image_id"])
    nih_label_col = _select_column(df_nih, ["Finding Labels", "label"])
    tb_label_col = _select_column(df_tb, ["label", "Finding Labels"])
    covid_label_col = _select_column(df_covid, ["label", "Finding Labels"])

    file_maps = {
        "NIH": build_recursive_file_map(str(paths["nih_dir"])),
        "COVIDx": build_recursive_file_map(str(paths["covid_dir"])),
        "TB": build_recursive_file_map(str(paths["tb_dir"])),
    }
    for name, df in (("NIH", df_nih), ("COVIDx", df_covid), ("TB", df_tb)):
        _, total, pct = audit_split_coverage(df, file_maps[name], name)
        if not allow_missing and total > 0 and pct < 100.0:
            raise AssertionError(f"[CRITICAL] {name} split coverage is {pct:.2f}% (< 100.00%).")

    train_nih = df_nih[df_nih["split"] == "train"].reset_index(drop=True)
    val_nih = df_nih[df_nih["split"] == "val"].sample(frac=1, random_state=42).reset_index(drop=True)
    train_covid = df_covid[df_covid["split"] == "train"].reset_index(drop=True)
    val_covid = df_covid[df_covid["split"] == "val"].sample(frac=1, random_state=44).reset_index(drop=True)
    train_tb = df_tb[df_tb["split"] == "train"].reset_index(drop=True)
    val_tb = df_tb[df_tb["split"] == "val"].sample(frac=1, random_state=43).reset_index(drop=True)

    train_transforms = train_transform if train_transform is not None else get_train_transforms(image_size=512)
    val_transforms = val_transform if val_transform is not None else get_val_transforms(image_size=512)
    ignore_missing = bool(allow_missing)

    ds_train_nih = ChestXrayDataset(
        df=train_nih,
        image_dir=str(paths["nih_dir"]),
        image_col=nih_col,
        label_col=nih_label_col,
        task_id=0,
        num_classes=14,
        transforms=train_transforms,
        pre_resized=bool(paths["nih_pre_resized"]),
        ignore_missing=ignore_missing,
        file_map=file_maps["NIH"],
    )
    ds_train_covid = ChestXrayDataset(
        df=train_covid,
        image_dir=str(paths["covid_dir"]),
        image_col=covid_col,
        label_col=covid_label_col,
        task_id=2,
        num_classes=1,
        transforms=train_transforms,
        pre_resized=bool(paths["covid_pre_resized"]),
        ignore_missing=ignore_missing,
        file_map=file_maps["COVIDx"],
    )
    ds_train_tb = ChestXrayDataset(
        df=train_tb,
        image_dir=str(paths["tb_dir"]),
        image_col=tb_col,
        label_col=tb_label_col,
        task_id=1,
        num_classes=1,
        transforms=train_transforms,
        pre_resized=bool(paths["tb_pre_resized"]),
        ignore_missing=ignore_missing,
        file_map=file_maps["TB"],
    )

    concat_train = ConcatDataset([ds_train_nih, ds_train_covid, ds_train_tb])
    offset_covid = len(ds_train_nih)
    offset_tb = offset_covid + len(ds_train_covid)
    nih_indices = list(range(0, offset_covid))
    covid_indices = list(range(offset_covid, offset_tb))
    tb_indices = list(range(offset_tb, len(concat_train)))

    batch_sampler = WeightedMultiTaskBatchSampler(
        nih_indices=nih_indices,
        covid_indices=covid_indices,
        tb_indices=tb_indices,
        batch_size=batch_size,
        ratios=(0.60, 0.25, 0.15),
        shuffle=True,
    )

    num_workers = int(os.environ.get("LUNGRAY_NUM_WORKERS", str(min(2, os.cpu_count() or 1)) if os.name != "nt" else "0"))
    if num_workers < 0:
        raise ValueError("LUNGRAY_NUM_WORKERS must be nonnegative")
    cv2.setNumThreads(0)
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
        "prefetch_factor": 2 if num_workers > 0 else None,
        "worker_init_fn": _dataloader_worker_init if num_workers > 0 else None,
    }
    train_loader = DataLoader(
        concat_train,
        batch_sampler=batch_sampler,
        collate_fn=multitask_collate_fn,
        **loader_kwargs,
    )

    ds_val_nih = ChestXrayDataset(
        df=val_nih,
        image_dir=str(paths["nih_dir"]),
        image_col=nih_col,
        label_col=nih_label_col,
        task_id=0,
        num_classes=14,
        transforms=val_transforms,
        pre_resized=bool(paths["nih_pre_resized"]),
        ignore_missing=ignore_missing,
        file_map=file_maps["NIH"],
    )
    ds_val_covid = ChestXrayDataset(
        df=val_covid,
        image_dir=str(paths["covid_dir"]),
        image_col=covid_col,
        label_col=covid_label_col,
        task_id=2,
        num_classes=1,
        transforms=val_transforms,
        pre_resized=bool(paths["covid_pre_resized"]),
        ignore_missing=ignore_missing,
        file_map=file_maps["COVIDx"],
    )
    ds_val_tb = ChestXrayDataset(
        df=val_tb,
        image_dir=str(paths["tb_dir"]),
        image_col=tb_col,
        label_col=tb_label_col,
        task_id=1,
        num_classes=1,
        transforms=val_transforms,
        pre_resized=bool(paths["tb_pre_resized"]),
        ignore_missing=ignore_missing,
        file_map=file_maps["TB"],
    )

    val_loader_a = DataLoader(
        ds_val_nih, batch_size=batch_size, shuffle=False,
        generator=torch.Generator().manual_seed(42),
        collate_fn=multitask_collate_fn, **loader_kwargs,
    )
    val_loader_b = DataLoader(
        ds_val_tb, batch_size=batch_size, shuffle=False,
        generator=torch.Generator().manual_seed(43),
        collate_fn=multitask_collate_fn, **loader_kwargs,
    )
    val_loader_c = DataLoader(
        ds_val_covid, batch_size=batch_size, shuffle=False,
        generator=torch.Generator().manual_seed(44),
        collate_fn=multitask_collate_fn, **loader_kwargs,
    )

    if not allow_missing:
        for loader_name, loader in (
            ("val_loader_a", val_loader_a),
            ("val_loader_b", val_loader_b),
            ("val_loader_c", val_loader_c),
        ):
            if len(loader) == 0:
                raise AssertionError(f"[CRITICAL] {loader_name} has zero batches.")

    print(
        f"[DataLoaders] Train={len(train_loader)} batches | "
        f"Val NIH={len(val_loader_a)}, TB={len(val_loader_b)}, COVIDx={len(val_loader_c)} batches"
    )
    return {
        "train_loader": train_loader,
        "val_loader_a": val_loader_a,
        "val_loader_b": val_loader_b,
        "val_loader_c": val_loader_c,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LungRay Multi-Task Baseline Training on Kaggle GPU")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per step (16 for 512x512)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate for AdamW")
    parser.add_argument("--backbone", type=str, default="densenet121", help="Encoder backbone architecture")
    parser.add_argument(
        "--max-batches", type=int, default=600,
        help="Cap training batches per epoch for Kaggle limits (0 = full epoch)",
    )
    parser.add_argument(
        "--max-val-batches", type=int, default=120,
        help="Cap validation batches per head for monitoring (0 = full)",
    )
    parser.add_argument(
        "--allow-missing", action="store_true", help="Local dry-run: silently skip missing images"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume from checkpoints/last_model.pth"
    )
    args = parser.parse_args()

    paths = resolve_dataset_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Device] Using compute hardware: {device} ({gpu_name})")

    loaders = build_dataloaders(paths, batch_size=args.batch_size, allow_missing=args.allow_missing)

    model = MultiTaskChestXrayNet(backbone_name=args.backbone, pretrained=True, img_size=512, num_classes_c=1)

    pos_counts = [11559, 2776, 13317, 19894, 5782, 6331, 1431, 5302, 4667, 2303, 2516, 1686, 3385, 227]
    total_nih = 112120
    pos_weights = torch.tensor(
        [min(50.0, (total_nih - count) / max(1, count)) for count in pos_counts],
        dtype=torch.float32,
    )
    criterion = MaskedMultiTaskLoss(
        weights={"head_a": 1.0, "head_b": 0.8, "head_c": 0.8},
        head_a_criterion="bce",
        head_c_criterion="bce",
        pos_weight_a=pos_weights,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)

    trainer = MultiTaskTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        device=device,
        mixed_precision=True,
        early_stopping_patience=5,
        checkpoint_dir=str(paths["output_dir"]),
        results_dir=str(paths["results_dir"]),
        max_batches_per_epoch=args.max_batches if args.max_batches > 0 else None,
        max_val_batches_per_head=(
            args.max_val_batches if args.max_val_batches > 0 else None
        ),
        log_interval=50,
    )

    print(f"\n[MultiTaskTrainer] Launching {args.epochs} Epochs on {device}...")
    print(
        f"[MultiTaskTrainer] Batches/epoch: "
        f"{args.max_batches if args.max_batches > 0 else len(loaders['train_loader']):,d} "
        f"of {len(loaders['train_loader']):,d} available."
    )
    history_df = trainer.fit(
        train_loader=loaders["train_loader"],
        val_loader_a=loaders["val_loader_a"],
        val_loader_b=loaders["val_loader_b"],
        val_loader_c=loaders["val_loader_c"],
        epochs=args.epochs,
        save_name="checkpoint_baseline_multitask.pth",
        resume_from=(
            os.path.join(str(paths["output_dir"]), "last_model.pth")
            if args.resume
            else None
        ),
    )

    curve_path = os.path.join(str(paths["results_dir"]), "baseline_training_curves.png")
    plot_and_save_curves(history_df, curve_path)
    print("[Done] Multi-Task Baseline Training pipeline executed successfully!")


if __name__ == "__main__":
    main()
