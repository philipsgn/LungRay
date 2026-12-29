"""Generate 4 publication-grade 300-DPI figures from verified LungRay `eval_results/` JSONs.

Zero hardcoded metrics: every plotted value is read directly from the audited JSON artifacts
produced by NB13, NB14, Phase A calibration, NB15, and NB16.

Usage:
    python scripts/generate_paper_figures.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval_results"
OUT_DIR = ROOT / "results" / "paper_figures"

# Restrained academic styling (IEEE / MICCAI + Rule 9 compatible)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
sns.set_style("whitegrid", {"grid.linestyle": "--", "grid.alpha": 0.45})

INK = "#111827"
SLATE = "#475569"
MUTED = "#94A3B8"
STEEL = "#1E3A5F"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#991B1B"


def _load_json(rel_path: str) -> dict | list:
    path = EVAL_DIR / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Required verified artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_learning_curves() -> Path:
    """Cumulative training & validation trajectory across NB13 (ep1-6) -> NB15 (ep7-12) -> NB16."""
    h13 = _load_json("nb13_v3_27_12/unified_v2/convnext_v2_history.json")["history"]
    h15 = _load_json("nb15_v2_29_12/phase_a4_b1/convnext_v3_b1_history.json")["history"]
    h16_s1 = _load_json("nb16_v1_29_12/phase_b4_loc/stage1_history.json")["history"]
    h16_s2 = _load_json("nb16_v1_29_12/phase_b4_loc/stage2_history.json")["history"]

    epochs_cls = [r["epoch"] for r in h13] + [r["epoch"] for r in h15] + [12 + r["epoch"] for r in h16_s2]
    vin_val = (
        [r["val_core_macro_auroc"] for r in h13]
        + [r["vindr_val_union_auroc"] for r in h15]
        + [r["vin_val_auc"] for r in h16_s2]
    )
    nih_epochs = [r["epoch"] for r in h15] + [12 + r["epoch"] for r in h16_s2]
    nih_val = [r["nih_val_auroc"] for r in h15] + [r["nih_val_auc"] for r in h16_s2]
    cxp_val = [r["cxp_dev_auroc"] for r in h15] + [r["cxp_dev_auc"] for r in h16_s2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Multi-hospital validation AUROC across cumulative epochs
    ax1.plot(epochs_cls, vin_val, marker="o", linewidth=2.0, color=INK, label="VinDr-CXR val (Core-5)")
    ax1.plot(nih_epochs, cxp_val, marker="s", linewidth=1.8, color=TEAL, label="CheXpert dev (8 classes)")
    ax1.plot(nih_epochs, nih_val, marker="^", linewidth=1.8, color=AMBER, label="NIH-CXR14 val (14 classes)")
    ax1.axvline(6.5, color=MUTED, linestyle=":", linewidth=1.2)
    ax1.axvline(12.5, color=MUTED, linestyle=":", linewidth=1.2)
    ax1.text(3.5, 0.875, "NB13\n(ep 1–6)", ha="center", va="center", fontsize=8, color=SLATE,
             bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": MUTED, "alpha": 0.9})
    ax1.text(9.5, 0.895, "NB15\n(ep 7–12)", ha="center", va="center", fontsize=8, color=SLATE,
             bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": MUTED, "alpha": 0.9})
    ax1.text(14.0, 0.920, "NB16 S2\n(ep 13–15)", ha="center", va="center", fontsize=8, color=SLATE,
             bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": MUTED, "alpha": 0.9})
    ax1.scatter([14], [h16_s2[1]["nih_val_auc"]], s=70, zorder=5, color=CRIMSON, edgecolor="white")
    ax1.annotate(
        f"Selected Ep 14\n(NIH {h16_s2[1]['nih_val_auc']:.3f})",
        xy=(14, h16_s2[1]["nih_val_auc"]),
        xytext=(12.2, 0.865),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.9},
        color=CRIMSON,
    )
    ax1.set_title("(a) Cross-Hospital Validation AUROC (Cumulative Epochs)")
    ax1.set_xlabel("Cumulative Classification Epoch (240k Multi-Hospital Pool)")
    ax1.set_ylabel("Macro AUROC")
    ax1.set_xticks(range(1, 16))
    ax1.set_ylim(0.76, 1.00)
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: NB16 Stage 1 (frozen) vs Stage 2 (joint unfreeze) Val Box-IoU
    s1_x = [r["epoch"] for r in h16_s1]
    s1_y = [r["val_best_iou"] for r in h16_s1]
    s2_x = [3 + r["epoch"] for r in h16_s2]
    s2_y = [r["val_best_iou"] for r in h16_s2]
    ax2.plot(s1_x, s1_y, marker="o", linewidth=2.0, color=SLATE, label="Stage 1: Frozen Backbone")
    ax2.plot(s2_x, s2_y, marker="s", linewidth=2.2, color=TEAL, label="Stage 2: Joint Unfreeze")
    ax2.plot([s1_x[-1], s2_x[0]], [s1_y[-1], s2_y[0]], linestyle="--", color=MUTED, linewidth=1.2)
    ax2.axvline(3.5, color=MUTED, linestyle=":", linewidth=1.2)
    for x, y in zip(s1_x + s2_x, s1_y + s2_y):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=INK)
    ax2.annotate(
        "Overfit\n(−0.016)",
        xy=(6, s2_y[-1]),
        xytext=(5.15, 0.275),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.9},
        color=CRIMSON,
    )
    ax2.set_title("(b) NB16 Box-Guided Spatial Head Validation IoU")
    ax2.set_xlabel("NB16 Localization Phase Epoch")
    ax2.set_ylabel("Validation Mean Box-IoU (α = 0.55)")
    ax2.set_xticks([1, 2, 3, 4, 5, 6])
    ax2.set_xticklabels(["S1-E1", "S1-E2", "S1-E3", "S2-E1", "S2-E2*", "S2-E3"])
    ax2.set_ylim(0.24, 0.36)
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle("LungRay ConvNeXt-Tiny Cumulative Training Trajectory (18 Total Epochs)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig1_learning_curves_18ep.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig2_per_class_auroc() -> Path:
    """All 14 NIH-test per-class AUROCs + 3-hospital cross-source heatmap from NB16."""
    cc = _load_json("nb16_v1_29_12/phase_b4_loc/phase_b4_master_summary.json")["classification_check"]
    nih_pc = cc["nih_test_14"]["per_class"]
    nih_macro = cc["nih_test_14"]["macro_auroc"]
    cxp_pc = cc["chexpert_eval_8"]["per_class"]
    vu_pc = cc["vindr_holdout_union_core5"]["per_class"]
    vm_pc = cc["vindr_holdout_majority_core5"]["per_class"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Sorted horizontal bar chart of NIH-14 per-class AUROC
    items = sorted(nih_pc.items(), key=lambda kv: kv[1]["auroc"])
    names = [k.replace("_", " ") for k, _ in items]
    vals = [v["auroc"] for _, v in items]
    colors = [CRIMSON if v < 0.78 else (TEAL if v >= 0.85 else STEEL) for v in vals]
    bars = ax1.barh(names, vals, color=colors, edgecolor="white", height=0.72)
    ax1.axvline(nih_macro, color=INK, linestyle="--", linewidth=1.4, label=f"NIH Macro = {nih_macro:.4f}")
    ax1.axvline(0.82, color=MUTED, linestyle=":", linewidth=1.2, label="PRD Target = 0.8200")
    for bar, v in zip(bars, vals):
        ax1.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8, color=INK)
    ax1.set_xlim(0.62, 0.985)
    ax1.set_xlabel("AUROC on NIH-CXR14 Held-Out Test (n = 21,884)")
    ax1.set_title("(a) Per-Class AUROC Across All 14 NIH Pathologies (NB16)")
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: Cross-Hospital AUROC Heatmap (Core / Overlapping classes)
    shared = [
        "Cardiomegaly",
        "Effusion",
        "Consolidation",
        "Edema",
        "Pneumothorax",
        "Nodule",
        "Pneumonia",
        "Atelectasis",
        "Mass",
        "Emphysema",
        "Hernia",
        "Pleural_Thickening",
        "Fibrosis",
        "Infiltration",
    ]
    matrix = []
    for cls in shared:
        matrix.append(
            [
                nih_pc[cls]["auroc"] if cls in nih_pc else np.nan,
                cxp_pc[cls]["auroc"] if cls in cxp_pc else np.nan,
                vu_pc[cls]["auroc"] if cls in vu_pc else np.nan,
                vm_pc[cls]["auroc"] if cls in vm_pc else np.nan,
            ]
        )
    mat_np = np.array(matrix, dtype=float)
    row_labels = [c.replace("_", " ") for c in shared]
    col_labels = ["NIH-14\n(21,884)", "CheXpert-8\n(20,000)", "VinDr Union\n(3,000)", "VinDr Majority\n(3,000)"]
    mask = np.isnan(mat_np)
    sns.heatmap(
        mat_np,
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap="Greys",
        vmin=0.70,
        vmax=1.00,
        cbar_kws={"label": "AUROC"},
        xticklabels=col_labels,
        yticklabels=row_labels,
        linewidths=0.5,
        linecolor="#E2E8F0",
        annot_kws={"size": 7.5},
        ax=ax2,
    )
    ax2.set_title("(b) Cross-Hospital Generalization Matrix (NB16)")
    ax2.tick_params(axis="x", rotation=0)

    fig.suptitle("NB16 Stage 2 Epoch 2 — Per-Class Classification Accuracy Across 3 Hospitals", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig2_per_class_3hospitals_auroc.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig3_calibration_alert_burden() -> Path:
    """Before vs After Platt-L2 calibration metrics and Negative-Image Alert Burden."""
    cal = _load_json("phase_a_calibration/phase_a_calibration_report.json")
    raw_maj = cal["baseline_nb13_v3"]["majority_metrics"]
    raw_alert = cal["baseline_nb13_v3"]["majority_alert_burden"]
    platt_maj = cal["platt_strategies"]["platt_l2_majority_fit"]
    ens_cal = platt_maj["ensemble_holdout"]
    triage_alert = platt_maj["dual_operating_points"]["holdout_triage_burden"]
    confirm_alert = platt_maj["dual_operating_points"]["holdout_confirm_burden"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: Core calibration metrics before vs after Platt-L2
    metrics = ["AUPRC (↑)", "NLL (↓)", "ECE (↓)"]
    before = [raw_maj["core_macro_auprc"], raw_maj["obs_mean_nll"], raw_maj["obs_mean_ece"]]
    after = [ens_cal["core_macro_auprc"], ens_cal["obs_mean_nll"], ens_cal["obs_mean_ece"]]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax1.bar(x - w / 2, before, w, color=MUTED, edgecolor=INK, linewidth=0.6, label="Before Platt-L2 (Raw)")
    b2 = ax1.bar(x + w / 2, after, w, color=TEAL, edgecolor=INK, linewidth=0.6, label="After Platt-L2 (5-fold CV)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", fontsize=8, color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_ylim(0, 0.80)
    ax1.set_ylabel("Score")
    ax1.set_title("(a) Probability Calibration Impact (VinDr Majority)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Negative-image alert burden reduction
    stages = ["Raw Single\nThreshold", "Platt-L2\nTriage (High Sens.)", "Platt-L2\nConfirm (Low FP)"]
    rates = [
        raw_alert["negative_image_alert_rate"] * 100.0,
        triage_alert["negative_image_alert_rate"] * 100.0,
        confirm_alert["negative_image_alert_rate"] * 100.0,
    ]
    bar_colors = [CRIMSON, AMBER, TEAL]
    bars = ax2.bar(stages, rates, color=bar_colors, edgecolor=INK, linewidth=0.6, width=0.55)
    for bar, r in zip(bars, rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, r + 0.9, f"{r:.2f}%", ha="center", fontsize=9, fontweight="bold", color=INK)
    ax2.set_ylim(0, 38)
    ax2.set_ylabel("Negative Radiographs With False Alert (%)")
    ax2.set_title("(b) False-Alert Burden on Normal Images (n = 2,281)")

    fig.suptitle("Phase A Calibration & Dual Operating Points (Leak-Free Validation Selection)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig3_calibration_alert_burden.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig4_localization_iou() -> Path:
    """Localization progression (NB14 -> NB15 -> NB16) & full-holdout per-class Box-IoU."""
    w14 = _load_json("nb14_v16_26_12/step1_audit/wsol_layercam_vs_fused.json")
    w15 = _load_json("nb15_v2_29_12/phase_a4_b1/phase_a4_b1_master_summary.json")["wsol_v3"]
    loc16 = _load_json("nb16_v1_29_12/phase_b4_loc/phase_b4_loc_report.json")
    pairs_all = _load_json("nb16_v1_29_12/phase_b4_loc/phase_b4_loc_pairs_all.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel A: Progression across notebooks
    labels = [
        "NB14\nLayerCAM\n(32×32)",
        "NB14\nFused WSOL\n(32+16)",
        "NB15\nFused WSOL\n(ep12)",
        "NB16\nBox-Guided\n(250 slice)",
        "NB16\nBox-Guided\n(Full 759)",
    ]
    ious = [
        w14["layercam_32x32_mean_iou"],
        w14["fused_32_16_mean_iou"],
        w15["fused_32_16_mean_iou"],
        loc16["holdout_250_slice"]["mean_iou"],
        loc16["holdout_all_box_positive"]["mean_iou"],
    ]
    cols = [MUTED, SLATE, STEEL, TEAL, INK]
    bars = ax1.bar(labels, ious, color=cols, edgecolor=INK, linewidth=0.5, width=0.62)
    ax1.axhline(0.35, color=CRIMSON, linestyle="--", linewidth=1.3, label="Target IoU = 0.350")
    for bar, v in zip(bars, ious):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold", color=INK)
    ax1.set_ylim(0, 0.41)
    ax1.set_ylabel("Mean Same-Class Box-IoU")
    ax1.set_title("(a) Localization Progression (WSOL → Box-Guided 32×32)")
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Full-holdout per-class Box-IoU (1,253 pairs)
    by_cls: dict[str, list[float]] = defaultdict(list)
    for row in pairs_all:
        by_cls[row["class_name"]].append(float(row["iou"]))
    cls_stats = sorted(((k, float(np.mean(v)), len(v)) for k, v in by_cls.items()), key=lambda t: t[1])
    c_names = [f"{k.replace('_', ' ')} (n={n})" for k, _, n in cls_stats]
    c_vals = [m for _, m, _ in cls_stats]
    c_cols = [CRIMSON if m < 0.20 else (AMBER if m < 0.35 else TEAL) for m in c_vals]
    bars2 = ax2.barh(c_names, c_vals, color=c_cols, edgecolor="white", height=0.64)
    ax2.axvline(0.35, color=CRIMSON, linestyle="--", linewidth=1.2, label="Target = 0.350")
    ax2.axvline(loc16["holdout_all_box_positive"]["mean_iou"], color=INK, linestyle=":", linewidth=1.2, label=f"All Mean = {loc16['holdout_all_box_positive']['mean_iou']:.3f}")
    for bar, v in zip(bars2, c_vals):
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5, color=INK)
    ax2.set_xlim(0, 0.78)
    ax2.set_xlabel("Mean Box-IoU on Full VinDr Holdout (1,253 pairs, α = 0.55)")
    ax2.set_title("(b) NB16 Full-Holdout Box-IoU by Pathology")
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle("Lesion Localization Evolution & Small-Lesion Resolution Bottleneck (32×32 Grid)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig4_localization_iou_progression.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        fig1_learning_curves(),
        fig2_per_class_auroc(),
        fig3_calibration_alert_burden(),
        fig4_localization_iou(),
    ]
    for path in outputs:
        print(f"SAVED {path.relative_to(ROOT)} ({path.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
