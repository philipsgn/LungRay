"""Generate 4 publication-grade 300-DPI figures from verified LungRay `eval_results/` JSONs.

Zero hardcoded metrics: every plotted value is read directly from the audited JSON artifacts
produced by NB13, NB14, Phase A calibration, NB15, NB16, NB17, and NB18.

Usage:
    python scripts/generate_paper_figures.py
"""
from __future__ import annotations

import json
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
        "legend.fontsize": 8.2,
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
    """Cumulative training & validation trajectory across NB13 -> NB15 -> NB16 -> NB17."""
    h13 = _load_json("nb13_v3_27_12/unified_v2/convnext_v2_history.json")["history"]
    h15 = _load_json("nb15_v2_29_12/phase_a4_b1/convnext_v3_b1_history.json")["history"]
    h16_s1 = _load_json("nb16_v1_29_12/phase_b4_loc/stage1_history.json")["history"]
    h16_s2 = _load_json("nb16_v1_29_12/phase_b4_loc/stage2_history.json")["history"]
    h17_s1 = _load_json("nb17_v1_30_12/phase_b5_fpn64/stage1_history.json")["history"]
    h17_s2 = _load_json("nb17_v1_30_12/phase_b5_fpn64/stage2_history.json")["history"]

    # NB16 Stage 2 ep 2 (selected ep 14) warm-started NB17 Stage 1/2
    epochs_cls = (
        [r["epoch"] for r in h13]
        + [r["epoch"] for r in h15]
        + [12 + r["epoch"] for r in h16_s2]
        + [15 + r["epoch"] for r in h17_s2]
    )
    vin_val = (
        [r["val_core_macro_auroc"] for r in h13]
        + [r["vindr_val_union_auroc"] for r in h15]
        + [r["vin_val_auc"] for r in h16_s2]
        + [r["vin_val_auc"] for r in h17_s2]
    )
    nih_epochs = (
        [r["epoch"] for r in h15]
        + [12 + r["epoch"] for r in h16_s2]
        + [15 + r["epoch"] for r in h17_s2]
    )
    nih_val = (
        [r["nih_val_auroc"] for r in h15]
        + [r["nih_val_auc"] for r in h16_s2]
        + [r["nih_val_auc"] for r in h17_s2]
    )
    cxp_val = (
        [r["cxp_dev_auroc"] for r in h15]
        + [r["cxp_dev_auc"] for r in h16_s2]
        + [r["cxp_dev_auc"] for r in h17_s2]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: Multi-hospital validation AUROC across cumulative epochs
    ax1.plot(epochs_cls, vin_val, marker="o", linewidth=2.0, color=INK, label="VinDr-CXR val (Core-5)")
    ax1.plot(nih_epochs, cxp_val, marker="s", linewidth=1.8, color=TEAL, label="CheXpert dev (8 classes)")
    ax1.plot(nih_epochs, nih_val, marker="^", linewidth=1.8, color=AMBER, label="NIH-CXR14 val (14 classes)")
    for boundary in (6.5, 12.5, 15.5):
        ax1.axvline(boundary, color=MUTED, linestyle=":", linewidth=1.1)
    bbox_kw = {"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": MUTED, "alpha": 0.9}
    ax1.text(3.5, 0.872, "NB13\n(ep 1–6)", ha="center", va="center", fontsize=7.6, color=SLATE, bbox=bbox_kw)
    ax1.text(9.5, 0.892, "NB15\n(ep 7–12)", ha="center", va="center", fontsize=7.6, color=SLATE, bbox=bbox_kw)
    ax1.text(14.0, 0.916, "NB16 S2\n(32×32)", ha="center", va="center", fontsize=7.3, color=SLATE, bbox=bbox_kw)
    ax1.text(17.0, 0.916, "NB17 S2\n(64×64)", ha="center", va="center", fontsize=7.3, color=SLATE, bbox=bbox_kw)
    ax1.scatter([18], [h17_s2[-1]["nih_val_auc"]], s=72, zorder=5, color=CRIMSON, edgecolor="white")
    ax1.annotate(
        f"v5 FPN-64\n(NIH {h17_s2[-1]['nih_val_auc']:.3f})",
        xy=(18, h17_s2[-1]["nih_val_auc"]),
        xytext=(14.5, 0.865),
        fontsize=7.8,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.9},
        color=CRIMSON,
    )
    ax1.set_title("(a) Cross-Hospital Validation AUROC (Cumulative Phases)")
    ax1.set_xlabel("Cumulative Classification Epoch (240k Multi-Hospital Pool)")
    ax1.set_ylabel("Macro AUROC")
    ax1.set_xticks(range(1, 19))
    ax1.set_ylim(0.76, 1.00)
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: NB16 (32x32) vs NB17 (64x64 FPN) Validation Box-IoU
    n16_y = [r["val_best_iou"] for r in h16_s1] + [r["val_best_iou"] for r in h16_s2]
    n17_y = [r["val_best_iou"] for r in h17_s1] + [r["val_best_iou"] for r in h17_s2]
    n16_x = list(range(1, len(n16_y) + 1))
    n17_x = list(range(1, len(n17_y) + 1))

    ax2.plot(n16_x, n16_y, marker="o", linewidth=2.0, color=SLATE, label="NB16 Spatial Head (32×32, α=0.55)")
    ax2.plot(n17_x, n17_y, marker="s", linewidth=2.2, color=TEAL, label="NB17 Multiscale FPN (64×64, α=0.75)")
    ax2.axhline(0.35, color=CRIMSON, linestyle="--", linewidth=1.1, label="Target IoU = 0.350")
    ax2.axvline(3.5, color=MUTED, linestyle=":", linewidth=1.0)
    ax2.text(2.0, 0.258, "NB16 S1→S2\n(3+3 ep)", ha="center", va="center", fontsize=7.5, color=SLATE)
    ax2.text(5.8, 0.258, "NB17 S1→S2\n(4+3 ep)", ha="center", va="center", fontsize=7.5, color=TEAL)
    for x, y in zip(n16_x, n16_y):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.2, color=SLATE)
    for x, y in zip(n17_x, n17_y):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.3, color=TEAL, fontweight="bold")
    ax2.set_title("(b) Validation Mean Box-IoU: NB16 (32×32) vs NB17 (64×64 FPN)")
    ax2.set_xlabel("Localization Phase Epoch (Stage 1 Frozen → Stage 2 Joint)")
    ax2.set_ylabel("Validation Pair-Weighted Mean Box-IoU")
    ax2.set_xticks(range(1, 8))
    ax2.set_xticklabels([f"E{i}" for i in range(1, 8)])
    ax2.set_ylim(0.24, 0.405)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("LungRay ConvNeXt-Tiny v5 — Cumulative Training & Localization Convergence", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig1_learning_curves_18ep.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig2_per_class_auroc() -> Path:
    """All 14 NIH-test per-class AUROCs + 3-hospital cross-source heatmap from NB17/v5."""
    cc = _load_json("nb17_v1_30_12/phase_b5_fpn64/phase_b5_master_summary.json")["classification_check"]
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
    ax1.set_title("(a) Per-Class AUROC Across All 14 NIH Pathologies (v5 FPN-64)")
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: Cross-Hospital AUROC Heatmap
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
    matrix = [
        [
            nih_pc[cls]["auroc"] if cls in nih_pc else np.nan,
            cxp_pc[cls]["auroc"] if cls in cxp_pc else np.nan,
            vu_pc[cls]["auroc"] if cls in vu_pc else np.nan,
            vm_pc[cls]["auroc"] if cls in vm_pc else np.nan,
        ]
        for cls in shared
    ]
    mat_np = np.array(matrix, dtype=float)
    row_labels = [c.replace("_", " ") for c in shared]
    col_labels = ["NIH-14\n(21,884)", "CheXpert-8\n(20,000)", "VinDr Union\n(3,000)", "VinDr Majority\n(3,000)"]
    sns.heatmap(
        mat_np,
        mask=np.isnan(mat_np),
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
    ax2.set_title("(b) Cross-Hospital Generalization Matrix (v5 FPN-64)")
    ax2.tick_params(axis="x", rotation=0)

    fig.suptitle("NB17/NB18 v5 FPN-64 — Per-Class Classification AUROC Across 3 Hospitals", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig2_per_class_3hospitals_auroc.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig3_calibration_alert_burden() -> Path:
    """NB18 4-source Platt-L2 15-bin ECE reduction + Phase A false-alert burden."""
    cal_v5 = _load_json("nb18_v1_30_12/phase_b6_v5_serving/master_summary.json")["classification_calibration_summary"]
    cal_a = _load_json("phase_a_calibration/phase_a_calibration_report.json")
    raw_alert = cal_a["baseline_nb13_v3"]["majority_alert_burden"]
    platt_maj = cal_a["platt_strategies"]["platt_l2_majority_fit"]
    triage_alert = platt_maj["dual_operating_points"]["holdout_triage_burden"]
    confirm_alert = platt_maj["dual_operating_points"]["holdout_confirm_burden"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Panel A: 4-source Platt-L2 15-bin ECE reduction (NB18)
    src_keys = [
        ("vindr_holdout_majority_core5", "VinDr Maj.\n(3,000)"),
        ("vindr_holdout_union_core5", "VinDr Union\n(3,000)"),
        ("nih_test_14", "NIH-14\n(21,884)"),
        ("chexpert_eval_8", "CheXpert-8\n(20,000)"),
    ]
    labels = [lbl for _, lbl in src_keys]
    raw_ece = [cal_v5[k]["mean_ece_raw"] for k, _ in src_keys]
    cal_ece = [cal_v5[k]["mean_ece_cal"] for k, _ in src_keys]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax1.bar(x - w / 2, raw_ece, w, color=MUTED, edgecolor=INK, linewidth=0.6, label="Before Platt-L2 (Raw Logits)")
    b2 = ax1.bar(x + w / 2, cal_ece, w, color=TEAL, edgecolor=INK, linewidth=0.6, label="After Platt-L2 (λ = 0.05)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", fontsize=8, color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 0.36)
    ax1.set_ylabel("Mean 15-Bin ECE (↓ lower is better)")
    ax1.set_title("(a) NB18 Source-Specific Platt-L2 ECE Reduction (AUROC Unchanged)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Negative-image alert burden reduction (Phase A dual operating points)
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
    ax2.set_title("(b) Phase A Normal-Image Alert Burden (n = 2,281)")

    fig.suptitle("Probability Calibration (NB18 v5) & Dual Operating-Point Alert Reduction (Phase A)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig3_calibration_alert_burden.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig4_localization_iou() -> Path:
    """Localization progression (NB14 -> NB18-B) & per-class grouped comparison."""
    w14 = _load_json("nb14_v16_26_12/step1_audit/wsol_layercam_vs_fused.json")
    w15 = _load_json("nb15_v2_29_12/phase_a4_b1/phase_a4_b1_master_summary.json")["wsol_v3"]
    loc18 = _load_json("nb18_v1_30_12/phase_b6_v5_serving/localization_metrics.json")["variants"]

    v16 = loc18["nb16_global_0.55"]
    v17 = loc18["nb17_global_0.75"]
    v18a = loc18["nb18a_global_expanded"]
    v18b = loc18["nb18b_per_class_constrained"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.1, 1.05]})

    # Panel A: Full progression NB14 -> NB15 -> NB16 -> NB17 -> NB18-A -> NB18-B
    labels = [
        "NB14\nFused WSOL\n(32+16)",
        "NB15\nFused WSOL\n(ep12)",
        "NB16\n32×32\n(α=0.55)",
        "NB17\n64×64 FPN\n(α=0.75)",
        "NB18-A\n64×64 FPN\n(α=0.90)",
        "NB18-B\n64×64 FPN\n(per-cls α)",
    ]
    ious = [
        w14["fused_32_16_mean_iou"],
        w15["fused_32_16_mean_iou"],
        v16["pair_weighted_mean_iou"],
        v17["pair_weighted_mean_iou"],
        v18a["pair_weighted_mean_iou"],
        v18b["pair_weighted_mean_iou"],
    ]
    cols = [MUTED, SLATE, STEEL, AMBER, "#334155", TEAL]
    bars = ax1.bar(labels, ious, color=cols, edgecolor=INK, linewidth=0.5, width=0.64)
    ax1.axhline(0.35, color=CRIMSON, linestyle="--", linewidth=1.3, label="Target IoU = 0.350")
    for bar, v in zip(bars, ious):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.008,
            f"{v:.4f}",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=INK,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        )
    ax1.set_ylim(0, 0.46)
    ax1.set_ylabel("Pair-Weighted Mean Same-Class Box-IoU")
    ax1.set_title("(a) Localization Evolution (WSOL → Box-Guided FPN-64 + Cal.)")
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Grouped per-class Box-IoU (NB16 vs NB17 vs NB18-B, full 1,253 pairs)
    cls_order = sorted(v18b["per_class"].keys(), key=lambda k: v18b["per_class"][k]["mean_iou"])
    y = np.arange(len(cls_order))
    h = 0.26
    vals16 = [v16["per_class"][k]["mean_iou"] for k in cls_order]
    vals17 = [v17["per_class"][k]["mean_iou"] for k in cls_order]
    vals18b = [v18b["per_class"][k]["mean_iou"] for k in cls_order]
    c_labels = [
        f"{k.replace('_', ' ')} (n={v18b['per_class'][k]['pairs']}, α={v18b['per_class'][k]['alpha']:.2f}{'*' if k == 'Nodule' else ''})"
        for k in cls_order
    ]

    ax2.barh(y - h, vals16, h, color=MUTED, edgecolor="white", label=f"NB16 (32×32, macro={v16['macro_6_mean_iou']:.3f})")
    ax2.barh(y, vals17, h, color=AMBER, edgecolor="white", label=f"NB17 (α=0.75, macro={v17['macro_6_mean_iou']:.3f})")
    ax2.barh(y + h, vals18b, h, color=TEAL, edgecolor="white", label=f"NB18-B (per-cls α, macro={v18b['macro_6_mean_iou']:.3f})")
    for i, val in enumerate(vals18b):
        ax2.text(val + 0.012, y[i] + h, f"{val:.3f}", va="center", fontsize=7.6, fontweight="bold", color=TEAL)
    ax2.axvline(0.35, color=CRIMSON, linestyle="--", linewidth=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(c_labels, fontsize=8.4)
    ax2.set_xlim(0, 0.84)
    ax2.set_xlabel("Mean Box-IoU on Full VinDr Holdout (759 imgs, 1,253 pairs)")
    ax2.set_title("(b) Per-Class Box-IoU: NB16 vs NB17 vs NB18-B (*fallback α=0.90)")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.6)

    fig.suptitle("Semi-Supervised Box-Guided FPN-64 & Validation-Only α Calibration (VinDr-CXR)", fontsize=12.5, fontweight="bold", y=1.02)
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
