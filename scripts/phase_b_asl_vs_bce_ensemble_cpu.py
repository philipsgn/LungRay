"""CPU comparison (0 GPU hours): Platt-L2 Ensemble v3 using RAD-DINO BCE vs ASL.

Loads eval_results/nb15_v2_29_12/phase_a4_b1/phase_b_raw_predictions.npz and fits
ALL calibration parameters, ensemble weights, and dual operating points strictly
on vindr_val (1,500 images), evaluating on vindr_holdout (3,000 images).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.unified_multidataset import (  # noqa: E402
    CLINICAL_TIERS,
    UNIFIED_15_CLASSES,
    _binary_nll,
    apply_per_class_platt,
    compute_alert_burden,
    compute_calibration_and_pr_metrics,
    fit_dual_operating_points,
    fit_per_class_platt_calibration,
    fit_validation_ensemble_weights,
)

NPZ_PATH = REPO_ROOT / "eval_results" / "nb15_v2_29_12" / "phase_a4_b1" / "phase_b_raw_predictions.npz"
OUT_PATH = REPO_ROOT / "eval_results" / "nb15_v2_29_12" / "phase_a4_b1" / "phase_b_asl_vs_bce_platt_comparison.json"


def _round_or_none(v: float | None, digits: int = 6) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), digits)


def _summarize_core5(y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    aucs, auprcs, nlls, briers, eces = [], [], [], [], []
    per_class: dict[str, dict[str, Any]] = {}
    for c, name in enumerate(UNIFIED_15_CLASSES):
        if CLINICAL_TIERS[name] != "core":
            continue
        valid = (mask[:, c] > 0) & np.isfinite(y_true[:, c])
        if int(np.sum(valid)) == 0:
            continue
        yt, yp = y_true[valid, c], np.clip(y_prob[valid, c], 1e-7, 1.0 - 1e-7)
        if len(np.unique(yt)) < 2:
            continue
        cal = compute_calibration_and_pr_metrics(yt, yp, n_bins=10)
        nll = _binary_nll(yt, yp)
        per_class[name] = {
            "positives": int(np.sum(yt >= 0.5)),
            "nll": _round_or_none(nll),
            **{k: _round_or_none(v) for k, v in cal.items()},
        }
        aucs.append(cal["auroc"])
        auprcs.append(cal["auprc"])
        nlls.append(nll)
        briers.append(cal["brier"])
        eces.append(cal["ece"])
    return {
        "core_macro_auroc": _round_or_none(float(np.mean(aucs)) if aucs else None),
        "core_macro_auprc": _round_or_none(float(np.mean(auprcs)) if auprcs else None),
        "mean_nll": _round_or_none(float(np.mean(nlls)) if nlls else None),
        "mean_brier": _round_or_none(float(np.mean(briers)) if briers else None),
        "mean_ece": _round_or_none(float(np.mean(eces)) if eces else None),
        "per_class": per_class,
    }


def _evaluate_pair(
    z_val_cx: np.ndarray,
    z_ho_cx: np.ndarray,
    z_val_rd: np.ndarray,
    z_ho_rd: np.ndarray,
    y_val: np.ndarray,
    y_ho: np.ndarray,
    m_val: np.ndarray,
    m_ho: np.ndarray,
    l2_reg: float = 0.0001,
) -> dict[str, Any]:
    obs_core = [c for c, n in enumerate(UNIFIED_15_CLASSES) if CLINICAL_TIERS[n] == "core" and bool(np.all(m_val[:, c] > 0))]
    p_cx = fit_per_class_platt_calibration(z_val_cx, y_val, m_val, l2_reg=l2_reg)
    p_rd = fit_per_class_platt_calibration(z_val_rd, y_val, m_val, l2_reg=l2_reg)
    pv_cx, ph_cx = apply_per_class_platt(z_val_cx, p_cx), apply_per_class_platt(z_ho_cx, p_cx)
    pv_rd, ph_rd = apply_per_class_platt(z_val_rd, p_rd), apply_per_class_platt(z_ho_rd, p_rd)
    ens = fit_validation_ensemble_weights([pv_cx[:, obs_core], pv_rd[:, obs_core]], y_val[:, obs_core], steps=40)
    w_cx, w_rd = ens["weights"]
    pv_ens = w_cx * pv_cx + w_rd * pv_rd
    ph_ens = w_cx * ph_cx + w_rd * ph_rd

    triage_thrs: dict[str, float | None] = {}
    confirm_thrs: dict[str, float | None] = {}
    for c, name in enumerate(UNIFIED_15_CLASSES):
        if not bool(np.all(m_val[:, c] > 0)):
            triage_thrs[name] = None
            confirm_thrs[name] = None
            continue
        dual = fit_dual_operating_points(y_val[:, c], pv_ens[:, c])
        triage_thrs[name] = dual["triage"]["threshold"] if dual["triage"]["eligible"] else None
        confirm_thrs[name] = dual["confirm"]["threshold"] if dual["confirm"]["eligible"] else None

    ab_confirm = compute_alert_burden(y_ho, ph_ens, confirm_thrs, m_ho)
    ab_triage = compute_alert_burden(y_ho, ph_ens, triage_thrs, m_ho)

    confirm_active = [v for v in ab_confirm["per_class"].values() if v.get("active")]
    triage_active = [v for v in ab_triage["per_class"].values() if v.get("active")]
    return {
        "weights": {"convnext_v3": w_cx, "raddino_v3": w_rd, "val_core_macro_auroc": ens["val_macro_auroc"]},
        "raddino_platt_holdout": _summarize_core5(y_ho, ph_rd, m_ho),
        "ensemble_holdout": _summarize_core5(y_ho, ph_ens, m_ho),
        "confirm_neg_alert_rate": ab_confirm["negative_image_alert_rate"],
        "triage_neg_alert_rate": ab_triage["negative_image_alert_rate"],
        "confirm_ppv_ge_70": f"{sum(1 for v in confirm_active if v['precision'] >= 0.70)}/{len(confirm_active)}",
        "confirm_spec_ge_98": f"{sum(1 for v in confirm_active if v['specificity'] >= 0.98)}/{len(confirm_active)}",
        "triage_recall_ge_90": f"{sum(1 for v in triage_active if v['recall'] >= 0.90)}/{len(triage_active)}",
        "confirm_burden": {k: v for k, v in ab_confirm.items() if k != "per_class"},
        "triage_burden": {k: v for k, v in ab_triage.items() if k != "per_class"},
    }


def main() -> None:
    data = np.load(NPZ_PATH)
    required = ("z_val_cx3", "z_hold_cx3", "z_val_rd_bce", "z_hold_rd_bce", "z_val_rd_asl", "z_hold_rd_asl", "y_val_union", "y_val_majority", "m_val", "y_hold_union", "y_hold_majority", "m_hold")
    missing = [k for k in required if k not in data.files]
    if missing:
        raise KeyError(f"Missing keys in {NPZ_PATH.name}: {missing}")

    results: dict[str, Any] = {"l2_reg": 0.0001, "source": str(NPZ_PATH.relative_to(REPO_ROOT))}
    for mode, yv_key, yh_key in (("union", "y_val_union", "y_hold_union"), ("majority", "y_val_majority", "y_hold_majority")):
        yv, yh = data[yv_key].astype(np.float64), data[yh_key].astype(np.float64)
        mv, mh = data["m_val"].astype(np.float64), data["m_hold"].astype(np.float64)
        results[mode] = {
            "bce_platt": _evaluate_pair(data["z_val_cx3"], data["z_hold_cx3"], data["z_val_rd_bce"], data["z_hold_rd_bce"], yv, yh, mv, mh),
            "asl_platt": _evaluate_pair(data["z_val_cx3"], data["z_hold_cx3"], data["z_val_rd_asl"], data["z_hold_rd_asl"], yv, yh, mv, mh),
        }

    OUT_PATH.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    for mode in ("union", "majority"):
        print(f"\n=== {mode.upper()} ===")
        for loss in ("bce_platt", "asl_platt"):
            r = results[mode][loss]
            em = r["ensemble_holdout"]
            rm = r["raddino_platt_holdout"]
            print(
                f"{loss:10s} | RD AUROC={rm['core_macro_auroc']} AUPRC={rm['core_macro_auprc']} NLL={rm['mean_nll']} ECE={rm['mean_ece']} "
                f"| ENS AUROC={em['core_macro_auroc']} AUPRC={em['core_macro_auprc']} NLL={em['mean_nll']} Brier={em['mean_brier']} ECE={em['mean_ece']} "
                f"| w={r['weights']['convnext_v3']}/{r['weights']['raddino_v3']} "
                f"| ConfirmNeg={r['confirm_neg_alert_rate']:.4f} PPV70={r['confirm_ppv_ge_70']} Spec98={r['confirm_spec_ge_98']} "
                f"| TriageNeg={r['triage_neg_alert_rate']:.4f} Rec90={r['triage_recall_ge_90']}"
            )


if __name__ == "__main__":
    main()
