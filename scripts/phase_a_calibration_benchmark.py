"""Phase A (Steps A1-A3) CPU calibration & dual operating-point benchmark.

Uses ONLY NB13 Version 3 raw logits (eval_results/nb13_v3_27_12/unified_v2/)
with ALL calibration parameters, ensemble weights, and thresholds fitted
strictly on vindr_val (1,500 images) and evaluated on vindr_holdout (3,000 images).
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

NPZ_PATH = REPO_ROOT / "eval_results" / "nb13_v3_27_12" / "unified_v2" / "raw_predictions_v2.npz"
THR_PATH = REPO_ROOT / "eval_results" / "nb13_v3_27_12" / "unified_v2" / "optimal_thresholds_v2.json"
OUT_DIR = REPO_ROOT / "eval_results" / "phase_a_calibration"


def _clean_float(val: float | None, digits: int = 6) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _summarize_probs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    obs_cols = [c for c in range(len(UNIFIED_15_CLASSES)) if bool(np.all(mask[:, c] > 0))]
    core_cols = [c for c in obs_cols if CLINICAL_TIERS[UNIFIED_15_CLASSES[c]] == "core"]

    per_class: dict[str, dict[str, Any]] = {}
    core_aucs, core_auprcs, obs_nlls, obs_briers, obs_eces = [], [], [], [], []
    for c in obs_cols:
        name = UNIFIED_15_CLASSES[c]
        yt = y_true[:, c]
        yp = np.clip(y_prob[:, c], 1e-7, 1.0 - 1e-7)
        cal = compute_calibration_and_pr_metrics(yt, yp, n_bins=10)
        nll = _binary_nll(yt, yp)
        prev = float(np.mean(yt))
        mean_p = float(np.mean(yp))
        per_class[name] = {
            "tier": CLINICAL_TIERS[name],
            "positives": int(np.sum(yt >= 0.5)),
            "prevalence": _clean_float(prev),
            "mean_prob": _clean_float(mean_p),
            "prob_to_prev_ratio": _clean_float(mean_p / prev, 3) if prev > 0 else None,
            "nll": _clean_float(nll),
            **{k: _clean_float(v) for k, v in cal.items()},
        }
        obs_nlls.append(nll)
        obs_briers.append(cal["brier"])
        obs_eces.append(cal["ece"])
        if c in core_cols:
            if np.isfinite(cal["auroc"]):
                core_aucs.append(cal["auroc"])
            if np.isfinite(cal["auprc"]):
                core_auprcs.append(cal["auprc"])

    return {
        "core_macro_auroc": _clean_float(float(np.mean(core_aucs)) if core_aucs else None),
        "core_macro_auprc": _clean_float(float(np.mean(core_auprcs)) if core_auprcs else None),
        "obs_mean_nll": _clean_float(float(np.mean(obs_nlls)) if obs_nlls else None),
        "obs_mean_brier": _clean_float(float(np.mean(obs_briers)) if obs_briers else None),
        "obs_mean_ece": _clean_float(float(np.mean(obs_eces)) if obs_eces else None),
        "per_class": per_class,
    }


def _evaluate_dual_tiers(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_hold: np.ndarray,
    p_hold: np.ndarray,
    mask_val: np.ndarray,
    mask_hold: np.ndarray,
    triage_min_recall: float = 0.90,
    confirm_min_ppv: float = 0.70,
    confirm_min_spec: float = 0.98,
    min_val_positives: int = 20,
) -> dict[str, Any]:
    obs_cols = [c for c in range(len(UNIFIED_15_CLASSES)) if bool(np.all(mask_val[:, c] > 0))]
    dual: dict[str, dict[str, Any]] = {}
    triage_thrs: dict[str, float | None] = {}
    confirm_thrs: dict[str, float | None] = {}
    eligibility_matrix: dict[str, str] = {}

    for c, name in enumerate(UNIFIED_15_CLASSES):
        if c not in obs_cols:
            eligibility_matrix[name] = "unobserved_inactive" if name in ("Tuberculosis", "Mass") else "research_only_unobserved"
            triage_thrs[name] = None
            confirm_thrs[name] = None
            continue
        fit = fit_dual_operating_points(
            y_val[:, c],
            p_val[:, c],
            triage_min_recall=triage_min_recall,
            confirm_min_ppv=confirm_min_ppv,
            confirm_min_spec=confirm_min_spec,
            min_val_positives=min_val_positives,
        )
        dual[name] = fit
        triage_thrs[name] = float(fit["triage"]["threshold"]) if fit["triage"]["eligible"] else None
        confirm_thrs[name] = float(fit["confirm"]["threshold"]) if fit["confirm"]["eligible"] else None
        if not fit["triage"]["eligible"]:
            eligibility_matrix[name] = "inactive_single_class"
        elif fit["confirm"]["eligible"]:
            eligibility_matrix[name] = "confirm_and_triage"
        elif fit["val_positives"] >= min_val_positives:
            eligibility_matrix[name] = "triage_only_low_ppv"
        else:
            eligibility_matrix[name] = "triage_only_rare_support"

    return {
        "fitted_dual_points": dual,
        "triage_thresholds": triage_thrs,
        "confirm_thresholds": confirm_thrs,
        "eligibility_matrix": eligibility_matrix,
        "holdout_triage_burden": compute_alert_burden(y_hold, p_hold, triage_thrs, mask_hold),
        "holdout_confirm_burden": compute_alert_burden(y_hold, p_hold, confirm_thrs, mask_hold),
    }


def _select_l2_by_val_cv(
    z_val: np.ndarray,
    y_val: np.ndarray,
    m_val: np.ndarray,
    candidates: tuple[float, ...] = (0.05, 0.01, 0.001, 0.0001),
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[float, dict[str, float]]:
    """Select L2 regularization strictly on vindr_val via 5-fold CV mean NLL (zero holdout access)."""
    n = z_val.shape[0]
    if not candidates or not 2 <= n_folds <= n:
        raise ValueError("Require L2 candidates and between 2 and n validation folds")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    obs_cols = [c for c in range(len(UNIFIED_15_CLASSES)) if bool(np.all(m_val[:, c] > 0))]
    scores: dict[str, float] = {}
    if not obs_cols:
        raise ValueError("No fully observed validation classes for CV")
    best_l2, best_nll = candidates[0], float("inf")
    for l2 in candidates:
        fold_nlls = []
        for f_idx in range(n_folds):
            va_i = folds[f_idx]
            tr_i = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
            params = fit_per_class_platt_calibration(z_val[tr_i], y_val[tr_i], m_val[tr_i], l2_reg=l2)
            p_f = apply_per_class_platt(z_val[va_i], params)
            fold_nlls.append(float(np.mean([_binary_nll(y_val[va_i, c], p_f[:, c]) for c in obs_cols])))
        mean_nll = float(np.mean(fold_nlls))
        scores[str(l2)] = round(mean_nll, 6)
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_l2 = l2
    return best_l2, scores


def run_benchmark() -> dict[str, Any]:
    with np.load(NPZ_PATH) as archive:
        if tuple(archive["classes"]) != tuple(UNIFIED_15_CLASSES):
            raise ValueError("Unexpected NB13 class order")
        val_ids, hold_ids = archive["val_image_ids"], archive["hold_image_ids"]
        if (val_ids.shape != (1500,) or hold_ids.shape != (3000,)
                or np.unique(np.concatenate((val_ids, hold_ids))).size != 4500):
            raise ValueError("Expected 1500 validation and 3000 disjoint, unique holdout image IDs")
        data = {}
        for split, ids in (("val", val_ids), ("hold", hold_ids)):
            for key in (f"y_{split}_union", f"y_{split}_majority", f"m_{split}",
                        f"z_{split}_cx", f"z_{split}_rd", f"p_{split}_ens"):
                if key == "p_val_ens":
                    continue
                data[key] = archive[key]
                if data[key].shape != (len(ids), len(UNIFIED_15_CLASSES)):
                    raise ValueError(f"Unexpected NB13 shape for {key}")
    old_thr_json = json.loads(THR_PATH.read_text(encoding="utf-8"))

    y_val_u = data["y_val_union"].astype(np.float64)
    y_val_m = data["y_val_majority"].astype(np.float64)
    m_val = data["m_val"].astype(np.float64)
    y_hold_u = data["y_hold_union"].astype(np.float64)
    y_hold_m = data["y_hold_majority"].astype(np.float64)
    m_hold = data["m_hold"].astype(np.float64)

    z_val_cx = data["z_val_cx"].astype(np.float64)
    z_hold_cx = data["z_hold_cx"].astype(np.float64)
    z_val_rd = data["z_val_rd"].astype(np.float64)
    z_hold_rd = data["z_hold_rd"].astype(np.float64)

    p_hold_ens_base = data["p_hold_ens"].astype(np.float64)
    old_ens_thrs = {k: float(v["threshold"]) for k, v in old_thr_json["thresholds"]["ensemble_v2"].items()}

    # 1. Baseline NB13 v3 (scalar T + 0.5/0.5 ensemble + union min_precision=0.30)
    baseline = {
        "union_metrics": _summarize_probs(y_hold_u, p_hold_ens_base, m_hold),
        "majority_metrics": _summarize_probs(y_hold_m, p_hold_ens_base, m_hold),
        "union_alert_burden": compute_alert_burden(y_hold_u, p_hold_ens_base, old_ens_thrs, m_hold),
        "majority_alert_burden": compute_alert_burden(y_hold_m, p_hold_ens_base, old_ens_thrs, m_hold),
    }

    obs_core_cols = [
        c for c, name in enumerate(UNIFIED_15_CLASSES)
        if CLINICAL_TIERS[name] == "core" and bool(np.all(m_val[:, c] > 0))
    ]

    # 2. Per-Class Regularized Platt (L2 chosen strictly via 5-fold CV on vindr_val)
    strategies: dict[str, Any] = {}
    export_thresholds: dict[str, Any] = {"selection": "5fold_cv_on_vindr_val_1500_only"}
    for mode, y_val_ref, y_hold_ref in (("union", y_val_u, y_hold_u), ("majority", y_val_m, y_hold_m)):
        l2_cx, cv_cx = _select_l2_by_val_cv(z_val_cx, y_val_ref, m_val)
        l2_rd, cv_rd = _select_l2_by_val_cv(z_val_rd, y_val_ref, m_val)
        platt_cx = fit_per_class_platt_calibration(z_val_cx, y_val_ref, m_val, l2_reg=l2_cx)
        platt_rd = fit_per_class_platt_calibration(z_val_rd, y_val_ref, m_val, l2_reg=l2_rd)
        pv_cx = apply_per_class_platt(z_val_cx, platt_cx)
        ph_cx = apply_per_class_platt(z_hold_cx, platt_cx)
        pv_rd = apply_per_class_platt(z_val_rd, platt_rd)
        ph_rd = apply_per_class_platt(z_hold_rd, platt_rd)

        ens_fit = fit_validation_ensemble_weights(
            [pv_cx[:, obs_core_cols], pv_rd[:, obs_core_cols]],
            y_val_ref[:, obs_core_cols],
            steps=40,
        )
        w_cx, w_rd = ens_fit["weights"]
        pv_ens = w_cx * pv_cx + w_rd * pv_rd
        ph_ens = w_cx * ph_cx + w_rd * ph_rd

        dual_eval = _evaluate_dual_tiers(y_val_ref, pv_ens, y_hold_ref, ph_ens, m_val, m_hold)
        strategies[f"platt_l2_{mode}_fit"] = {
            "selected_l2": {"convnext_tiny_v2": l2_cx, "rad_dino_3seed_v2": l2_rd, "cv_nll_cx": cv_cx, "cv_nll_rd": cv_rd},
            "val_fit_weights": {"convnext_tiny_v2": w_cx, "rad_dino_3seed_v2": w_rd, "val_core_macro_auroc": ens_fit["val_macro_auroc"]},
            "platt_params": {"convnext_tiny_v2": platt_cx, "rad_dino_3seed_v2": platt_rd},
            "convnext_holdout": _summarize_probs(y_hold_ref, ph_cx, m_hold),
            "raddino_holdout": _summarize_probs(y_hold_ref, ph_rd, m_hold),
            "ensemble_holdout": _summarize_probs(y_hold_ref, ph_ens, m_hold),
            "dual_operating_points": dual_eval,
        }
        export_thresholds[mode] = {
            "selected_l2": {"convnext_tiny_v2": l2_cx, "rad_dino_3seed_v2": l2_rd},
            "weights": {"convnext_tiny_v2": w_cx, "rad_dino_3seed_v2": w_rd},
            "platt_convnext": {k: {"a": v["a"], "b": v["b"], "fitted": v["fitted"]} for k, v in platt_cx.items()},
            "platt_raddino": {k: {"a": v["a"], "b": v["b"], "fitted": v["fitted"]} for k, v in platt_rd.items()},
            "triage_thresholds": dual_eval["triage_thresholds"],
            "confirm_thresholds": dual_eval["confirm_thresholds"],
            "eligibility_matrix": dual_eval["eligibility_matrix"],
        }

    # Also test cross-reference: union-fit Platt + union-fit dual operating points evaluated on majority
    u_platt_cx = strategies["platt_l2_union_fit"]["platt_params"]["convnext_tiny_v2"]
    u_platt_rd = strategies["platt_l2_union_fit"]["platt_params"]["rad_dino_3seed_v2"]
    u_w = strategies["platt_l2_union_fit"]["val_fit_weights"]
    ph_ens_u_on_m = u_w["convnext_tiny_v2"] * apply_per_class_platt(z_hold_cx, u_platt_cx) + u_w["rad_dino_3seed_v2"] * apply_per_class_platt(z_hold_rd, u_platt_rd)
    u_dual = strategies["platt_l2_union_fit"]["dual_operating_points"]

    report = {
        "phase": "Phase A (Steps A1-A3) CPU Calibration & Dual Operating Points",
        "selection": "5fold_cv_on_vindr_val_1500_only",
        "inputs": {"npz": str(NPZ_PATH.relative_to(REPO_ROOT)), "thresholds": str(THR_PATH.relative_to(REPO_ROOT))},
        "baseline_nb13_v3": baseline,
        "platt_strategies": strategies,
        "union_fit_evaluated_on_majority": {
            "metrics": _summarize_probs(y_hold_m, ph_ens_u_on_m, m_hold),
            "triage_burden": compute_alert_burden(y_hold_m, ph_ens_u_on_m, u_dual["triage_thresholds"], m_hold),
            "confirm_burden": compute_alert_burden(y_hold_m, ph_ens_u_on_m, u_dual["confirm_thresholds"], m_hold),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "phase_a_calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT_DIR / "calibrated_thresholds_v2.json").write_text(json.dumps(export_thresholds, indent=2), encoding="utf-8")
    return report


def _print_summary(report: dict[str, Any]) -> None:
    b_u = report["baseline_nb13_v3"]["union_metrics"]
    b_m = report["baseline_nb13_v3"]["majority_metrics"]
    b_ab_m = report["baseline_nb13_v3"]["majority_alert_burden"]
    b_ab_u = report["baseline_nb13_v3"]["union_alert_burden"]
    p_u = report["platt_strategies"]["platt_l2_union_fit"]
    p_m = report["platt_strategies"]["platt_l2_majority_fit"]

    print("=== PHASE A CALIBRATION COMPARISON (HOLD-OUT N=3,000, FIT ON VAL N=1,500 ONLY) ===")
    print(f"Baseline NB13 v3 (Union)   : AUROC={b_u['core_macro_auroc']} | AUPRC={b_u['core_macro_auprc']} | NLL={b_u['obs_mean_nll']} | Brier={b_u['obs_mean_brier']} | ECE={b_u['obs_mean_ece']} | NegAlert={b_ab_u['negative_image_alert_rate']:.4f} ({b_ab_u['negative_images_with_alert']}/{b_ab_u['negative_images']})")
    print(f"Platt-L2 Union-fit (Union) : AUROC={p_u['ensemble_holdout']['core_macro_auroc']} | AUPRC={p_u['ensemble_holdout']['core_macro_auprc']} | NLL={p_u['ensemble_holdout']['obs_mean_nll']} | Brier={p_u['ensemble_holdout']['obs_mean_brier']} | ECE={p_u['ensemble_holdout']['obs_mean_ece']} | l2={p_u['selected_l2']['convnext_tiny_v2']}/{p_u['selected_l2']['rad_dino_3seed_v2']} | w={p_u['val_fit_weights']}")
    c_u = p_u["dual_operating_points"]["holdout_confirm_burden"]
    t_u = p_u["dual_operating_points"]["holdout_triage_burden"]
    print(f"  -> Union Confirm Tier    : active={c_u['active_classes']}/9 | NegAlert={c_u['negative_image_alert_rate']:.4f} ({c_u['negative_images_with_alert']}/{c_u['negative_images']}) | TP={c_u['total_tp']} FP={c_u['total_fp']}")
    print(f"  -> Union Triage Tier     : active={t_u['active_classes']}/9 | NegAlert={t_u['negative_image_alert_rate']:.4f} ({t_u['negative_images_with_alert']}/{t_u['negative_images']}) | TP={t_u['total_tp']} FP={t_u['total_fp']}")

    print(f"\nBaseline NB13 v3 (Majority): AUROC={b_m['core_macro_auroc']} | AUPRC={b_m['core_macro_auprc']} | NLL={b_m['obs_mean_nll']} | Brier={b_m['obs_mean_brier']} | ECE={b_m['obs_mean_ece']} | NegAlert={b_ab_m['negative_image_alert_rate']:.4f} ({b_ab_m['negative_images_with_alert']}/{b_ab_m['negative_images']})")
    print(f"Platt-L2 Maj-fit (Majority): AUROC={p_m['ensemble_holdout']['core_macro_auroc']} | AUPRC={p_m['ensemble_holdout']['core_macro_auprc']} | NLL={p_m['ensemble_holdout']['obs_mean_nll']} | Brier={p_m['ensemble_holdout']['obs_mean_brier']} | ECE={p_m['ensemble_holdout']['obs_mean_ece']} | l2={p_m['selected_l2']['convnext_tiny_v2']}/{p_m['selected_l2']['rad_dino_3seed_v2']} | w={p_m['val_fit_weights']}")
    c_m = p_m["dual_operating_points"]["holdout_confirm_burden"]
    t_m = p_m["dual_operating_points"]["holdout_triage_burden"]
    print(f"  -> Maj Confirm Tier      : active={c_m['active_classes']}/9 | NegAlert={c_m['negative_image_alert_rate']:.4f} ({c_m['negative_images_with_alert']}/{c_m['negative_images']}) | TP={c_m['total_tp']} FP={c_m['total_fp']}")
    print(f"  -> Maj Triage Tier       : active={t_m['active_classes']}/9 | NegAlert={t_m['negative_image_alert_rate']:.4f} ({t_m['negative_images_with_alert']}/{t_m['negative_images']}) | TP={t_m['total_tp']} FP={t_m['total_fp']}")

    print("\nPneumothorax Calibration Check (Majority):")
    print("  Baseline:", b_m["per_class"]["Pneumothorax"])
    print("  Platt-L2:", p_m["ensemble_holdout"]["per_class"]["Pneumothorax"])
    print("\nMajority Eligibility Matrix:", json.dumps(p_m["dual_operating_points"]["eligibility_matrix"], indent=2))


if __name__ == "__main__":
    rep = run_benchmark()
    _print_summary(rep)
