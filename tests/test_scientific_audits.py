"""Unit tests for Phase 2 scientific audit scripts."""

from __future__ import annotations

import numpy as np

from scripts.audit_dense_unet_gate import evaluate_mask_gate_health, summarize_gate_audit
from scripts.audit_rsna_nih_overlap import compute_rsna_nih_overlap
from scripts.audit_shortcut_counterfactual import (
    evaluate_counterfactual_sensitivity,
    mask_corner_markers,
    mask_extrathoracic_background,
)


def test_rsna_nih_overlap_detects_clean_and_leaked_splits():
    nih_rows = [
        {"image_id": "00000001_000", "patient_id": "1", "split": "train"},
        {"image_id": "00000002_000", "patient_id": "2", "split": "val"},
        {"image_id": "00000003_000", "patient_id": "3", "split": "test"},
    ]
    clean_rsna = [{"rsna_id": "r1", "nih_image_id": "00000003_000", "nih_patient_id": "3"}]
    clean = compute_rsna_nih_overlap(nih_rows, clean_rsna)
    assert clean["train_leakage_detected"] is False
    assert clean["splits"]["test"]["overlap_images"] == 1
    assert clean["splits"]["train"]["overlap_images"] == 0

    leaked_rsna = [
        {"rsna_id": "r2", "nih_image_id": "00000001_000", "nih_patient_id": "1"},
        {"rsna_id": "r3", "nih_image_id": "00000099_000", "nih_patient_id": "1"},
    ]
    leaked = compute_rsna_nih_overlap(nih_rows, leaked_rsna)
    assert leaked["train_leakage_detected"] is True
    assert leaked["splits"]["train"]["overlap_images"] == 1
    assert leaked["splits"]["train"]["overlap_patients"] == 1


def test_dense_unet_gate_audit_classifies_all_bypass_modes():
    h, w = 100, 100

    healthy = np.zeros((h, w), dtype=np.uint8)
    healthy[20:80, 15:45] = 1
    healthy[20:80, 55:85] = 1
    res_ok = evaluate_mask_gate_health(healthy)
    assert res_ok["status"] == "passed"
    assert res_ok["bypassed"] is False

    blank = np.zeros((h, w), dtype=np.uint8)
    blank[0:2, 0:2] = 1
    res_hard = evaluate_mask_gate_health(blank)
    assert res_hard["status"] == "hard_bypass"
    assert res_hard["bypassed"] is True

    small_sym = np.zeros((h, w), dtype=np.uint8)
    small_sym[40:60, 20:45] = 1
    small_sym[40:60, 55:80] = 1  # coverage = 0.10
    res_soft = evaluate_mask_gate_health(small_sym)
    assert res_soft["status"] == "soft_bypass"
    assert res_soft["bypassed"] is True

    unilateral = np.zeros((h, w), dtype=np.uint8)
    unilateral[10:70, 10:35] = 1  # coverage = 0.15, left-only symmetry = 0.0
    res_sym = evaluate_mask_gate_health(unilateral)
    assert res_sym["status"] == "symmetry_bypass"
    assert res_sym["bypassed"] is True

    summary = summarize_gate_audit(
        [
            {"pathology": "Cardiomegaly", **res_ok},
            {"pathology": "Effusion", **res_hard},
            {"pathology": "Atelectasis", **res_soft},
            {"pathology": "Pneumothorax", **res_sym},
        ]
    )
    assert summary["total_samples"] == 4
    assert summary["passed"] == 1
    assert summary["hard_bypass"] == 1
    assert summary["soft_bypass"] == 1
    assert summary["symmetry_bypass"] == 1
    assert summary["total_bypass_rate"] == 0.75
    assert summary["per_pathology"]["Effusion"]["bypass_rate"] == 1.0


def test_counterfactual_shortcut_audit_flags_corner_dependent_predictor():
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[16:48, 16:48] = 0.8  # lung signal
    img[0:5, 0:5] = 1.0      # bright R/L corner marker

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 1

    bg_masked = mask_extrathoracic_background(img, mask, fill_value=0.0)
    assert bg_masked[0, 0, 0] == 0.0
    assert np.isclose(bg_masked[32, 32, 0], 0.8)

    corner_masked = mask_corner_markers(img, corner_frac=0.14, fill_value=0.0)
    assert corner_masked[0, 0, 0] == 0.0
    assert np.isclose(corner_masked[32, 32, 0], 0.8)

    def shortcut_pred(x: np.ndarray) -> float:
        return 0.9 if float(x[0:5, 0:5].mean()) > 0.5 else 0.1

    def lung_only_pred(x: np.ndarray) -> float:
        return 0.85 if float(x[16:48, 16:48].mean()) > 0.5 else 0.15

    flagged = evaluate_counterfactual_sensitivity(shortcut_pred, [img], [mask], threshold=0.5)
    assert flagged["shortcut_risk_flag"] is True
    assert flagged["flip_rate_corners"] == 1.0
    assert abs(flagged["mean_abs_delta_corners"] - 0.8) < 1e-6

    clean = evaluate_counterfactual_sensitivity(lung_only_pred, [img], [mask], threshold=0.5)
    assert clean["shortcut_risk_flag"] is False
    assert clean["mean_abs_delta_corners"] == 0.0
    assert clean["mean_abs_delta_bg"] == 0.0


def test_unmapped_rsna_does_not_certify_independence():
    nih = [{"image_id": "a", "patient_id": "1", "split": "train"}]
    result = compute_rsna_nih_overlap(nih, [{"rsna_id": "unknown"}])
    assert result["train_leakage_detected"] is None
    assert result["unresolved_ids"] == 1


def test_multilabel_bypass_counts_images_once():
    record = evaluate_mask_gate_health(np.zeros((8, 8)))
    result = summarize_gate_audit([{**record, "pathologies": ["Effusion", "Cardiomegaly"]}])
    assert result["total_samples"] == 1
    assert result["per_pathology"]["Cardiomegaly"]["bypassed"] == 1
    assert result["per_pathology"]["Effusion"]["bypassed"] == 1


def test_counterfactual_rejects_nonfinite_predictions():
    import pytest
    with pytest.raises(ValueError, match="probability"):
        evaluate_counterfactual_sensitivity(lambda _: np.nan, [np.ones((8, 8, 3))], [np.ones((8, 8))])
