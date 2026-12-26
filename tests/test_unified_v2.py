"""Unit tests for Unified 1-Head v2 architecture, metrics, LayerCAM, and NB13."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import torch

from src.models.unified_multidataset import (
    CLINICAL_TIERS,
    UNIFIED_15_CLASSES,
    PartialLabelAsymmetricLoss,
    UnifiedChestXrayNet,
    compute_calibration_and_pr_metrics,
    compute_layercam,
    fit_precision_constrained_thresholds,
    fit_validation_ensemble_weights,
)


def test_unified_schema_excludes_covid_and_stratifies_tiers():
    assert len(UNIFIED_15_CLASSES) == 15
    assert "COVID-19" not in UNIFIED_15_CLASSES
    assert "Tuberculosis" in UNIFIED_15_CLASSES
    counts = {"core": 0, "airspace": 0, "research": 0, "screening": 0}
    for cls in UNIFIED_15_CLASSES:
        counts[CLINICAL_TIERS[cls]] += 1
    assert counts == {"core": 6, "airspace": 3, "research": 5, "screening": 1}


def test_partial_label_asymmetric_loss_isolates_masked_entries():
    loss_fn = PartialLabelAsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05)
    logits = torch.randn(4, 15, requires_grad=True)
    targets = torch.randint(0, 2, (4, 15)).float()
    mask = torch.zeros(4, 15)
    mask[:, :14] = 1.0  # TB column unobserved

    loss = loss_fn(logits, targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[:, 14] == 0.0)
    assert torch.any(logits.grad[:, :14] != 0.0)


def test_unified_net_shapes_and_linear_probe_freezing():
    x = torch.randn(2, 3, 256, 256)
    for backbone in ("densenet121", "convnext_tiny"):
        model = UnifiedChestXrayNet(backbone=backbone, pretrained=False, linear_probe=True)
        assert all(not p.requires_grad for p in model.encoder.parameters())
        assert all(p.requires_grad for p in model.head.parameters())
        out = model(x)
        assert out.shape == (2, 15)


def test_layercam_recovers_small_32x32_nodule_peak():
    act = torch.ones(1, 4, 32, 32) * 0.1
    grad = torch.zeros(1, 4, 32, 32)
    act[0, 2, 11, 23] = 5.0
    grad[0, 2, 11, 23] = 3.0
    grad[0, 0, 5, 5] = -2.0  # negative gradient must be ReLU'd out
    cam = compute_layercam(act, grad)
    assert cam.shape == (32, 32)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6
    peak_y, peak_x = np.unravel_index(np.argmax(cam), cam.shape)
    assert (peak_y, peak_x) == (11, 23)


def test_calibration_precision_threshold_and_ensemble_helpers():
    rng = np.random.default_rng(7)
    y = np.array([0] * 90 + [1] * 10, dtype=np.int32)
    p_good = np.clip(y * 0.65 + rng.normal(0.15, 0.12, size=100), 0.01, 0.99)
    p_weak = rng.uniform(0.0, 1.0, size=100)

    metrics = compute_calibration_and_pr_metrics(y, p_good)
    assert 0.9 < metrics["auroc"] <= 1.0
    assert 0.7 < metrics["auprc"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert 0.0 <= metrics["brier"] <= 1.0

    thr = fit_precision_constrained_thresholds(y, p_good, min_precision=0.50)
    assert thr["constraint_met"] == 1.0
    assert thr["precision"] >= 0.50
    assert thr["recall"] > 0.50

    ens = fit_validation_ensemble_weights([p_good, p_weak], y, steps=20)
    assert abs(sum(ens["weights"]) - 1.0) < 1e-6
    assert ens["weights"][0] > ens["weights"][1]
    assert ens["val_macro_auroc"] >= metrics["auroc"]


def test_nb13_json_and_code_cells_parse_cleanly():
    nb_path = Path("kaggle/13_unified_multidataset_vindr_eval.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"nb13-cell-{idx}")


def test_nb14_step1_benchmark_json_and_code_cells_parse_cleanly():
    nb_path = Path("kaggle/14_step1_vindr_benchmark_and_audits.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"nb14-cell-{idx}")
