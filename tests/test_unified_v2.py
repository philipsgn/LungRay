"""Unit tests for Unified 1-Head v2 architecture, metrics, LayerCAM, and NB13."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.unified_multidataset import (
    CHEXPERT_TO_UNIFIED,
    CLINICAL_TIERS,
    UNIFIED_15_CLASSES,
    PartialLabelAsymmetricLoss,
    UnifiedChestXrayNet,
    compute_calibration_and_pr_metrics,
    compute_layercam,
    encode_chexpert_row,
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
        model.train()
        assert not model.encoder.training and model.head.training
        assert all(not p.requires_grad for p in model.encoder.parameters())
        assert all(p.requires_grad for p in model.head.parameters())
        if backbone == "convnext_tiny":
            for stage in (2, 3):
                assert isinstance(model.encoder.stages[stage].blocks[-1], torch.nn.Module)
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


def test_nb14_reports_only_evaluable_core_classes(tmp_path):
    from src.models.unified_multidataset import VINDR_TO_UNIFIED
    assert VINDR_TO_UNIFIED["Nodule/Mass"] == 5
    nb = json.loads(next(Path("kaggle").glob("14_*ipynb")).read_bytes())
    source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "AG_MODEL.encoder" not in source and "backbone_name=backbone" in source
    assert "norm_boxes[0]" not in source and "fit_precision_constrained_thresholds" not in source
    fit = next(x for x in ast.walk(ast.parse(source)) if isinstance(x, ast.Call)
               and isinstance(x.func, ast.Name) and x.func.id == "fit_validation_ensemble_weights")
    assert "y_val" in ast.unparse(fit) and "y_te" not in ast.unparse(fit)
    fn = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == "summarize_15")
    env = dict(globals(), OUT_DIR=tmp_path, SEED=42, HOLDOUT=[{"image_id": i} for i in range(4)],
               bootstrap_auroc_ci=lambda *args, **kwargs: [None, None])
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "nb14", "exec"), env)
    targets = np.zeros((4, 15))
    targets[0, [0, 1, 2, 5, 7]] = 1
    report = env["summarize_15"](targets, targets, np.ones_like(targets), "check")
    assert report["core_count"] == 5 and "Mass" not in report["core_classes"]
    assert report["core_macro_auroc"] == 1.0


def test_ensemble_rejects_broadcast_and_undefined_objective():
    import pytest
    with pytest.raises(ValueError):
        fit_validation_ensemble_weights([np.ones((3, 1))], np.ones((3, 2)))
    with pytest.raises(ValueError):
        fit_validation_ensemble_weights([np.ones(3)], np.zeros(3))


def test_chexpert_u_ignore_encoding_masks_uncertain_and_missing():
    assert len(CHEXPERT_TO_UNIFIED) == 8
    tgt, mask = encode_chexpert_row(
        {
            "Atelectasis": 1.0,
            "Cardiomegaly": 0.0,
            "Pleural Effusion": -1.0,
            "Lung Lesion": float("nan"),
            "Pneumonia": "",
            "Pneumothorax": None,
            "Consolidation": "1.0",
            "Edema": "0.0",
        }
    )
    assert tgt.shape == (15,) and mask.shape == (15,)
    assert tgt[0] == 1.0 and mask[0] == 1.0  # Atelectasis positive
    assert tgt[1] == 0.0 and mask[1] == 1.0  # Cardiomegaly negative
    assert tgt[2] == 0.0 and mask[2] == 0.0  # Pleural Effusion uncertain -> U-Ignore
    assert tgt[5] == 0.0 and mask[5] == 0.0  # Lung Lesion NaN -> U-Ignore
    assert tgt[6] == 0.0 and mask[6] == 0.0  # Pneumonia blank -> U-Ignore
    assert tgt[7] == 0.0 and mask[7] == 0.0  # Pneumothorax None -> U-Ignore
    assert tgt[8] == 1.0 and mask[8] == 1.0  # Consolidation string positive
    assert tgt[9] == 0.0 and mask[9] == 1.0  # Edema string negative
    assert float(mask[14]) == 0.0  # TB unobserved in CheXpert


def test_nb13_unified_v2_contracts_and_zero_leakage():
    nb_path = Path("kaggle/13_unified_multidataset_vindr_eval.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    assert all(not c.get("outputs") for c in code_cells)
    source = "\n".join("".join(c["source"]) for c in code_cells)
    assert "encode_chexpert_row" in source
    assert "atomic_save_checkpoint" in source
    assert "DEADLINE_TS" in source
    assert "target_majority" in source and '"union"' in source and '"majority"' in source
    assert "norm_boxes[0]" not in source
    tree = ast.parse(source, filename="nb13")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "fit_validation_ensemble_weights":
                assert all(k.arg != "mask" for k in node.keywords)
                args_src = " ".join(ast.unparse(a) for a in node.args)
                assert "p_val" in args_src and "y_val" in args_src
                assert "hold" not in args_src.lower()
            if node.func.id == "fit_all_val_thresholds":
                args_src = " ".join(ast.unparse(a) for a in node.args)
                assert "p_val" in args_src and "y_val" in args_src
                assert "hold" not in args_src.lower()
            if node.func.id == "fit_precision_constrained_thresholds":
                args_src = " ".join(ast.unparse(a) for a in node.args)
                assert "hold" not in args_src.lower()


def _nb13_functions(tmp_path):
    import os
    import re
    import pandas as pd
    from src.models.unified_multidataset import NIH_TO_UNIFIED, VINDR_TO_UNIFIED

    env = dict(globals(), os=os, re=re, pd=pd, NIH_TO_UNIFIED=NIH_TO_UNIFIED,
               VINDR_TO_UNIFIED=VINDR_TO_UNIFIED, tmp_path=tmp_path,
               SEED=42, EPOCH_SAMPLES=20000, OUT_DIR=tmp_path)
    nb = json.loads(next(Path("kaggle").glob("13_*.ipynb")).read_bytes())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.FunctionDef):
                    exec(compile(ast.Module([node], []), "nb13", "exec"), env)
    return env


def test_nb13_nih_split_schema_and_pairwise_leakage(tmp_path):
    import pytest

    build = _nb13_functions(tmp_path)["build_nih_train_records"]
    images = tmp_path / "nih_512" / "images"
    images.mkdir(parents=True)
    meta = tmp_path / "nih.csv"
    meta.write_text("Image Index,Patient ID,Finding Labels\na.png,1,Mass|Edema\nb.png,2,No Finding\n")
    for name in ("a.png", "b.png"):
        (images / name).touch()
    splits = tmp_path / "patient_splits.csv"
    splits.write_text("Patient ID,split\n1,train\n2,val\n3,test\n")
    rows, count = build(meta, splits)
    assert count == len(rows) == 1 and rows[0]["image_id"] == "a.png"
    assert np.flatnonzero(rows[0]["target"]).tolist() == [4, 9]
    assert rows[0]["label_mask"].tolist() == [1] * 14 + [0]
    for pair in ("train,val", "train,test", "val,test"):
        a, b = pair.split(",")
        splits.write_text(f"Patient_ID,subset\n1,train\n2,{a}\n2,{b}\n")
        with pytest.raises(ValueError, match="leakage"):
            build(meta, splits)
    for bad in ("Patient ID,split\n1,test\n", "unknown,split\n1,train\n"):
        splits.write_text(bad)
        with pytest.raises(ValueError):
            build(meta, splits)


def test_nb13_frontal_paths_and_sampler(tmp_path):
    import pytest

    env = _nb13_functions(tmp_path)
    csv = tmp_path / "train.csv"
    lines = ["Path,Frontal/Lateral,Pleural Effusion"]
    for i in range(10):
        for view in ("Frontal", "Lateral"):
            path = f"train/patient{i:05d}/study1/{view}.jpg"
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).touch()
            lines.append(f"CheXpert-v1.0-small/{path},{view},1")
    csv.write_text("\n".join(lines))
    rows, patients, missing = env["build_chexpert_train_records"](csv)
    assert len(rows) == patients == 8 and not missing
    assert all(r["path"].endswith("Frontal.jpg") and r["target"][2] == 1 for r in rows)
    sample = env["sample_balanced_epoch"]
    epoch = sample(["nih"], ["cxp"] * 10000, ["vin"] * 3, 10)
    assert [epoch.count(k) for k in ("nih", "cxp", "vin")] == [4, 3, 3]
    with pytest.raises(ValueError):
        sample([], rows, rows, 10)
    csv.write_text(lines[0] + "\ntrain/unknown/a.jpg,Frontal,1")
    with pytest.raises(ValueError, match="patient"):
        env["build_chexpert_train_records"](csv)


def test_nb13_rare_threshold_and_half_precision_mask():
    y = np.zeros(1000)
    y[-1] = 1
    scores = np.full(1000, 0.5000001)
    scores[-1] = 0.5000002
    result = fit_precision_constrained_thresholds(y, scores, min_precision=0.9)
    assert result["constraint_met"] and np.array_equal(scores >= result["threshold"], y)
    logits = torch.tensor([[-100., 0.]], dtype=torch.float16, requires_grad=True)
    loss = PartialLabelAsymmetricLoss()(logits, torch.ones(1, 2), torch.tensor([[0., 1.]]))
    loss.backward()
    assert torch.isfinite(loss) and logits.grad[0, 0] == 0


def test_nb13_consensus_and_holdout(tmp_path, monkeypatch):
    env = _nb13_functions(tmp_path)
    ids = [f"img{i:05d}" for i in range(15000)]
    df = env["pd"].DataFrame({
        "image_id": np.repeat(ids, 3),
        "class_name": ["Atelectasis", "Cardiomegaly", "Cardiomegaly"] * len(ids),
        "rad_id": ["a", "b", "c"] * len(ids),
    })
    monkeypatch.setattr(env["pd"], "read_csv", lambda _: df)
    from types import SimpleNamespace
    env["os"] = SimpleNamespace(path=SimpleNamespace(exists=lambda _: True))
    train, val, hold, observed = env["build_vindr_splits"](None, tmp_path)
    assert [len(train), len(val), len(hold)] == [10500, 1500, 3000]
    assert len({r["image_id"] for r in train + val + hold}) == 15000
    assert [r["image_id"] for r in hold] == [ids[i] for i in np.random.default_rng(42).permutation(15000)[:3000]]
    assert observed == [0, 1] and hold[0]["target"][:2].tolist() == [1, 1]
    assert hold[0]["target_majority"][:2].tolist() == [0, 1]
    df = df.drop(columns="rad_id")
    assert np.isnan(env["build_vindr_splits"](None, tmp_path)[2][0]["target_majority"]).all()


def test_nb13_metadata_pruning_and_nih_disambiguation(tmp_path):
    env = _nb13_functions(tmp_path)
    # 1. Real dataset CSV alongside images/ folder
    nih_img_dir = tmp_path / "datasets" / "phanphat" / "lungray-nih-512" / "nih_512" / "images"
    nih_img_dir.mkdir(parents=True)
    nih_csv = nih_img_dir.parent / "Data_Entry_2017.csv"
    nih_csv.write_text("Image Index,Finding Labels,Patient ID\na.png,No Finding,1\n", encoding="utf-8")
    # Trap CSV deep inside images/ that must be pruned
    (nih_img_dir / "ignored.csv").write_text("Image Index,Finding Labels,Patient ID\n", encoding="utf-8")
    # 2. Notebook copy CSV without sibling images/ folder
    nb_copy = tmp_path / "notebooks" / "phanphat" / "nb" / "LungRay" / "dataset" / "nih-chestXray-14" / "Data_Entry_2017.csv"
    nb_copy.parent.mkdir(parents=True)
    nb_copy.write_text("Image Index,Finding Labels,Patient ID\na.png,No Finding,1\n", encoding="utf-8")
    # 3. patient_splits.csv at depth 6 under root must still be discovered
    splits_csv = tmp_path / "notebooks" / "phanphat" / "nb" / "LungRay" / "dataset" / "splits" / "patient_splits.csv"
    splits_csv.parent.mkdir(parents=True)
    splits_csv.write_text("Patient ID,split\n1,train\n", encoding="utf-8")
    # 4. CheXpert patient folder must be pruned
    cxp_patient = tmp_path / "datasets" / "ashery" / "chexpert" / "train" / "patient00001" / "study1"
    cxp_patient.mkdir(parents=True)
    (cxp_patient / "trap.csv").write_text("Path,Frontal/Lateral\n", encoding="utf-8")

    found = env["discover_metadata"]([tmp_path])
    found_names = {p.name for p in found}
    assert "ignored.csv" not in found_names
    assert "trap.csv" not in found_names
    assert splits_csv in found
    assert nih_csv in found and nb_copy in found

    env["METADATA"] = found
    resolved_nih = env["find_csv_with_columns"](
        ["Image Index", "Finding Labels", "Patient ID"],
        forbidden=("split", "subset"),
        predicate=lambda p: any((p.parent / d).is_dir() for d in ("images", "images_001")),
    )
    assert resolved_nih == nih_csv

    # Verify colocated patient_splits.csv next to nih_csv wins over notebook copy
    colocated_splits = nih_img_dir.parent / "patient_splits.csv"
    colocated_splits.write_text("Patient ID,split\n1,train\n", encoding="utf-8")
    candidates = [p for p in env["discover_metadata"]([tmp_path]) if p.name.lower() == "patient_splits.csv"]
    assert colocated_splits in candidates and splits_csv in candidates
    colocated = [p for p in candidates if resolved_nih is not None and p.parent == resolved_nih.parent]
    resolved_splits = colocated[0] if len(colocated) == 1 else env["unique_file"](candidates, "NIH splits")
    assert resolved_splits == colocated_splits


def test_platt_calibration_improves_miscalibrated_logits_and_ignores_unobserved():
    from src.models.unified_multidataset import (
        apply_per_class_platt,
        fit_per_class_platt_calibration,
    )

    rng = np.random.default_rng(123)
    n = 600
    y = np.zeros((n, 15), dtype=np.float32)
    m = np.zeros((n, 15), dtype=np.float32)
    z = rng.normal(0.0, 0.4, size=(n, 15)).astype(np.float32)
    # Class 0: rare positive (3%) with compressed/shifted logits mimicking ASL bias
    y[:, 0] = (rng.uniform(size=n) < 0.03).astype(np.float32)
    z[:, 0] = np.where(y[:, 0] == 1, rng.normal(0.6, 0.2, size=n), rng.normal(-0.2, 0.2, size=n))
    m[:, 0] = 1.0
    # Class 14 (TB): completely unobserved
    params = fit_per_class_platt_calibration(z, y, m, l2_reg=0.001)
    assert params["Atelectasis"]["fitted"] is True
    assert params["Atelectasis"]["val_nll_after"] < params["Atelectasis"]["val_nll_before"]
    assert params["Tuberculosis"]["fitted"] is False
    assert params["Tuberculosis"]["a"] == 1.0 and params["Tuberculosis"]["b"] == 0.0
    probs = apply_per_class_platt(z, params)
    assert probs.shape == (n, 15) and np.all((probs > 0.0) & (probs < 1.0))
    assert abs(float(probs[:, 0].mean()) - float(y[:, 0].mean())) < 0.02


def test_dual_operating_points_and_alert_burden():
    from src.models.unified_multidataset import (
        compute_alert_burden,
        fit_dual_operating_points,
    )

    rng = np.random.default_rng(9)
    y = np.array([0] * 180 + [1] * 20, dtype=np.int32)
    p = np.clip(y * 0.65 + rng.normal(0.15, 0.10, size=200), 0.001, 0.999)
    dual = fit_dual_operating_points(y, p, triage_min_recall=0.90, confirm_min_ppv=0.70, confirm_min_spec=0.98, min_val_positives=20)
    assert dual["triage"]["constraint_met"] is True and dual["triage"]["recall"] >= 0.90
    assert dual["confirm"]["eligible"] is True and dual["confirm"]["precision"] >= 0.70 and dual["confirm"]["specificity"] >= 0.98

    # Rare class below min_val_positives must be ineligible for confirm tier
    y_rare = np.array([0] * 195 + [1] * 5, dtype=np.int32)
    rare_dual = fit_dual_operating_points(y_rare, p, min_val_positives=20)
    assert rare_dual["confirm"]["eligible"] is False

    # Alert burden exact counts across 2 observed classes
    yt = np.zeros((4, 15), dtype=np.int32)
    yp = np.zeros((4, 15), dtype=np.float64)
    mask = np.zeros((4, 15), dtype=np.float64)
    mask[:, [0, 1]] = 1.0
    yt[0, 0] = 1
    yp[0, 0] = 0.9  # TP
    yp[1, 1] = 0.8  # FP on negative image
    yp[2, 0] = 0.2  # TN on negative image
    yp[3, 1] = 0.1  # TN on negative image
    ab = compute_alert_burden(yt, yp, {"Atelectasis": 0.5, "Cardiomegaly": 0.5}, mask)
    assert ab["total_tp"] == 1 and ab["total_fp"] == 1
    assert ab["negative_images"] == 3 and ab["negative_images_with_alert"] == 1
    assert abs(ab["negative_image_alert_rate"] - (1.0 / 3.0)) < 1e-6


def test_nb15_phase_a4_b1_contracts_and_zero_leakage():
    nb_path = Path("kaggle/15_phase_a4_cross_source_and_b1_b3.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    assert all(not c.get("outputs") for c in code_cells)
    source = "\n".join("".join(c["source"]) for c in code_cells)
    for token in (
        "f2198424dc364981515dc044b00f1a194d5776cf2a7f31016b95269c511e3d3a",
        "binary_cross_entropy_with_logits",
        "fit_per_class_platt_calibration",
        "fit_dual_operating_points",
        "compute_alert_burden",
        "atomic_save_checkpoint",
        "DEADLINE_TS",
        "TRAIN_DEADLINE_TS",
    ):
        assert token in source, f"Missing token {token}"
    assert "norm_boxes[0]" not in source
    assert "REPO_HINT" not in source
    tree = ast.parse(source, filename="nb15")
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"nb15-cell-{idx}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("fit_per_class_platt_calibration", "fit_dual_operating_points", "fit_validation_ensemble_weights"):
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                assert "yv_ref" in names
                assert names <= {node.func.id, "z_val_cx3", "zv_rd", "va_ok", "yv_ref", "m_val_v",
                                 "pv_cx", "pv_rd", "obs_core", "pv_ens", "c"}


@pytest.fixture
def nb15():
    import os
    from src.models.unified_multidataset import _binary_nll

    env = dict(globals(), os=os, _binary_nll=_binary_nll, SEED=42, EPOCH_SAMPLES=20000)
    data = json.loads(next(Path("kaggle").glob("15_*.ipynb")).read_bytes())
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.FunctionDef):
                    exec(compile(ast.Module([node], []), "nb15", "exec"), env)
    return env


def test_nb15_discovery_and_sampling(nb15, tmp_path):
    root = tmp_path / "notebooks/phanphat/lungray-step-2-unified-v2-training/unified_v2"
    root.mkdir(parents=True)
    wanted = [root / "best_unified_convnext_v2.pth", root / "raddino_embeddings_v2.npz", root / "a/b/x.csv"]
    for path in wanted:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for sub in ("images", "train", "valid", "test", "patient1", "study1", "images_001", "a/b/c"):
        (root / sub).mkdir()
        (root / sub / "unexpected.csv").touch()
    stale_repo = tmp_path / "notebooks/phanphat/lungray-step-2-unified-v2-training/LungRay/src/models"
    stale_repo.mkdir(parents=True)
    (stale_repo / "unified_multidataset.py").touch()
    assert nb15["discover_artifacts"]([tmp_path]) == sorted(wanted)
    epoch = nb15["sample_rebalanced_epoch"]([0], [1], [2])
    assert np.bincount(epoch).tolist() == [9000, 7000, 4000]


def test_nb15_missing_readers_and_masked_metrics(nb15, tmp_path):
    z = np.zeros((6, 15))
    y = np.full_like(z, np.nan)
    m = np.ones_like(z)
    report = nb15["summarize_masked_source"]
    empty = report(z, y, m)
    assert empty["macro_auroc"] is None
    y[:, 0] = [1, 0, 1, 0, np.nan, 0]
    z[:, 0] = [-1, 1, np.inf, np.nan, 0, -2]
    m[-1, 0] = 0
    result = report(z, y, m)
    assert result["macro_auroc"] == 0.0
    assert result["per_class"][UNIFIED_15_CLASSES[0]]["n"] == 2
    nb15["write_strict_json"](tmp_path / "report.json", [empty, result])
    p = np.linspace(0, 1, 1001)
    logits = np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1 - 1e-7))
    np.testing.assert_allclose(nb15["sigmoid_np"](logits), p, atol=1.01e-7)


def test_nb15_embedding_order_and_masked_bce(nb15):
    rows = [dict(image_id=i, target=[1], label_mask=[1]) for i in ("a", "b")]
    emb = {f"{prefix}_{key}": np.ones((2, 1)) for key in ("tr", "va", "ho") for prefix in "fym"}
    emb.update(train_ids=["a", "b"], val_ids=["a", "b"], hold_ids=["a", "b"])
    validate = nb15["validate_embeddings"]
    validate(emb, rows, rows, rows)
    for key in ("y_tr", "m_va", "y_ho", "hold_ids"):
        with pytest.raises(ValueError, match="mismatch"):
            validate({**emb, key: ["b", "a"] if key == "hold_ids" else np.zeros((2, 1))}, rows, rows, rows)
    z = torch.tensor([[0., 10.]], requires_grad=True)
    loss = nb15["masked_bce_loss"](z, torch.zeros_like(z), torch.tensor([[1., 0.]]))
    loss.backward()
    assert loss.item() == pytest.approx(np.log(2))
    assert z.grad.tolist() == [[0.5, 0.0]]


def test_exact_confirm_threshold_survives_json_replay():
    from src.models.unified_multidataset import fit_dual_operating_points

    scores = np.linspace(0, 0.7, 1500)
    scores[-2:] = [0.7155625475, 0.8]
    labels = np.zeros(1500)
    labels[:18] = labels[-2:] = 1
    result = json.loads(json.dumps(fit_dual_operating_points(labels, scores)))
    confirm = result["confirm"]
    assert confirm["eligible"] and confirm["tp"] == 2 and confirm["fp"] == 0
    assert (scores >= confirm["threshold"]).sum() == 2


def test_calibration_rejects_invalid_observations_and_optimizer_failure(monkeypatch):
    from types import SimpleNamespace

    from src.models.unified_multidataset import (
        compute_alert_burden,
        fit_dual_operating_points,
        fit_per_class_platt_calibration,
    )

    y = np.array([[0.0], [1.0]])
    mask = np.ones_like(y)
    with pytest.raises(ValueError):
        fit_dual_operating_points(y / 2, y)
    with pytest.raises(ValueError):
        compute_alert_burden(y, y, {"x": np.nan}, mask, ("x",))
    with pytest.raises(ValueError):
        fit_per_class_platt_calibration(y, y, mask, np.nan, ("x",))
    monkeypatch.setattr("scipy.optimize.minimize", lambda *a, **kw: SimpleNamespace(success=False, message="failed"))
    with pytest.raises(RuntimeError, match="Platt fit failed for x"):
        fit_per_class_platt_calibration(y, y, mask, class_names=("x",))


def test_unified_localization_net_parity_and_spatial_shape():
    from src.models.unified_multidataset import UnifiedLocalizationNet

    torch.manual_seed(0)
    ref = UnifiedChestXrayNet(backbone="convnext_tiny", pretrained=False).eval()
    loc = UnifiedLocalizationNet(pretrained=False).eval()
    loc.load_classifier_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        _, f16 = loc.forward_multiscale(x)
        assert torch.allclose(f16, ref.forward_features(x), atol=1e-5, rtol=0)
        ref_out = ref(x)
        cls_only = loc(x, return_spatial=False)
        cls_out, sp_out = loc(x, return_spatial=True)
    assert torch.allclose(ref_out, cls_only, atol=1e-5, rtol=0)
    assert torch.allclose(ref_out, cls_out, atol=1e-5, rtol=0)
    assert sp_out.shape == (1, 15, 32, 32)
    assert sum(p.numel() for p in loc.spatial_head.parameters()) == 297359
    assert torch.isfinite(sp_out).all()


def test_rasterize_boxes_and_masked_box_dice_focal_loss():
    from src.models.unified_multidataset import MaskedBoxDiceFocalLoss, rasterize_boxes_to_grid

    grid = rasterize_boxes_to_grid([(0.25, 0.25, 0.50, 0.50, 1), (0.0, 0.0, 0.001, 0.001, 5)], num_classes=15, grid_size=32)
    assert grid.shape == (15, 32, 32)
    assert float(grid[1, 8:16, 8:16].sum()) == 64.0
    assert float(grid[5].sum()) >= 1.0  # tiny valid box lights >= 1 cell
    assert float(grid[0].sum()) == 0.0
    clipped = rasterize_boxes_to_grid([(-1, 0.999, 2, 2, 0), (np.nan, 0, 1, 1, 1), (1, 1, 2, 2, 2)])
    assert clipped.sum() == clipped[0, -1].sum() == 32

    loss_fn = MaskedBoxDiceFocalLoss(gamma=2.0, dice_weight=0.5)
    # All box_mask = 0 (NIH / CheXpert) -> exact zero loss and zero gradient
    sp_logits = torch.randn(2, 15, 32, 32, requires_grad=True)
    targets = torch.zeros(2, 15, 32, 32)
    zero_mask = torch.zeros(2, 15)
    zero_loss = loss_fn(sp_logits, targets, zero_mask)
    assert float(zero_loss.item()) == 0.0
    zero_loss.backward()
    assert sp_logits.grad is not None and float(sp_logits.grad.abs().sum().item()) == 0.0

    # Mixed mask: only class 1 on sample 0 observed
    sp_logits2 = torch.randn(2, 15, 32, 32, requires_grad=True)
    targets2 = torch.zeros(2, 15, 32, 32)
    targets2[0, 1, 8:16, 8:16] = 1.0
    mask2 = torch.zeros(2, 15)
    mask2[0, 1] = 1.0
    loss2 = loss_fn(sp_logits2, targets2, mask2)
    assert torch.isfinite(loss2) and float(loss2.item()) > 0.0
    loss2.backward()
    assert float(sp_logits2.grad[0, 1].abs().sum().item()) > 0.0
    assert float(sp_logits2.grad[1].abs().sum().item()) == 0.0
    assert float(sp_logits2.grad[0, 0].abs().sum().item()) == 0.0


def test_negative_box_focal_only_fp16():
    from src.models.unified_multidataset import MaskedBoxDiceFocalLoss

    logits = torch.tensor([[[[100.0, -100.0]]]], dtype=torch.float16, requires_grad=True)
    loss = MaskedBoxDiceFocalLoss()(logits, torch.zeros_like(logits), torch.ones(1, 1))
    assert loss.dtype == torch.float32 and loss.item() == 50.0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 0, 0, 0] > 0


def test_nb16_box_guided_contracts_and_zero_leakage():
    nb_path = Path("kaggle/16_phase_b4_box_guided_localization.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    assert all(not c.get("outputs") for c in code_cells)
    source = "\n".join("".join(c["source"]) for c in code_cells)
    for token in (
        "7818e8f302d8d19e762cbd49bf2bebcdb0585f414cf056555c3d1bf041e8a765",
        "UnifiedLocalizationNet",
        "MaskedBoxDiceFocalLoss",
        "rasterize_boxes_to_grid",
        "phase_b4_loc_pairs_250.json",
        "phase_b4_spatial_maps_250.npz",
        "atomic_save_checkpoint",
        "DEADLINE_TS",
        "TRAIN_DEADLINE_TS",
    ):
        assert token in source, f"Missing token {token}"
    assert "REPO_HINT" not in source
    assert "norm_boxes[0]" not in source
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"nb16-cell-{idx}")


def test_fpn64_localization_shapes_parity_and_weighted_loss():
    from src.models.unified_multidataset import (
        MaskedBoxDiceFocalLoss,
        UnifiedChestXrayNet,
        UnifiedFPNLocalizationNet,
        UnifiedLocalizationNet,
        rasterize_boxes_to_grid,
    )

    x = torch.randn(1, 3, 512, 512)
    base = UnifiedChestXrayNet(backbone="convnext_tiny", num_classes=15, pretrained=False).eval()
    nb16 = UnifiedLocalizationNet(num_classes=15, pretrained=False).eval()
    nb16.load_classifier_state_dict(base.state_dict())

    fpn = UnifiedFPNLocalizationNet(num_classes=15, pretrained=False, fpn_dim=128).eval()
    # Must warm-start strictly from NB16 full state_dict
    fpn.load_classifier_from_state_dict(nb16.state_dict())

    with torch.no_grad():
        cls_base = base(x)
        cls_fpn, sp64 = fpn(x, return_spatial=True)

    assert cls_fpn.shape == (1, 15)
    assert sp64.shape == (1, 15, 64, 64)
    assert torch.allclose(cls_base, cls_fpn, atol=1e-5)

    # Small nodule box (~1% width/height) must occupy at least 1 active cell on 64x64
    small_mask = rasterize_boxes_to_grid([(0.40, 0.40, 0.41, 0.41, 5)], num_classes=15, grid_size=64)
    assert small_mask.shape == (15, 64, 64)
    assert small_mask[5].sum() >= 1.0

    # Zero mask => strictly zero gradient
    logits = torch.randn(2, 15, 64, 64, requires_grad=True)
    targets = torch.zeros_like(logits)
    loss_zero = MaskedBoxDiceFocalLoss(class_weights=[1.0] * 15)(logits, targets, torch.zeros(2, 15))
    assert float(loss_zero.item()) == 0.0
    loss_zero.backward()
    assert float(logits.grad.abs().sum().item()) == 0.0

    # Weighted loss emphasizes up-weighted classes
    logits2 = torch.zeros(1, 2, 8, 8, requires_grad=True)
    tgt2 = torch.zeros_like(logits2)
    tgt2[0, 0, 2:4, 2:4] = 1.0
    tgt2[0, 1, 2:4, 2:4] = 1.0
    l_unif = MaskedBoxDiceFocalLoss(class_weights=[1.0, 1.0])(logits2, tgt2, torch.ones(1, 2))
    l_w = MaskedBoxDiceFocalLoss(class_weights=[1.0, 3.0])(logits2, tgt2, torch.ones(1, 2))
    assert torch.allclose(l_unif, l_w, atol=1e-5)  # identical when targets & predictions match per-class


def test_nb17_fpn64_contracts_and_zero_leakage():
    nb_path = Path("kaggle/17_phase_b5_fpn64_localization.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    assert all(not c.get("outputs") for c in code_cells)
    source = "\n".join("".join(c["source"]) for c in code_cells)
    for token in (
        "63e41afb79c9167102f1221ac3f54adce8e4ed6bb10c18258e26fd0f90a8b7bc",
        "UnifiedFPNLocalizationNet",
        "GRID_SIZE = 64",
        "MaskedBoxDiceFocalLoss",
        "CLASS_WEIGHTS",
        "best_unified_convnext_v5_fpn64.pth",
        "phase_b5_loc_pairs_250.json",
        "phase_b5_spatial_maps_250.npz",
        "atomic_save_checkpoint",
        "DEADLINE_TS",
        "TRAIN_DEADLINE_TS",
    ):
        assert token in source, f"Missing token {token}"
    assert "REPO_HINT" not in source
    assert "phase_b4_" not in source
    assert "NB15_CX_SHA" not in source
    assert "forward_multiscale" not in source
    assert "UnifiedLocalizationNet" not in source
    assert "ckpt_ep12" not in source
    assert "v3 ep12" not in source
    assert "forward_pyramid" in source
    assert "lr=3e-4" in source
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"nb17-cell-{idx}")


def test_spatial_alpha_selection_constraints_and_fallback():
    from src.models.unified_multidataset import select_global_and_per_class_spatial_alpha

    # Construct 3 classes on 6 distinct images:
    # - Cardiomegaly (6 imgs): sharp peak at 0.85 matching [0.25, 0.25, 0.75, 0.75]
    # - Pneumothorax (6 imgs): lower peak at 0.40 matching [0.0, 0.0, 0.5, 0.5] (empty above 0.45)
    # - Rare_Box (2 imgs): below min_val_images=5 -> falls back to global alpha
    maps = np.zeros((6, 15, 8, 8), dtype=np.float32)
    pairs = []
    for i in range(6):
        img_id = f"img_{i}"
        maps[i, 1, 2:6, 2:6] = 0.85
        maps[i, 7, 0:4, 0:4] = 0.40
        pairs.append({"image_id": img_id, "class_idx": 1, "class_name": "Cardiomegaly", "gt_boxes": [[0.25, 0.25, 0.75, 0.75]]})
        pairs.append({"image_id": img_id, "class_idx": 7, "class_name": "Pneumothorax", "gt_boxes": [[0.0, 0.0, 0.5, 0.5]]})
        if i < 2:
            maps[i, 0, 1:3, 1:3] = 0.60
            pairs.append({"image_id": img_id, "class_idx": 0, "class_name": "Atelectasis", "gt_boxes": [[0.125, 0.125, 0.375, 0.375]]})

    res = select_global_and_per_class_spatial_alpha(
        pairs,
        maps,
        image_ids=[f"img_{i}" for i in range(6)],
        alphas=(0.20, 0.35, 0.50, 0.70, 0.90),
        max_empty_rate=0.10,
        min_val_images=5,
    )
    assert res["global_alpha"] == 0.20  # all 3 classes achieve IoU=1.0 at 0.20 and 0.35; tie-break picks lower alpha
    assert res["per_class"]["Cardiomegaly"]["supported"] is True
    assert res["per_class"]["Cardiomegaly"]["alpha"] == 0.20  # tie-break proximity to global_alpha
    assert res["per_class"]["Pneumothorax"]["supported"] is True
    assert res["per_class"]["Pneumothorax"]["val_empty_rate"] == 0.0
    assert res["per_class"]["Pneumothorax"]["alpha"] == 0.20
    assert res["per_class"]["Atelectasis"]["supported"] is False
    assert "val_images=2" in res["per_class"]["Atelectasis"]["fallback_reason"]
    assert res["per_class"]["Atelectasis"]["alpha"] == res["global_alpha"]

    # Boundary-hit check when optimal feasible alpha is at upper edge
    maps_hi = np.zeros((5, 15, 8, 8), dtype=np.float32)
    pairs_hi = []
    for i in range(5):
        maps_hi[i, 1, 0:8, 0:8] = 0.25
        maps_hi[i, 1, 2:6, 2:6] = 0.95
        pairs_hi.append({"image_id": f"h_{i}", "class_idx": 1, "class_name": "Cardiomegaly", "gt_boxes": [[0.25, 0.25, 0.75, 0.75]]})
    res_hi = select_global_and_per_class_spatial_alpha(
        pairs_hi,
        maps_hi,
        image_ids=[f"h_{i}" for i in range(5)],
        alphas=(0.20, 0.50, 0.90),
        max_empty_rate=0.10,
        min_val_images=5,
    )
    assert res_hi["global_alpha"] == 0.50
    assert res_hi["per_class"]["Cardiomegaly"]["boundary_hit"] is None


def test_5fold_spatial_alpha_stability_deterministic():
    from src.models.unified_multidataset import run_5fold_spatial_alpha_stability

    maps = np.zeros((10, 15, 8, 8), dtype=np.float32)
    pairs = []
    for i in range(10):
        maps[i, 1, 2:6, 2:6] = 0.80
        maps[i, 7, 0:4, 0:4] = 0.45
        pairs.append({"image_id": f"s_{i}", "class_idx": 1, "class_name": "Cardiomegaly", "gt_boxes": [[0.25, 0.25, 0.75, 0.75]]})
        pairs.append({"image_id": f"s_{i}", "class_idx": 7, "class_name": "Pneumothorax", "gt_boxes": [[0.0, 0.0, 0.5, 0.5]]})

    r1 = run_5fold_spatial_alpha_stability(pairs, maps, image_ids=[f"s_{i}" for i in range(10)], alphas=(0.25, 0.40, 0.60, 0.80), n_splits=5, seed=42)
    r2 = run_5fold_spatial_alpha_stability(pairs, maps, image_ids=[f"s_{i}" for i in range(10)], alphas=(0.25, 0.40, 0.60, 0.80), n_splits=5, seed=42)
    assert r1 == r2
    assert len(r1["global_fold_alphas"]) == 5
    assert r1["per_class"]["Pneumothorax"]["max"] <= 0.40


def test_fit_5fold_oof_platt_and_operating_points():
    from src.models.unified_multidataset import fit_5fold_oof_platt_and_operating_points

    rng = np.random.default_rng(7)
    n = 300
    cls = ("A", "B", "C")
    y = np.zeros((n, 3), dtype=np.float64)
    z = rng.normal(-2.0, 0.8, size=(n, 3))
    m = np.ones((n, 3), dtype=np.float64)
    # Class A: realistic overlap, 50 positives -> both triage and confirm feasible with confirm >= triage
    y[:50, 0] = 1.0
    z[:50, 0] = rng.normal(1.2, 1.0, size=50)
    # Class B: only 5 positives -> confirm MUST be None
    y[:5, 1] = 1.0
    z[:5, 1] = rng.normal(2.5, 0.5, size=5)
    # Class C: unobserved -> identity Platt & both None
    m[:, 2] = 0.0

    res1 = fit_5fold_oof_platt_and_operating_points(z, y, m, class_names=cls, l2_reg=0.05, n_splits=5, seed=42)
    res2 = fit_5fold_oof_platt_and_operating_points(z, y, m, class_names=cls, l2_reg=0.05, n_splits=5, seed=42)
    assert np.allclose(res1["oof_probs"], res2["oof_probs"])
    assert res1["platt_params"]["A"]["fitted"] is True and res1["platt_params"]["A"]["a"] > 0
    assert res1["triage_thresholds"]["A"] is not None
    assert res1["confirm_thresholds"]["A"] is not None
    assert res1["confirm_thresholds"]["A"] >= res1["triage_thresholds"]["A"]
    assert res1["confirm_thresholds"]["B"] is None
    assert res1["triage_thresholds"]["C"] is None and res1["confirm_thresholds"]["C"] is None
    assert res1["platt_params"]["C"]["fitted"] is False


def test_paired_image_bootstrap_localization_and_classification():
    from src.models.unified_multidataset import (
        compute_binary_ece,
        compute_paired_image_bootstrap_classification,
        compute_paired_image_bootstrap_localization,
    )

    p_a = [
        {"image_id": "i1", "class_name": "Cardiomegaly", "iou": 0.6},
        {"image_id": "i1", "class_name": "Pneumothorax", "iou": 0.1},
        {"image_id": "i2", "class_name": "Cardiomegaly", "iou": 0.7},
        {"image_id": "i2", "class_name": "Pneumothorax", "iou": 0.2},
    ]
    p_b = [
        {"image_id": "i1", "class_name": "Cardiomegaly", "iou": 0.7},
        {"image_id": "i1", "class_name": "Pneumothorax", "iou": 0.3},
        {"image_id": "i2", "class_name": "Cardiomegaly", "iou": 0.8},
        {"image_id": "i2", "class_name": "Pneumothorax", "iou": 0.4},
    ]
    loc = compute_paired_image_bootstrap_localization(
        {"a": p_a, "b": p_b}, n_boot=200, seed=42, comparisons=[("b", "a")]
    )
    assert loc["paired_deltas"]["b_minus_a"]["pair_weighted"]["ci_low"] > 0.0
    assert loc["paired_deltas"]["b_minus_a"]["macro_6"]["ci_low"] > 0.0
    assert loc["paired_deltas"]["b_minus_a"]["pair_weighted"]["valid_replicates"] == 200

    rng = np.random.default_rng(123)
    y = (rng.random((40, 2)) > 0.7).astype(np.float64)
    m = np.ones_like(y)
    p_raw = np.clip(0.35 + 0.45 * y + rng.normal(0, 0.05, size=y.shape), 0.01, 0.99)
    p_cal = np.clip(0.10 + 0.80 * y + rng.normal(0, 0.05, size=y.shape), 0.01, 0.99)
    cls_res = compute_paired_image_bootstrap_classification(y, m, p_raw, p_cal, class_names=("C0", "C1"), n_boot=200, seed=42)
    assert cls_res["delta_cal_minus_raw"]["mean_brier"]["ci_high"] < 0.0
    assert cls_res["ece_bootstrap_computed"] is True
    expected_ece = 0.5 * (compute_binary_ece(y[:, 0], p_cal[:, 0]) + compute_binary_ece(y[:, 1], p_cal[:, 1]))
    assert abs(cls_res["calibrated"]["mean_ece_point"] - expected_ece) < 1e-5


def test_nb18_calibration_contracts_and_zero_leakage():
    import typing
    import warnings
    from src.models.unified_multidataset import (
        compute_binary_ece,
        compute_paired_image_bootstrap_classification,
        compute_paired_image_bootstrap_localization,
        fit_5fold_oof_platt_and_operating_points,
        select_global_and_per_class_spatial_alpha,
    )

    # L1: Sequence annotation must resolve cleanly via typing.get_type_hints
    hints = typing.get_type_hints(select_global_and_per_class_spatial_alpha)
    assert "val_pairs" in hints

    # M4: Missing expected class initializes with unsupported fallback to global_alpha
    m_small = np.zeros((5, 15, 8, 8), dtype=np.float32)
    p_small = []
    for i in range(5):
        m_small[i, 1, 2:6, 2:6] = 0.8
        p_small.append({"image_id": f"m_{i}", "class_idx": 1, "class_name": "Cardiomegaly", "gt_boxes": [[0.25, 0.25, 0.75, 0.75]]})
    res_m = select_global_and_per_class_spatial_alpha(
        p_small, m_small, image_ids=[f"m_{i}" for i in range(5)],
        alphas=(0.30, 0.60), expected_classes=("Cardiomegaly", "Pneumothorax"),
    )
    assert res_m["per_class"]["Pneumothorax"]["supported"] is False
    assert res_m["per_class"]["Pneumothorax"]["alpha"] == res_m["global_alpha"]

    # L4: Constrained confirm >= triage branch exercised explicitly (perfectly separable class)
    rng = np.random.default_rng(7)
    y_sep = np.zeros((200, 1), dtype=np.float64)
    z_sep = rng.normal(-2.5, 0.5, size=(200, 1))
    y_sep[:40, 0] = 1.0
    z_sep[:40, 0] = rng.normal(3.0, 0.5, size=40)
    sep_res = fit_5fold_oof_platt_and_operating_points(z_sep, y_sep, np.ones_like(y_sep), class_names=("A",))
    assert sep_res["diagnostics"]["A"]["confirm"].get("constrained_to_ge_triage") is True
    assert sep_res["confirm_thresholds"]["A"] >= sep_res["triage_thresholds"]["A"]

    # L2 + M1: Sparse bootstrap emits zero "Mean of empty slice" warnings and computes exact ECE bootstrap
    p_x = [{"image_id": "i0", "class_name": "Cardiomegaly", "iou": 0.5}, {"image_id": "i1", "class_name": "Pneumothorax", "iou": 0.2}]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compute_paired_image_bootstrap_localization({"a": p_x, "b": p_x}, n_boot=50, seed=1, comparisons=[("b", "a")])
        y_sp = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        m_sp = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        p_sp = np.full_like(y_sp, 0.4)
        cls_sp = compute_paired_image_bootstrap_classification(y_sp, m_sp, p_sp, p_sp, class_names=("A", "B"), n_boot=50, seed=1)
        assert cls_sp["ece_bootstrap_computed"] is True
        exp_ece = 0.5 * (compute_binary_ece(y_sp[m_sp[:, 0] > 0, 0], p_sp[m_sp[:, 0] > 0, 0]) + compute_binary_ece(y_sp[m_sp[:, 1] > 0, 1], p_sp[m_sp[:, 1] > 0, 1]))
        assert abs(cls_sp["calibrated"]["mean_ece_point"] - exp_ece) < 1e-6
    assert not any("Mean of empty slice" in str(w.message) for w in caught)

    # Notebook contract checks (H1-H4, M2-M5, L3)
    nb_path = Path("kaggle/18_phase_b6_spatial_calibration_serving.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    assert all(not c.get("outputs") for c in code_cells)
    cell_sources = ["".join(c["source"]) for c in code_cells]
    full_source = "\n".join(cell_sources)
    for token in (
        "cac6c215431ea66898b3369004b761e681b6471d23352ef5681565e0f7b8ba98",
        "UnifiedFPNLocalizationNet",
        "encode_chexpert_row",
        'forbidden=("split", "subset")',
        "BOX_CLASS_NAMES",
        "select_global_and_per_class_spatial_alpha",
        "run_5fold_spatial_alpha_stability",
        "fit_5fold_oof_platt_and_operating_points",
        "compute_paired_image_bootstrap_localization",
        "compute_paired_image_bootstrap_classification",
        "spatial_thresholds_v5.json",
        "platt_l2_v5.json",
        "operating_thresholds_v5.json",
        "validation_selection.json",
        "phase_b6_v5_serving_bundle.zip",
        "frozen_before_holdout_evaluation",
        "torch.inference_mode()",
        "nb17_probs = nb17_maps_npz[\"spatial_probs\"]",
        "nb16_probs = nb16_maps_npz[\"spatial_probs\"]",
        "np.isfinite(y_true[:, c])",
    ):
        assert token in full_source, f"Missing token {token}"
    # Zero training / optimizer in NB18
    assert ".backward()" not in full_source
    assert "AdamW" not in full_source
    assert "optimizer" not in full_source.lower() or "zero optimizer" in full_source.lower()
    # H4: Cell 2 must not filter holdout boxes prematurely
    assert "VINDR_HOLD_BOX" not in cell_sources[1]
    # Cell 4 MUST freeze calibration artifacts without touching holdout arrays
    cell4 = cell_sources[3]
    assert "nb17_loc_pairs_all" not in cell4
    assert "nb17_spatial_maps_all" not in cell4
    assert "cls_npz" not in cell4
    assert "FROZEN_HASHES" in cell4
    # M3 + M5: Cell 5 MUST verify frozen hashes and reload JSONs before scoring
    cell5 = cell_sources[4]
    assert cell5.index("FROZEN_HASHES") < cell5.index("nb17_loc_pairs_all")
    assert "frozen_spatial" in cell5 and "frozen_platt" in cell5 and "frozen_ops" in cell5
    assert "spatial_sel" not in cell5 and "cal_vin_maj" not in cell5
    assert "len(nb17_ids) != 759" in cell5 and "len(nb17_pairs_all) != 1253" in cell5
    for idx, src in enumerate(cell_sources):
        ast.parse(src, filename=f"nb18-cell-{idx}")
