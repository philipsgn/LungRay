"""ConvNeXt inference export and independent evaluation integrity checks."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
import calibrate_and_eval_convnext as evaluation


class TinyStrictModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.head_a = torch.nn.Linear(2, 14)
        self.head_b = torch.nn.Linear(2, 1)
        self.head_c = torch.nn.Linear(2, 1)


def make_checkpoint(path, **overrides):
    payload = dict(model_state_dict=TinyStrictModel().state_dict(), epoch=3,
                   stage="validated", backbone_name="convnext_tiny", img_size=512,
                   optimizer_state_dict={"unused": torch.ones(100)})
    payload.update(overrides)
    torch.save(payload, path)
    return payload


@pytest.mark.parametrize("override", [{"backbone_name": "densenet121"}, {"img_size": 256},
                                     {"stage": "trained"}, {"head_norm": "none"}])
def test_export_rejects_wrong_contract_before_replacing_destination(tmp_path, monkeypatch, override):
    monkeypatch.setattr(evaluation, "MultiTaskChestXrayNet", TinyStrictModel)
    source = tmp_path / "training.pth"
    destination = tmp_path / "inference.pth"
    make_checkpoint(source, **override)
    destination.write_bytes(b"prior-good-export")
    with pytest.raises(ValueError):
        evaluation.export_inference_checkpoint(source, destination)
    assert destination.read_bytes() == b"prior-good-export"


def test_export_strict_validation_and_hash_preserve_source(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "MultiTaskChestXrayNet", TinyStrictModel)
    source, destination = tmp_path / "training.pth", tmp_path / "inference.pth"
    payload = make_checkpoint(source)
    before = source.read_bytes()
    meta = evaluation.export_inference_checkpoint(source, destination)
    result = torch.load(destination, weights_only=False)
    assert source.read_bytes() == before
    assert "optimizer_state_dict" not in result
    assert result["head_norm"] == "layernorm"
    TinyStrictModel().load_state_dict(result["model_state_dict"], strict=True)
    assert meta["source_training_checkpoint_sha256"] == hashlib.sha256(before).hexdigest()
    assert meta["checkpoint_sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()
    assert meta["size_bytes"] == destination.stat().st_size
    with pytest.raises(ValueError, match="must not overwrite"):
        evaluation.export_inference_checkpoint(source, source)
    assert source.read_bytes() == before
    payload["model_state_dict"].pop("head_c.weight")
    torch.save(payload, source)
    previous_export = destination.read_bytes()
    with pytest.raises(RuntimeError, match="Missing key"):
        evaluation.export_inference_checkpoint(source, destination)
    assert destination.read_bytes() == previous_export


def test_nonfinite_weights_cannot_be_exported(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "MultiTaskChestXrayNet", TinyStrictModel)
    source = tmp_path / "training.pth"
    payload = make_checkpoint(source)
    payload["model_state_dict"]["head_c.weight"].fill_(float("nan"))
    torch.save(payload, source)
    with pytest.raises(ValueError, match="non-finite"):
        evaluation.export_inference_checkpoint(source, tmp_path / "inference.pth")
    assert not (tmp_path / "inference.pth").exists()


@pytest.mark.parametrize("truth,probability,threshold", [
    ([0.2, 1], [0.1, .9], .5), ([0, 1], [.1], .5),
    ([], [], .5), ([0, 2], [.1, .9], .5),
    ([0, 1], [np.nan, .9], .5), ([0, 1], [-.1, .9], .5),
    ([0, 1], [.1, 1.1], .5), ([0, 1], [.1, .9], np.nan),
    ([0, 1], [.1, .9], 1.1),
])
def test_metrics_reject_invalid_inputs_instead_of_inventing_counts(truth, probability, threshold):
    with pytest.raises(ValueError):
        evaluation.compute_binary_classification_metrics(truth, probability, threshold)


def test_metrics_confusion_counts_and_undefined_auc_are_honest():
    result = evaluation.compute_binary_classification_metrics([0, 0, 1, 1], [.1, .8, .4, .9], .5)
    assert [result[k] for k in ("tp", "tn", "fp", "fn")] == [1, 1, 1, 1]
    assert result["sensitivity"] == result["specificity"] == result["f1"] == .5
    mono = evaluation.compute_binary_classification_metrics([0, 0], [.1, .2], .5)
    assert mono["auroc"] is mono["sensitivity"] is None
    assert evaluation._weighted_test_score(.8, None, .9) is None
    assert evaluation._weighted_test_score(.8, .9, 0.0) == pytest.approx(.59)


def test_mock_images_cannot_be_published_as_independent_evaluation():
    with pytest.raises(ValueError, match="unsafe"):
        evaluation._build_eval_loaders({}, batch_size=1, allow_missing=True)
    with pytest.raises(ValueError, match="unsafe"):
        evaluation.main(["--allow-missing"])


def test_tb_image_and_patient_leakage_are_rejected():
    frame = pd.DataFrame(dict(filename=["a", "b", "c"], split=["train", "val", "test"], label=[0, 1, 0]))
    evaluation._validate_tb_splits(frame)
    repeated = frame.copy()
    repeated.loc[2, "filename"] = "a"
    with pytest.raises(ValueError, match="image leakage"):
        evaluation._validate_tb_splits(repeated)
    repeated = frame.assign(patient_id=["same", "other", "same"])
    with pytest.raises(ValueError, match="patient leakage"):
        evaluation._validate_tb_splits(repeated)
    invalid = frame.astype({"label": float})
    invalid.loc[1, "label"] = .9
    with pytest.raises(ValueError, match="binary"):
        evaluation._validate_tb_splits(invalid)


def test_checkpoint_discovery_rejects_ambiguous_mounts(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "PROJECT_ROOT", tmp_path / "repo")
    mount = tmp_path / "input"
    monkeypatch.setattr(evaluation, "KAGGLE_INPUT", mount)
    for name in ("one", "two"):
        checkpoint = mount / name / "best_convnext_tiny.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(name.encode())
    with pytest.raises(RuntimeError, match="Multiple"):
        evaluation.discover_convnext_checkpoint()
    explicit = mount / "two/best_convnext_tiny.pth"
    assert evaluation.discover_convnext_checkpoint(str(explicit)) == explicit


def test_main_calibrates_only_validation_then_evaluates_test_and_exports_protocol(tmp_path, monkeypatch):
    import train_multitask_kaggle
    monkeypatch.setattr(evaluation, "MultiTaskChestXrayNet", TinyStrictModel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source = tmp_path / "training.pth"
    make_checkpoint(source)
    tokens = {f"{split}_loader_{head}": f"{split}_loader_{head}"
              for split in ("val", "test") for head in "abc"}
    monkeypatch.setattr(evaluation, "resolve_dataset_paths", lambda: {})
    monkeypatch.setattr(evaluation, "_build_eval_loaders", lambda *args, **kwargs: tokens)
    calls = []
    def collect(model, loader, head, device, *args):
        calls.append(loader)
        classes = 14 if head == "head_a" else 1
        truth = np.tile(np.array([[0.], [1.]]), (1, classes))
        return truth * .8 + .1, truth
    monkeypatch.setattr(train_multitask_kaggle, "collect_probabilities", collect)
    monkeypatch.setattr(evaluation, "collect_probabilities", collect)
    out = tmp_path / "output"
    evaluation.main(["--checkpoint", str(source), "--output-dir", str(out), "--batch-size", "1"])
    assert calls == ["val_loader_a", "val_loader_b", "val_loader_c", "test_loader_a", "test_loader_b", "test_loader_c"]
    import json
    report = json.loads((out / "convnext_tiny_independent_test_report.json").read_text())
    threshold = json.loads((out / "optimal_thresholds_convnext.json").read_text())
    assert report["independent_test"]["s_test_weighted"] == 1.0
    assert report["independent_test"]["head_a_eligible_auroc_classes"] == 14
    assert report["evaluation_protocol"] == dict(view="single_original", temperature=1.0, precision="cpu_float32",
                                                 cpu_cuda_parity_measured=False, allow_missing=False)
    assert threshold["calibration_split"] == "validation_all"
    assert report["checkpoint_sha256"] == threshold["checkpoint_sha256"]


def test_ag_convnext_gated_evaluation_requires_matching_gate_and_passes_preprocessor(tmp_path, monkeypatch):
    import hashlib
    import json
    import train_multitask_kaggle
    from src.models.dense_unet import DenseUNet

    monkeypatch.setattr(evaluation, "MultiTaskChestXrayNet", TinyStrictModel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    gate_path = tmp_path / "dense_unet_best.pth"
    gate_net = DenseUNet(pretrained=False)
    torch.save({"model_state_dict": gate_net.state_dict()}, gate_path)
    gate_sha = hashlib.sha256(gate_path.read_bytes()).hexdigest()

    source = tmp_path / "best_ag_convnext_tiny.pth"
    torch.save(
        {
            "epoch": 3,
            "stage": "validated",
            "backbone_name": "convnext_tiny",
            "img_size": 512,
            "head_norm": "layernorm",
            "best_val_score": 0.9309,
            "val_metrics": {"val_auc_a": 0.8352},
            "input_pipeline_identity": {
                "version": 1,
                "gate_sha256": gate_sha,
                "gate_input_size": 256,
                "masking": "pixel_space_dilated_soft_mask_tensor_v1",
            },
            "model_state_dict": TinyStrictModel().state_dict(),
        },
        source,
    )

    bad_gate = tmp_path / "wrong_gate.pth"
    bad_gate.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluation.discover_anatomical_gate_checkpoint(str(bad_gate), expected_sha256=gate_sha)

    tokens = {f"{split}_loader_{head}": f"{split}_loader_{head}"
              for split in ("val", "test") for head in "abc"}
    monkeypatch.setattr(evaluation, "resolve_dataset_paths", lambda: {})
    monkeypatch.setattr(evaluation, "_build_eval_loaders", lambda *args, **kwargs: tokens)

    seen_preprocessors = []
    def fake_collect(model, loader, head, device, max_batches=None, runtime_check=None, input_preprocessor=None):
        seen_preprocessors.append((loader, input_preprocessor is not None))
        classes = 14 if head == "head_a" else 1
        truth = np.tile(np.array([[0.], [1.]]), (1, classes))
        return truth * 0.8 + 0.1, truth

    monkeypatch.setattr(train_multitask_kaggle, "collect_probabilities", fake_collect)
    monkeypatch.setattr(evaluation, "collect_probabilities", fake_collect)

    out = tmp_path / "ag_eval_out"
    evaluation.main([
        "--checkpoint", str(source),
        "--run-tag", "ag_convnext_tiny",
        "--anatomical-gate-checkpoint", str(gate_path),
        "--eval-xai-lung-samples", "0",
        "--output-dir", str(out),
        "--batch-size", "1",
    ])

    assert len(seen_preprocessors) == 6
    assert all(used for _, used in seen_preprocessors)
    assert (out / "best_ag_convnext_tiny_inference.pth").is_file()
    report = json.loads((out / "ag_convnext_tiny_independent_test_report.json").read_text())
    threshold = json.loads((out / "optimal_thresholds_ag_convnext_tiny.json").read_text())
    assert report["run_tag"] == "ag_convnext_tiny"
    assert report["input_pipeline_identity"]["gate_sha256"] == gate_sha
    assert threshold["input_pipeline_identity"]["gate_sha256"] == gate_sha
