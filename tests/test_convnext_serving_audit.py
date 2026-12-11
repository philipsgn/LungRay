"""Serving contracts for checkpoint-bound calibration and optional model reloads."""
import copy
import hashlib
import io
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from app.backend.services import LungRayService, NIH_14_DISEASES
from src.safety.reject_policy import SafetyPolicy
from src.safety.report_generator import ClinicalReportGenerator


def bare_service():
    service = object.__new__(LungRayService)
    service.models = {}
    service.model_info = {}
    service.device = torch.device("cpu")
    service.serving_profile = "standard_convnext"
    service._convnext_attempted_signature = None
    service.thresholds = {"head_a_nih_14": {name: 0.91 for name in NIH_14_DISEASES}}
    service.convnext_thresholds, service.convnext_calibrated = service._load_optional_thresholds("")
    return service


def calibration(checkpoint):
    return {"backbone": "convnext_tiny", "calibration_split": "validation_all",
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "head_a_nih_14": {name: 0.37 for name in NIH_14_DISEASES},
            "head_b_tb": {"threshold": 0.07}, "head_c_covid": {"threshold": 0.58}}


@pytest.mark.parametrize("defect", ["array", "empty", "partial", "nan", "boolean", "negative", "above_one",
                                    "wrong_backbone", "test_split", "missing_hash", "wrong_hash"])
def test_bad_or_unbound_calibration_remains_complete_half_preview(tmp_path, defect):
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"verified model fixture")
    data = calibration(checkpoint)
    if defect == "array": data = []
    elif defect == "empty": data = {}
    elif defect == "partial": del data["head_a_nih_14"]["Hernia"]
    elif defect in {"nan", "boolean", "negative", "above_one"}:
        data["head_b_tb"]["threshold"] = {"nan": math.nan, "boolean": True, "negative": -0.1, "above_one": 1.1}[defect]
    elif defect == "wrong_backbone": data["backbone"] = "densenet121"
    elif defect == "test_split": data["calibration_split"] = "test"
    elif defect == "missing_hash": del data["checkpoint_sha256"]
    elif defect == "wrong_hash": data["checkpoint_sha256"] = "0" * 64
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result, calibrated = bare_service()._load_optional_thresholds(str(path), str(checkpoint))
    assert calibrated is False
    assert set(result["head_a_nih_14"].values()) == {0.5}
    assert result["head_b_tb"]["threshold"] == result["head_c_covid"]["threshold"] == 0.5


def test_valid_thresholds_require_exact_file_not_just_same_architecture(tmp_path):
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"weights A")
    data = calibration(checkpoint)
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    service = bare_service()
    assert service._load_optional_thresholds(str(path), str(checkpoint)) == (data, True)
    checkpoint.write_bytes(b"weights B")
    assert service._load_optional_thresholds(str(path), str(checkpoint))[1] is False
    assert service._load_optional_thresholds(str(path))[1] is False


def test_reload_handles_new_thresholds_disable_and_bad_candidate_without_reloading_loop(tmp_path, monkeypatch):
    service = bare_service()
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"candidate A")
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(calibration(checkpoint)), encoding="utf-8")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("CONVNEXT_THRESHOLDS_PATH", str(path))
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    loads = []
    def load(*args, **kwargs):
        loads.append(True)
        return SimpleNamespace(_checkpoint_meta={"val_metrics": {"val_auc_c": math.nan}})
    monkeypatch.setattr(service, "_instantiate_and_load", load)
    original_standard = copy.deepcopy(service.thresholds)
    assert service.check_and_reload_checkpoints()["reloaded"] == ["convnext_tiny"]
    assert service.convnext_calibrated is True
    assert "head_c_validation_auc" not in service.model_info["convnext_tiny"]["metrics"]
    assert service.get_model("convnext") is service.models["convnext_tiny"]
    assert not service.check_and_reload_checkpoints()["reloaded"] and len(loads) == 1
    data = calibration(checkpoint)
    data["head_c_covid"]["threshold"] = 0.65123
    path.write_text(json.dumps(data), encoding="utf-8")
    assert service.check_and_reload_checkpoints()["reloaded"] == ["convnext_tiny"]
    assert service.convnext_thresholds["head_c_covid"]["threshold"] == 0.65123
    assert service.thresholds == original_standard
    previous = service.models["convnext_tiny"]
    checkpoint.write_bytes(b"invalid replacement candidate")
    monkeypatch.setattr(service, "_instantiate_and_load", lambda *a, **kw: (_ for _ in ()).throw(ValueError("corrupt")))
    assert not service.check_and_reload_checkpoints()["reloaded"]
    assert service.models["convnext_tiny"] is previous
    assert service.convnext_thresholds["head_c_covid"]["threshold"] == 0.65123
    monkeypatch.setattr(service, "_instantiate_and_load", lambda *a, **kw: pytest.fail("unchanged invalid file must not retry each prediction"))
    assert not service.check_and_reload_checkpoints()["reloaded"]
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "0")
    service.check_and_reload_checkpoints()
    assert "convnext_tiny" not in service.models and "convnext_tiny" not in service.model_info
    with pytest.raises(ValueError, match="unavailable"):
        service.get_model("convnext")


def test_standard_profile_never_discovers_convnext(monkeypatch):
    service = bare_service()
    service.serving_profile = "standard"
    service.models = {"standard": object()}
    monkeypatch.setattr(service, "_load_optional_convnext", lambda: pytest.fail("Standard-only must remain isolated"))
    assert service.check_and_reload_checkpoints()["active_models"] == ["standard"]


def test_atomic_publisher_race_cannot_bind_new_calibration_to_old_weights(tmp_path, monkeypatch):
    service = bare_service()
    previous_model = object()
    service.models["convnext_tiny"] = previous_model
    service.model_info["convnext_tiny"] = {"name": "Prior generation"}
    service.convnext_calibrated = True
    previous_thresholds = service.convnext_thresholds
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"candidate A")
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(calibration(checkpoint)), encoding="utf-8")
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("CONVNEXT_THRESHOLDS_PATH", str(path))
    def load_old_while_publisher_replaces_files(*args, **kwargs):
        old_checkpoint_stat, old_config_stat = checkpoint.stat(), path.stat()
        replacement = tmp_path / "next-model.pth"
        replacement.write_bytes(b"candidate B")  # Same length, preserved timestamp, new inode.
        os.utime(replacement, ns=(old_checkpoint_stat.st_atime_ns, old_checkpoint_stat.st_mtime_ns))
        os.replace(replacement, checkpoint)
        new_config = calibration(checkpoint)
        new_config["head_c_covid"]["threshold"] = 0.71
        path.write_text(json.dumps(new_config), encoding="utf-8")
        os.utime(path, ns=(old_config_stat.st_atime_ns, old_config_stat.st_mtime_ns))
        return SimpleNamespace(_checkpoint_meta={})
    monkeypatch.setattr(service, "_instantiate_and_load", load_old_while_publisher_replaces_files)
    assert not service.check_and_reload_checkpoints()["reloaded"]
    assert service.models["convnext_tiny"] is previous_model
    assert service.convnext_thresholds is previous_thresholds and service.convnext_calibrated
    new_model = SimpleNamespace(_checkpoint_meta={})
    monkeypatch.setattr(service, "_instantiate_and_load", lambda *a, **kw: new_model)
    assert service.check_and_reload_checkpoints()["reloaded"] == ["convnext_tiny"]
    assert service.models["convnext_tiny"] is new_model
    assert service.convnext_thresholds["head_c_covid"]["threshold"] == 0.71


@pytest.mark.parametrize("defect", ["architecture", "resolution", "head_norm", "head_c", "nonfinite"])
def test_invalid_checkpoint_contract_is_rejected_before_allocating_model(tmp_path, monkeypatch, defect):
    import app.backend.services as serving
    payload = {"backbone_name": "convnext_tiny", "img_size": 512, "head_norm": "layernorm",
               "model_state_dict": {"head_c.weight": torch.ones(1, 768)}}
    if defect == "architecture": payload["backbone_name"] = "convnext_small"
    elif defect == "resolution": payload["img_size"] = 256
    elif defect == "head_norm": payload["head_norm"] = "none"
    elif defect == "head_c": payload["model_state_dict"]["head_c.weight"] = torch.ones(3, 768)
    else: payload["model_state_dict"]["head_c.weight"][0, 0] = math.nan
    checkpoint = tmp_path / "invalid.pth"
    torch.save(payload, checkpoint)
    monkeypatch.setattr(serving, "MultiTaskChestXrayNet", lambda **kwargs: pytest.fail("invalid payload must not allocate a new network"))
    service = bare_service()
    service.img_size = 512
    with pytest.raises(ValueError, match="ConvNeXt"):
        service._instantiate_and_load(str(checkpoint), backbone_name="convnext_tiny", strict=True)


def test_convnext_predictions_use_calibrated_single_view_raw_scores_even_with_tta_requested(monkeypatch):
    service = bare_service()
    probabilities = {"head_a": torch.full((1, 14), 0.36), "head_b": torch.tensor([[0.06]]), "head_c": torch.tensor([[0.59]])}
    class Model:
        def __call__(self, images): return {key: torch.logit(value) for key, value in probabilities.items()}
        def predict(self, images): return probabilities
    service.models = {"convnext_tiny": Model()}
    service.model_info = {"convnext_tiny": {"name": "ConvNeXt"}}
    service.safety_policy = SafetyPolicy()
    service.report_generator = ClinicalReportGenerator()
    service.convnext_thresholds = {"head_a_nih_14": {name: 0.37 for name in NIH_14_DISEASES},
                                   "head_b_tb": {"threshold": 0.07}, "head_c_covid": {"threshold": 0.58}}
    monkeypatch.setattr(service, "check_and_reload_checkpoints", lambda: {})
    seen = []
    def preprocess(data, **kwargs):
        seen.append(kwargs)
        return torch.ones(1, 3, 8, 8)
    monkeypatch.setattr(service, "preprocess", preprocess)
    monkeypatch.setattr(service, "preprocess_tta", lambda *a, **kw: pytest.fail("Calibration used no TTA"))
    image = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1)))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    result = service.predict(buffer.getvalue(), model_name="convnext", tta_enabled=True, failsafe_enabled=False)
    assert result["head_a_prediction"]["Atelectasis"] == pytest.approx(0.36)
    assert result["head_b_tb_screening"]["tb_probability"] == pytest.approx(0.06)
    assert result["head_b_tb_screening"]["is_positive"] is False
    assert result["head_c_covidx"]["covid_probability"] == pytest.approx(0.59)
    assert result["head_c_covidx"]["model_is_positive"] is True
    assert result["calibration_temperature"] == 1 and result["passes_executed"] == 1 and result["tta_enabled"] is False
    assert seen == [{"ag_mtcnet": False, "bypass_gate": True}]
    with pytest.raises(ValueError, match="unavailable"):
        service._resolve_model_selection("convnext_ensemble")


def test_convnext_preprocess_bypasses_global_anatomical_gate(monkeypatch):
    service = bare_service()
    service.device = torch.device("cpu")
    service.transform = lambda **kwargs: {"image": torch.tensor(np.asarray(kwargs["image"]).copy()).permute(2, 0, 1)}
    monkeypatch.setattr(service, "_decode_uploaded_image", lambda data: Image.new("RGB", (8, 8), (128, 128, 128)))
    monkeypatch.setattr(service, "_anatomical_gate", lambda *a, **kw: pytest.fail("ConvNeXt was trained on ungated radiographs"))
    assert service.preprocess(b"fixture", bypass_gate=True).shape == (1, 3, 8, 8)


def test_ag_convnext_requires_verified_dense_unet_and_applies_tensor_gate(tmp_path, monkeypatch):
    from src.models.dense_unet import DenseUNet, FrozenAnatomicalGatePreprocessor

    gate_ckpt = tmp_path / "dense_unet_best.pth"
    gate_model = DenseUNet(pretrained=False)
    torch.save({"model_state_dict": gate_model.state_dict(), "img_size": 256}, gate_ckpt)
    gate_sha = hashlib.sha256(gate_ckpt.read_bytes()).hexdigest()

    conv_ckpt = tmp_path / "best_ag_convnext_tiny.pth"
    conv_ckpt.write_bytes(b"ag-convnext-fixture")
    identity = {
        "version": 1,
        "gate_sha256": gate_sha,
        "gate_input_size": 256,
        "masking": "pixel_space_dilated_soft_mask_tensor_v1",
    }
    cal = calibration(conv_ckpt)
    cal["input_pipeline_identity"] = identity
    thresh_path = tmp_path / "thresholds_ag.json"
    thresh_path.write_text(json.dumps(cal), encoding="utf-8")

    service = bare_service()
    service.dense_unet = None
    service._dense_unet_sha256 = None
    service.convnext_gate_preprocessor = None
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT", str(conv_ckpt))
    monkeypatch.setenv("CONVNEXT_THRESHOLDS_PATH", str(thresh_path))
    monkeypatch.setenv("DENSE_UNET_CHECKPOINT", str(gate_ckpt))
    monkeypatch.setattr(
        service,
        "_instantiate_and_load",
        lambda *a, **kw: SimpleNamespace(_checkpoint_meta={"epoch": 3, "input_pipeline_identity": identity}),
    )

    assert service.check_and_reload_checkpoints()["reloaded"] == ["convnext_tiny"]
    assert service.model_info["convnext_tiny"]["name"] == "AG-ConvNeXt-Tiny 512"
    assert isinstance(service.convnext_gate_preprocessor, FrozenAnatomicalGatePreprocessor)
    assert service.get_model("ag_convnext_tiny") is service.models["convnext_tiny"]

    # Wrong gate hash must reject reload and keep prior generation
    bad_gate = tmp_path / "wrong_gate.pth"
    bad_gate.write_bytes(b"wrong")
    monkeypatch.setenv("DENSE_UNET_CHECKPOINT", str(bad_gate))
    service._convnext_attempted_signature = None
    assert not service.check_and_reload_checkpoints()["reloaded"]


@pytest.mark.parametrize("field,value", [("version", 2), ("version", True), ("gate_input_size", 0), ("gate_input_size", 512), ("gate_input_size", True)])
def test_ag_unknown_pipeline_contract_fails_before_loading_gate(tmp_path, monkeypatch, field, value):
    service = bare_service()
    checkpoint = tmp_path / "classifier.pth"; checkpoint.write_bytes(b"classifier")
    identity = dict(version=1, gate_sha256="0" * 64, gate_input_size=256, masking="pixel_space_dilated_soft_mask_tensor_v1")
    identity[field] = value
    cfg = calibration(checkpoint); cfg["input_pipeline_identity"] = identity
    threshold = tmp_path / "threshold.json"; threshold.write_text(json.dumps(cfg))
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("CONVNEXT_THRESHOLDS_PATH", str(threshold))
    monkeypatch.setattr(service, "_instantiate_and_load", lambda *a, **kw: SimpleNamespace(_checkpoint_meta={"input_pipeline_identity": identity}))
    monkeypatch.setattr(service, "_ensure_dense_unet_for_convnext", lambda **kw: pytest.fail("invalid contract must not load gate"))
    assert not service._load_optional_convnext()
    assert "convnext_tiny" not in service.models


def test_ag_missing_gate_is_retried_when_only_gate_file_changes(tmp_path, monkeypatch):
    service = bare_service()
    checkpoint = tmp_path / "classifier.pth"; checkpoint.write_bytes(b"classifier")
    gate = tmp_path / "dense_unet_best.pth"
    identity = dict(version=1, gate_sha256=hashlib.sha256(b"gate").hexdigest(), gate_input_size=256, masking="pixel_space_dilated_soft_mask_tensor_v1")
    cfg = calibration(checkpoint); cfg["input_pipeline_identity"] = identity
    threshold = tmp_path / "threshold.json"; threshold.write_text(json.dumps(cfg))
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT", str(checkpoint)); monkeypatch.setenv("CONVNEXT_THRESHOLDS_PATH", str(threshold))
    monkeypatch.setenv("DENSE_UNET_CHECKPOINT", str(gate))
    model = SimpleNamespace(_checkpoint_meta={"input_pipeline_identity": identity})
    monkeypatch.setattr(service, "_instantiate_and_load", lambda *a, **kw: model)
    calls = []
    def load_gate(**kwargs):
        calls.append(True)
        if not gate.exists():
            raise FileNotFoundError(gate)
        return SimpleNamespace(gate_model=object(), checkpoint_sha256=identity["gate_sha256"])
    monkeypatch.setattr(service, "_ensure_dense_unet_for_convnext", load_gate)
    assert not service._load_optional_convnext()
    assert not service._load_optional_convnext() and len(calls) == 1
    gate.write_bytes(b"gate")
    assert service._load_optional_convnext() and len(calls) == 2
    assert service.models["convnext_tiny"] is model


def test_ag_concurrent_gate_publication_does_not_mutate_prior_audit_generation(tmp_path, monkeypatch):
    service = bare_service()
    checkpoint = tmp_path / "classifier.pth"; checkpoint.write_bytes(b"classifier")
    gate = tmp_path / "dense_unet_best.pth"; gate.write_bytes(b"gate A")
    identity = dict(version=1, gate_sha256=hashlib.sha256(b"gate A").hexdigest(), gate_input_size=256, masking="pixel_space_dilated_soft_mask_tensor_v1")
    cfg = calibration(checkpoint); cfg["input_pipeline_identity"] = identity
    threshold = tmp_path / "threshold.json"; threshold.write_text(json.dumps(cfg))
    for name, value in [("HF_CONVNEXT_ENABLED", "1"), ("CONVNEXT_CHECKPOINT", str(checkpoint)), ("CONVNEXT_THRESHOLDS_PATH", str(threshold)), ("DENSE_UNET_CHECKPOINT", str(gate))]:
        monkeypatch.setenv(name, value)
    old_gate, old_segmenter, old_engine = object(), object(), object()
    service.dense_unet, service.segmenter, service.audit_engine = old_gate, old_segmenter, old_engine
    monkeypatch.setattr(service, "_instantiate_and_load", lambda *a, **kw: SimpleNamespace(_checkpoint_meta={"input_pipeline_identity": identity}))
    def candidate(**kwargs):
        replacement = tmp_path / "next.pth"; replacement.write_bytes(b"gate B"); os.replace(replacement, gate)
        return SimpleNamespace(gate_model=object(), checkpoint_sha256=identity["gate_sha256"])
    monkeypatch.setattr(service, "_ensure_dense_unet_for_convnext", candidate)
    assert not service._load_optional_convnext()
    assert service.dense_unet is old_gate and service.segmenter is old_segmenter and service.audit_engine is old_engine


@pytest.mark.parametrize("ratio", [float("nan"), float("inf"), -0.1, 1.1, None, 0.23, 0.79, 0.8])
def test_ag_head_c_guard_fails_closed_for_invalid_or_low_energy(monkeypatch, ratio):
    service = bare_service()
    class Model:
        def __call__(self, images):
            return {"head_a": torch.full((1,14), 2.0), "head_b": torch.zeros(1,1), "head_c": torch.full((1,1), 2.0)}
        def predict(self, images): return {k:torch.sigmoid(v) for k,v in self(images).items()}
    service.models = {"convnext_tiny": Model()}; service.model_info = {"convnext_tiny": {"name": "AG-ConvNeXt-Tiny 512"}}
    service.convnext_gate_preprocessor = lambda x: x
    service.safety_policy = SafetyPolicy(); service.report_generator = ClinicalReportGenerator()
    monkeypatch.setattr(service, "check_and_reload_checkpoints", lambda: {})
    monkeypatch.setattr(service, "preprocess", lambda *a, **kw: torch.ones(1,3,8,8))
    monkeypatch.setattr(service, "_audit_ag_covid_focus", lambda *a: ratio)
    image = Image.fromarray(np.tile(np.arange(64,dtype=np.uint8)*4,(64,1)))
    buffer = io.BytesIO(); image.save(buffer, format="PNG")
    result = service.predict(buffer.getvalue(), model_name="convnext_tiny", failsafe_enabled=False)
    head = result["head_c_covidx"]
    assert head["model_is_positive"] and head["status"] == "EXPLORATORY"
    assert head["clinical_suspicion"] is (ratio == 0.8)
    assert bool(head["guardrail_reasons"]) is (ratio != 0.8)
    json.dumps(result, allow_nan=False)


def test_ag_audit_uses_multiscale_cam_and_letterboxed_raw_mask(monkeypatch):
    import app.backend.services as serving
    from src.explainability.shortcut_audit import ShortcutAuditEngine
    service = bare_service(); model = object()
    service.models = {"convnext_tiny": model}; service.dense_unet = object()
    raw = torch.arange(3*8*8,dtype=torch.float32).reshape(3,8,8)
    gated = torch.ones(1,3,8,8) * -2
    service.transform = lambda **kw: {"image": raw}
    mask = torch.zeros(1,1,8,8); mask[:,:,2:6,2:6] = 1
    seen = []
    def predict_masks(x):
        assert torch.equal(x,raw.unsqueeze(0))
        return mask
    service.convnext_gate_preprocessor = SimpleNamespace(predict_masks=predict_masks)
    service.audit_engine = ShortcutAuditEngine()
    class Explainer:
        def __init__(self, actual): assert actual is model
        def generate(self,x,**kw):
            assert torch.equal(x,gated) and kw["fusion_weights"] == (0.4,0.6)
            return np.ones((8,8))
        def remove_hooks(self): seen.append("removed")
    monkeypatch.setattr(serving,"MultiScaleGradCAMPlusPlus",Explainer)
    monkeypatch.setattr(serving,"GradCAMExplainer",lambda *a: pytest.fail("not single-scale"))
    assert service._audit_ag_covid_focus(model,gated,np.zeros((4,8,3),np.uint8)) == .25
    assert seen == ["removed"]
    mask.fill_(1)
    with pytest.raises(ValueError,match="degenerate"):
        service._audit_ag_covid_focus(model,gated,np.zeros((4,8,3),np.uint8))


def test_anatomical_tensor_preprocessor_is_shared_and_retains_pixel_contract():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kaggle"))
    import train_multitask_kaggle as train
    from src.models.dense_unet import FrozenAnatomicalGatePreprocessor,apply_dilated_soft_mask_tensor
    assert train.FrozenAnatomicalGatePreprocessor is FrozenAnatomicalGatePreprocessor
    class Gate(torch.nn.Module):
        def __init__(self): super().__init__(); self.weight = torch.nn.Parameter(torch.ones(1))
        def predict_mask_batch(self,x,**kw):
            mask=torch.zeros_like(x[:,:1]);mask[:,:,40:210,30:110]=1;mask[:,:,40:210,146:226]=1
            assert not self.training and not torch.is_grad_enabled()
            return mask
    gate = FrozenAnatomicalGatePreprocessor(Gate())
    pixels=torch.full((1,3,512,512),.8)
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1);std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    normalized=(pixels-mean)/std
    mask=gate.predict_masks(normalized)
    expected=(apply_dilated_soft_mask_tensor(pixels,mask)-mean)/std
    assert torch.allclose(gate(normalized),expected,atol=1e-6)
    assert all(not p.requires_grad for p in gate.gate_model.parameters())
