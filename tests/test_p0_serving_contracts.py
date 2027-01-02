"""Serving regressions against local immutable weights and independent input transforms."""
import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from app.backend.main import app, repository, service
from app.backend.services import LungRayService, NIH_14_DISEASES
from app.backend.v5_serving import V5_ID, V5_NAME
from src.data.transforms import get_val_transforms
from src.models.unified_multidataset import UnifiedFPNLocalizationNet
from src.safety.reject_policy import SafetyPolicy


def request(method, path, **kwargs):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.request(method, path, **kwargs)
    return asyncio.run(run())


@pytest.fixture
def sample():
    y, x = np.mgrid[:317, :481]
    gray = ((x * 0.31 + y * 0.27 + 17 * np.sin(x / 21)) % 256).astype(np.uint8)
    return gray, cv2.imencode(".png", gray)[1].tobytes()


def test_registry_integrity():
    models = json.loads(Path("configs/model_registry.json").read_bytes())["models"]
    assert set(models) == {"standard", "convnext_tiny", V5_ID, "wsol", "resnet50", "ag_mtcnet", "ensemble"}
    fields = set(("model_id architecture checkpoint_path checkpoint_sha256 input_resolution "
                  "preprocessing_version class_order supported_tasks tta_policy calibration_version "
                  "calibration_sha256 operating_thresholds_sha256 ood_policy_profile localization_method "
                  "clinical_release_status").split())
    for key, entry in models.items():
        assert fields <= entry.keys() and entry["model_id"] == key
        assert entry["class_order"][:14] == NIH_14_DISEASES
        if key != "ensemble":
            checkpoint = Path(entry["checkpoint_path"])
            if checkpoint.exists() or key in ("standard", "convnext_tiny", V5_ID):
                assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == entry["checkpoint_sha256"]
        assert hashlib.sha256(Path(entry["operating_thresholds_path"]).read_bytes()).hexdigest() == entry["operating_thresholds_sha256"]
    assert models[V5_ID]["checkpoint_sha256"] == "cac6c215431ea66898b3369004b761e681b6471d23352ef5681565e0f7b8ba98"
    assert models[V5_ID]["clinical_release_status"] == "research_primary_candidate"
    assert models["standard"]["input_resolution"] == 256


def test_standard_uses_training_mask_and_resolution(sample, monkeypatch):
    gray, data = sample
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    rgb = cv2.cvtColor(gray * (mask > 0), cv2.COLOR_GRAY2RGB)
    reference = get_val_transforms(img_size=256)(image=rgb)["image"]
    seen = []
    model = service.models["standard"]
    predict = model.predict

    def capture(batch):
        seen.append(batch.cpu())
        return predict(batch)

    monkeypatch.setattr(model, "predict", capture)
    for tta in (False, True):
        service.predict(data, model_name="standard", tta_enabled=tta)
        assert seen[-1].shape == (3 if tta else 1, 3, 256, 256)
        torch.testing.assert_close(seen[-1][0], reference)


def test_v5_invalid_weights_fail_closed(tmp_path):
    broken = tmp_path / "best_unified_convnext_v5_fpn64.pth"
    broken.write_bytes(b"invalid")
    isolated = object.__new__(LungRayService)
    isolated.device = service.device
    isolated.models = {V5_ID: object()}
    isolated.model_info = {V5_ID: {}}
    isolated.registry = {V5_ID: dict(service.registry[V5_ID], checkpoint_path=str(broken))}
    assert not isolated._load_optional_v5()
    assert V5_ID not in isolated.models and V5_ID not in isolated.model_info
    with pytest.raises(ValueError, match="unavailable"):
        isolated._resolve_model_selection(V5_ID)


def test_v5_api_parity_and_native_explanation(sample):
    gray, data = sample
    folder = Path("configs/v5_serving")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    params = json.loads((folder / "platt_l2_v5.json").read_bytes())["source_calibrators"]["vindr_majority"]
    ops = json.loads((folder / "operating_thresholds_v5.json").read_bytes())
    model = UnifiedFPNLocalizationNet(pretrained=False)
    state = torch.load(Path("checkpoints") / manifest["checkpoint_name"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(service.device).eval()
    h, w = gray.shape
    nh = round(h * 512 / w)
    top = (512 - nh) // 2
    canvas = np.zeros((512, 512), np.uint8)
    canvas[top:top + nh] = cv2.resize(gray, (512, nh), interpolation=cv2.INTER_AREA)
    rgb = np.stack([canvas] * 3, axis=-1).astype(np.float32) / 255
    rgb = (rgb - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous().to(service.device)
    with torch.no_grad():
        logits, maps = model(tensor, return_spatial=True)
    assert maps.shape == (1, 15, 64, 64)
    expected = [torch.sigmoid(params[k]["a"] * z.double() + params[k]["b"]).item()
                for k, z in zip(manifest["class_order"], logits[0])]
    files = {"file": ("sample.png", data, "image/png")}
    response = request("POST", "/api/v1/predict", params={"model": V5_ID, "demo": True}, files=files)
    assert response.status_code == 200, response.text[:400]
    result = response.json()
    assert result["passes_executed"] == 1 and not result["tta_enabled"]
    assert result["calibration_version"] == ops["calibration_version"]
    assert result["head_c_covidx"] == {"available": False, "status": "RETIRED"}
    tb = result["head_b_tb_screening"]
    assert tb["fitted"] is False and tb["threshold"] is None and tb["is_positive"] is None
    study = repository.get_study(result["study_id"])
    stored = {row["pathology"]: row for row in study["predictions"]}
    assert study["calibration_version"] == ops["calibration_version"]
    assert stored["Tuberculosis"]["operating_tier"] == "UNAVAILABLE"
    assert stored["Tuberculosis"]["calibrated_prob"] is None
    assert stored["Cardiomegaly"]["raw_prob"] == pytest.approx(torch.sigmoid(logits[0, 1]).item())
    assert stored["Cardiomegaly"]["calibrated_prob"] == pytest.approx(expected[1])
    actual = [result["head_a_prediction"][k] for k in NIH_14_DISEASES] + [tb["tb_probability"]]
    error = np.max(np.abs(np.subtract(actual, expected)))
    print(f"FPN-64 max absolute error = {error:.10g}")
    assert error <= 1e-5
    for k in manifest["class_order"]:
        pair = result["operating_thresholds"][k]
        assert pair["triage"] == ops["triage_thresholds"][k]
        assert pair["confirm"] == ops["confirm_thresholds"][k]
        assert pair["fitted"] == params[k]["fitted"]
    response = request("POST", "/api/v1/explain", files=files,
                       data={"model": V5_ID, "target_head": "head_a", "target_class": "1"})
    assert response.status_code == 200, response.text[:400]
    explanation = response.json()
    assert explanation["localization_method"] == "fpn_64x64_native"
    assert explanation["spatial_alpha"] == 0.9
    assert explanation["target_probability"] == pytest.approx(expected[1], abs=1e-5)
    for key in ("heatmap_rgba_base64", "contour_rgba_base64"):
        image = Image.open(io.BytesIO(base64.b64decode(explanation[key])))
        assert (image.format, image.mode, image.size) == ("PNG", "RGBA", (w, h))
        if key.startswith("heatmap"):
            heat = cv2.resize(torch.sigmoid(maps[0, 1]).cpu().numpy(), (512, 512))
            native = cv2.resize(heat[top:top + nh], (w, h))
            np.testing.assert_allclose(np.asarray(image)[:, :, 3], np.rint(native * 255), atol=1)


def test_v5_unavailable_audit_and_unsupported_targets(sample, monkeypatch):
    monkeypatch.setattr(service, "dense_unet", None)
    result = service.explain(sample[1], "head_b", 0, model_name=V5_ID)
    assert result["audit_pass"] is result["in_lung_energy_ratio"] is None
    assert result["mask_warning"] and result["mask_source"] == "unavailable"
    assert result["spatial_alpha"] is result["target_threshold"] is result["is_target_positive"] is None
    assert result["localization_method"] == "convnext_gradcam_pp"
    assert result["cam_resolution"] == "32x32+16x16 Grad-CAM++"
    with pytest.raises(ValueError, match="retired"):
        service.explain(sample[1], "head_c", 0, model_name=V5_ID)


def test_v5_unboxed_emphysema_uses_sparse_gradcam_pp(sample):
    result = service.explain(sample[1], "head_a", 10, target_disease_name="Emphysema", model_name=V5_ID)
    assert result["localization_method"] == "convnext_gradcam_pp"
    assert result["spatial_alpha"] is None
    with Image.open(io.BytesIO(base64.b64decode(result["heatmap_rgba_base64"]))) as rgba:
        alpha = np.asarray(rgba)[:, :, 3]
        assert float((alpha == 0).mean()) >= 0.30


def test_v5_gradcam_pp_matches_shared_analytic_weights(sample, monkeypatch):
    import app.backend.v5_serving as v5_mod
    from src.explainability.grad_cam import compute_gradcam_plus_plus_core

    seen = []
    real_fn = compute_gradcam_plus_plus_core

    def spy_cam_pp(activation, first, eps=1e-8):
        seen.append((activation.shape, first.shape))
        return real_fn(activation, first, eps=eps)

    monkeypatch.setattr(v5_mod, "compute_gradcam_plus_plus_core", spy_cam_pp)
    result = service.explain(sample[1], "head_a", 10, target_disease_name="Emphysema", model_name=V5_ID)
    assert result["localization_method"] == "convnext_gradcam_pp"
    assert len(seen) == 2

    # Sanity check: spatially varying gradients differ from the old (feat * g^3).sum() bug.
    feat = torch.tensor([[[[1.0, 4.0], [2.0, 3.0]]]], dtype=torch.float32)
    grad = torch.tensor([[[[0.5, 2.0], [0.1, 1.5]]]], dtype=torch.float32)
    expected = real_fn(feat, grad)
    g2 = grad * grad
    g3 = g2 * grad
    wrong_denom = 2.0 * g2 + (feat * g3).sum(dim=(2, 3), keepdim=True)
    wrong_weights = ((g2 / wrong_denom) * torch.relu(grad)).sum(dim=(2, 3), keepdim=True)
    wrong_cam = torch.relu((wrong_weights * feat).sum(dim=1, keepdim=True))[0, 0]
    assert not torch.allclose(expected, wrong_cam)


def test_production_bypass(sample, monkeypatch):
    monkeypatch.setenv("LUNGRAY_ENV", "production")
    monkeypatch.delenv("LUNGRAY_ALLOW_SAFETY_BYPASS", raising=False)
    response = request("POST", "/api/v1/predict?failsafe_enabled=false",
                       files={"file": ("sample.png", sample[1], "image/png")})
    assert response.status_code == 403
    assert not SafetyPolicy().evaluate(0, 0, failsafe_enabled=False).is_safe
    monkeypatch.setenv("LUNGRAY_ALLOW_SAFETY_BYPASS", "1")
    assert SafetyPolicy().evaluate(0, 0, failsafe_enabled=False).decision == "ACCEPT (Bypassed)"


def test_policy_profiles_and_readiness(tmp_path):
    standard = SafetyPolicy()
    fallback = SafetyPolicy(model_id="wsol")
    unified = SafetyPolicy(model_id=V5_ID)
    assert unified.ood_policy_status == "provisional_multi_cohort_calibrated"
    assert standard.ood_policy_status == "calibrated_legacy_densenet"
    assert fallback.ood_policy_status == "uncalibrated_shared_fallback"
    assert fallback.energy_threshold == standard.energy_threshold
    config = tmp_path / "custom.json"
    config.write_text(json.dumps({"profiles": {"fixture": {"energy_score": {"threshold": 9}}}}))
    assert SafetyPolicy(str(config), model_id="fixture").energy_threshold == 9
    assert SafetyPolicy(str(config), model_id="other").energy_threshold == standard.energy_threshold
    health = request("GET", "/health").json()
    assert health["database_ready"] and health["registry_loaded"] and health["v5_available"]
    assert V5_ID in health["models_loaded"]
    models = {m["id"]: m for m in request("GET", "/api/v1/models").json()}
    assert models[V5_ID]["name"] == V5_NAME
    assert models[V5_ID]["ood_policy_profile"] == unified.ood_policy_profile
    assert models[V5_ID]["ood_policy_status"] == unified.ood_policy_status
    assert models[V5_ID]["operating_thresholds"]["Tuberculosis"]["confirm"] is None
