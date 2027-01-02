"""Exercise a real startup and real CAM with only the dated Standard checkpoint."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile", ["auto", "standard"])
def test_single_checkpoint_startup_predict_explain_and_cors(tmp_path, profile):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "configs").mkdir()
    shutil.copy2(ROOT / "checkpoints/best_model_20_11.pth", tmp_path / "checkpoints")
    for name in ("optimal_thresholds_20_11.json", "ood_thresholds.json"):
        shutil.copy2(ROOT / "configs" / name, tmp_path / "configs")
    code = r'''
import asyncio, base64, io, sys
import numpy as np
from PIL import Image
import httpx
# Same Windows sandbox event-loop workaround as the existing API suite.
if sys.platform == "win32":
    import asyncio.proactor_events, asyncio.windows_events
    class DummySocket:
        def setblocking(self, *args): pass
        def send(self, *args): return 0
        def recv(self, *args): return b""
        def close(self): pass
        def fileno(self): return -1
    def make_pipe(self):
        self._ssock = DummySocket(); self._csock = DummySocket(); self._internal_fds = 0
    _orig_select = asyncio.windows_events.IocpProactor.select
    asyncio.proactor_events.BaseProactorEventLoop._make_self_pipe = make_pipe
    asyncio.proactor_events.BaseProactorEventLoop._loop_self_reading = lambda self, *args: None
    asyncio.windows_events.IocpProactor.select = lambda self, timeout=None: _orig_select(self, 0.01 if timeout is None else min(timeout, 0.01))
from app.backend.main import app, service
assert set(service.models) == {"standard"}
assert service.dense_unet is None
async def run():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/health")).status_code == 200
        models = (await client.get("/api/v1/models")).json()
        assert [model["id"] for model in models] == ["standard"]
        cors = await client.options("/api/v1/predict", headers={"Origin": "https://pacs-test.vercel.app", "Access-Control-Request-Method": "POST"})
        assert cors.status_code == 200 and cors.headers["access-control-allow-origin"] == "*"
        image = np.tile(np.linspace(0,255,512,dtype=np.uint8), (512,1))
        stream = io.BytesIO(); Image.fromarray(image).convert("RGB").save(stream, format="PNG")
        files = {"file": ("cxr.png", stream.getvalue(), "image/png")}
        prediction = await client.post("/api/v1/predict?tta_enabled=false", files=files)
        assert prediction.status_code == 200, prediction.text
        pdata = prediction.json()
        assert len(pdata["head_a_prediction"]) == 14
        explain_files = {"file": ("sanitized.png", base64.b64decode(pdata["sanitized_image_base64"]), "image/png")}
        explain_data = {"model": "standard", "target_head": "head_a", "target_class": "2", "privacy_receipt": pdata["privacy_receipt"]}
        if pdata.get("study_id"):
            explain_data["study_id"] = str(pdata["study_id"])
        explanation = await client.post("/api/v1/explain", files=explain_files, data=explain_data)
        assert explanation.status_code == 200, explanation.text
        output = explanation.json()
        assert output["heatmap_rgba_base64"] and output["contour_rgba_base64"]
        assert output["mask_source"] in {"morphology", "morphology_fallback"}
        assert output["mask_warning"] and output["audit_pass"] is None
        missing = await client.post("/api/v1/predict?model=ag_mtcnet", files=files)
        assert missing.status_code == 422
asyncio.run(run())
print("SINGLE_CHECKPOINT_OK")
'''
    environment = dict(os.environ, PYTHONPATH=str(ROOT), LUNGRAY_SERVING_PROFILE=profile, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    environment.pop("CHECKPOINT_PATH", None)
    environment.pop("AG_MTCNET_CHECKPOINT", None)
    environment.pop("DENSE_UNET_CHECKPOINT", None)
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment,
                            text=True, capture_output=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SINGLE_CHECKPOINT_OK" in result.stdout


def test_standard_convnext_dual_serving_predict_explain(tmp_path):
    import torch
    from src.models.multi_task_net import MultiTaskChestXrayNet

    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "configs").mkdir()
    shutil.copy2(ROOT / "checkpoints/best_model_20_11.pth", tmp_path / "checkpoints")
    for name in ("optimal_thresholds_20_11.json", "ood_thresholds.json"):
        shutil.copy2(ROOT / "configs" / name, tmp_path / "configs")

    convnext = MultiTaskChestXrayNet(backbone_name="convnext_tiny", pretrained=False, img_size=512, num_classes_c=1)
    torch.save(
        {
            "epoch": 3,
            "stage": "validated",
            "backbone_name": "convnext_tiny",
            "img_size": 512,
            "best_val_score": 0.925,
            "val_metrics": {"val_auc_a": 0.8235, "val_auc_b": 1.0, "val_auc_c": 0.9864},
            "model_state_dict": convnext.state_dict(),
        },
        tmp_path / "checkpoints/best_convnext_tiny.pth",
    )

    code = r'''
import asyncio, base64, io, sys
import numpy as np
from PIL import Image
import httpx
if sys.platform == "win32":
    import asyncio.proactor_events, asyncio.windows_events
    class DummySocket:
        def setblocking(self, *args): pass
        def send(self, *args): return 0
        def recv(self, *args): return b""
        def close(self): pass
        def fileno(self): return -1
    def make_pipe(self):
        self._ssock = DummySocket(); self._csock = DummySocket(); self._internal_fds = 0
    _orig_select = asyncio.windows_events.IocpProactor.select
    asyncio.proactor_events.BaseProactorEventLoop._make_self_pipe = make_pipe
    asyncio.proactor_events.BaseProactorEventLoop._loop_self_reading = lambda self, *args: None
    asyncio.windows_events.IocpProactor.select = lambda self, timeout=None: _orig_select(self, 0.01 if timeout is None else min(timeout, 0.01))
from app.backend.main import app, service
assert set(service.models) == {"standard", "convnext_tiny"}
async def run():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        models = (await client.get("/api/v1/models")).json()
        assert [m["id"] for m in models] == ["standard", "convnext_tiny"]
        conv_info = next(m for m in models if m["id"] == "convnext_tiny")
        assert conv_info["metrics"]["calibration_status"] == "uncalibrated_fallback_0.50"
        image = np.tile(np.linspace(0, 255, 512, dtype=np.uint8), (512, 1))
        stream = io.BytesIO(); Image.fromarray(image).convert("RGB").save(stream, format="PNG")
        files = {"file": ("cxr.png", stream.getvalue(), "image/png")}
        pred = await client.post("/api/v1/predict?model=convnext_tiny&tta_enabled=true", files=files)
        assert pred.status_code == 200, pred.text
        pdata = pred.json()
        assert pdata["active_model"] == "convnext_tiny"
        assert len(pdata["head_a_prediction"]) == 14
        assert pdata["head_a_thresholds"]["Atelectasis"] == 0.5
        assert pdata["calibration_temperature"] == 1.0
        assert pdata["passes_executed"] == 1 and pdata["tta_enabled"] is False
        explain_files = {"file": ("sanitized.png", base64.b64decode(pdata["sanitized_image_base64"]), "image/png")}
        explain_data = {"model": "convnext_tiny", "target_head": "head_a", "target_class": "2", "privacy_receipt": pdata["privacy_receipt"]}
        if pdata.get("study_id"):
            explain_data["study_id"] = str(pdata["study_id"])
        exp = await client.post("/api/v1/explain", files=explain_files, data=explain_data)
        assert exp.status_code == 200, exp.text
        edata = exp.json()
        assert edata["active_model"] == "convnext_tiny"
        assert edata["cam_resolution"] == "32x32 fused (stage3+stage4)"
        assert edata["heatmap_rgba_base64"]
        # ExplainResponse intentionally rounds probability to four decimals.
        assert abs(edata["target_probability"] - pdata["head_a_prediction"]["Effusion"]) <= 0.000051
asyncio.run(run())
print("DUAL_CONVNEXT_OK")
'''
    environment = dict(os.environ, PYTHONPATH=str(ROOT), LUNGRAY_SERVING_PROFILE="standard_convnext", HF_CONVNEXT_ENABLED="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    environment.pop("CHECKPOINT_PATH", None)
    environment.pop("CONVNEXT_CHECKPOINT", None)
    environment.pop("CONVNEXT_THRESHOLDS_PATH", None)
    environment.pop("DENSE_UNET_CHECKPOINT", None)
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment,
                            text=True, capture_output=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DUAL_CONVNEXT_OK" in result.stdout
