"""Frozen unified FPN-64 inference contract. No legacy TTA, masking or CAM hooks."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.models.unified_multidataset import UNIFIED_15_CLASSES, UnifiedFPNLocalizationNet

V5_ID = "unified_convnext_v5_fpn64"
V5_NAME = "Unified ConvNeXt-Tiny FPN-64"


def _verified_bytes(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def letterbox(image: np.ndarray) -> tuple[torch.Tensor, tuple[slice, slice]]:
    """Return normalized grayscale RGB and the exact unpadded window on the 512 canvas."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 512 / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (512 - nw) // 2, (512 - nh) // 2
    window = (slice(y, y + nh), slice(x, x + nw))
    canvas = np.zeros((512, 512), dtype=np.uint8)
    canvas[window] = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    pixels = canvas[:, :, None].astype(np.float32) / 255.0
    normalized = (pixels - np.float32(IMAGENET_MEAN)) / np.float32(IMAGENET_STD)
    return torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).contiguous(), window


class UnifiedServing:
    """Bind weights, calibration and geometry to the same verified generation."""

    def __init__(self, contract: dict[str, Any], device: torch.device) -> None:
        def artifact(name: str, field: str) -> dict:
            path = Path("configs/v5_serving") / name
            data = json.loads(_verified_bytes(path, contract[field]))
            if data["model_id"] != V5_ID or data["checkpoint_sha256"] != contract["checkpoint_sha256"]:
                raise ValueError("Mismatched unified model identity")
            return data

        manifest = artifact("manifest.json", "manifest_sha256")
        platt = artifact("platt_l2_v5.json", "calibration_sha256")
        ops = artifact("operating_thresholds_v5.json", "operating_thresholds_sha256")
        spatial = artifact("spatial_thresholds_v5.json", "spatial_thresholds_sha256")
        path = Path(contract["checkpoint_path"])
        if (manifest["checkpoint_name"] != path.name or manifest["img_size"] != 512
                or manifest["grid_size"] != 64 or contract["input_resolution"] != 512
                or any(tuple(d["class_order"]) != UNIFIED_15_CLASSES for d in (contract, manifest, ops, platt))
                or not ops["calibration_version"] == platt["calibration_version"] == contract["calibration_version"]):
            raise ValueError("Incompatible unified serving contract")
        self.version = platt["calibration_version"]
        params = platt["source_calibrators"]["vindr_majority"]
        self.thresholds = {
            label: {
                "triage": ops["triage_thresholds"][label],
                "confirm": ops["confirm_thresholds"][label],
                "fitted": params[label]["fitted"],
                "provenance": self.version if params[label]["fitted"] else "unfitted",
            }
            for label in UNIFIED_15_CLASSES
        }
        self.alphas = {k: v["alpha"] for k, v in spatial["nb18b_per_class"].items()}
        self.device = device
        self.a, self.b = torch.tensor(
            [[params[label][k] for label in UNIFIED_15_CLASSES] for k in ("a", "b")],
            device=device, dtype=torch.float64,
        )
        # Deserialize exactly the bytes that passed verification, even during an atomic replacement.
        weights = _verified_bytes(path, manifest["checkpoint_sha256"])
        state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
        self.model = UnifiedFPNLocalizationNet(pretrained=False)
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.to(device).eval()

    @torch.no_grad()
    def forward(self, image: np.ndarray):
        tensor, window = letterbox(image)
        logits, spatial = self.model(tensor.to(self.device), return_spatial=True)
        if logits.shape != (1, 15) or spatial.shape != (1, 15, 64, 64):
            raise ValueError("Invalid unified output shape")
        if not torch.isfinite(logits).all() or not torch.isfinite(spatial).all():
            raise ValueError("Non-finite unified output")
        probs = torch.sigmoid(self.a * logits[0] + self.b)
        return logits, probs, spatial[0], window

    def _gradcam_pp_fallback(self, image: np.ndarray, index: int) -> tuple[float, np.ndarray]:
        """Compute multi-scale ConvNeXt Grad-CAM++ (0.60*f16 + 0.40*f32) for unboxed classes."""
        tensor, window = letterbox(image)
        x = tensor.to(self.device)
        self.model.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                _, _, f32, f16 = self.model.forward_pyramid(x)
                f32.retain_grad()
                f16.retain_grad()
                pooled = self.model.classifier.pool(f16).flatten(1)
                normed = self.model.classifier.norm(pooled)
                logits = self.model.classifier.head(normed)
                prob = float(torch.sigmoid(self.a[index] * logits[0, index] + self.b[index]).detach().item())
                logits[0, index].backward()
                g16 = f16.grad
                g32 = f32.grad
                if g16 is None or g32 is None:
                    return prob, np.zeros((64, 64), dtype=np.float32)

                def _cam_pp(feat: torch.Tensor, grad: torch.Tensor) -> np.ndarray:
                    g2 = grad * grad
                    g3 = g2 * grad
                    denom = 2.0 * g2 + (feat * g3).sum(dim=(2, 3), keepdim=True)
                    denom = torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom))
                    weights = ((g2 / denom) * torch.relu(grad)).sum(dim=(2, 3), keepdim=True)
                    cam = torch.relu((weights * feat).sum(dim=1, keepdim=True))
                    arr = cam[0, 0].detach().cpu().numpy().astype(np.float32)
                    cmax = float(arr.max())
                    if cmax > 1e-8 and np.isfinite(cmax):
                        return arr / cmax
                    return np.zeros_like(arr)

                c16 = cv2.resize(_cam_pp(f16, g16), (64, 64), interpolation=cv2.INTER_LINEAR)
                c32 = cv2.resize(_cam_pp(f32, g32), (64, 64), interpolation=cv2.INTER_LINEAR)
                blend = 0.60 * c16 + 0.40 * c32
                bmax = float(blend.max())
                if bmax > 1e-8 and np.isfinite(bmax):
                    blend = blend / bmax
                else:
                    blend = np.zeros_like(blend)
                # Suppress low-energy background wash so inactive pixels stay fully transparent.
                grid = np.clip((blend - 0.20) / 0.80, 0.0, 1.0).astype(np.float32)
        finally:
            self.model.zero_grad(set_to_none=True)

        canvas = cv2.resize(grid, (512, 512), interpolation=cv2.INTER_LINEAR)
        return prob, cv2.resize(canvas[window], image.shape[1::-1], interpolation=cv2.INTER_LINEAR)

    def localize(self, image: np.ndarray, label: str) -> tuple[float, np.ndarray, np.ndarray]:
        """Use native FPN-64 for box-supervised classes and Grad-CAM++ fallback for unboxed classes."""
        index = UNIFIED_15_CLASSES.index(label)
        alpha = self.alphas.get(label)
        if alpha is None:
            prob, heat = self._gradcam_pp_fallback(image, index)
            return prob, heat, np.zeros(image.shape[:2], dtype=np.uint8)

        _, probs, spatial, window = self.forward(image)
        grid = torch.sigmoid(spatial[index]).cpu().numpy()
        mask = (grid >= alpha).astype(np.uint8)

        def restore(array: np.ndarray, interpolation: int) -> np.ndarray:
            canvas = cv2.resize(array, (512, 512), interpolation=interpolation)
            return cv2.resize(canvas[window], image.shape[1::-1], interpolation=interpolation)

        return float(probs[index]), restore(grid, cv2.INTER_LINEAR), restore(mask, cv2.INTER_NEAREST)
