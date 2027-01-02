"""Core inference/explanation/audit service for the LungRay FastAPI backend."""
from __future__ import annotations

import base64
import io
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import (
        apply_modality_lut,
        apply_voi_lut,
        convert_color_space,
    )
except ImportError:
    pydicom = None
    apply_modality_lut = None
    apply_voi_lut = None
    convert_color_space = None

from app.backend.v5_serving import UnifiedServing, V5_ID, V5_NAME
from src.data.transforms import apply_20_11_morphology_mask, evaluation_three_views, get_val_transforms
from src.explainability import (
    GradCAMExplainer,
    LungSegmenter,
    MultiScaleGradCAMPlusPlus,
    ShortcutAuditEngine,
    extract_adaptive_contour,
    render_contour_overlay,
)
from src.models.dense_unet import DenseUNet, FrozenAnatomicalGatePreprocessor
from src.models.multi_task_net import MultiTaskChestXrayNet
from src.safety.ood_scores import compute_sigmoid_energy, compute_shannon_entropy
from src.safety.reject_policy import SafetyPolicy
from src.safety.report_generator import ClinicalReportGenerator

logger = logging.getLogger(__name__)

NIH_14_DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]


class LungRayService:
    """Singleton inference service wrapping the multi-task model and XAI utilities."""

    _instance: "LungRayService | None" = None

    def __new__(cls) -> "LungRayService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False  # type: ignore[attr-defined]
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.serving_profile = os.getenv("LUNGRAY_SERVING_PROFILE", "auto").strip().lower()
        if self.serving_profile not in {"auto", "standard", "standard_convnext"}:
            raise ValueError("Unsupported LUNGRAY_SERVING_PROFILE")
        self.device = self._resolve_device()
        self.version = "v7.0"
        self.img_size = 512
        self.thresholds = self._load_thresholds("configs/optimal_thresholds_20_11.json")
        self.ag_thresholds = self._load_thresholds("configs/ag_mtcnet_thresholds.json") if self.serving_profile != "standard" else {}
        self.convnext_thresholds, self.convnext_calibrated = self._load_optional_thresholds("")
        self._convnext_attempted_signature = None
        self.dense_unet: DenseUNet | None = None
        self._dense_unet_sha256: str | None = None
        self.convnext_gate_preprocessor: FrozenAnatomicalGatePreprocessor | None = None
        self.models: dict[str, torch.nn.Module] = {}
        self.registry = self._load_registry()
        self.v5: UnifiedServing | None = None
        self.standard_transform = get_val_transforms(img_size=256)
        self.model_info: dict[str, dict[str, Any]] = {}
        self._load_hybrid_models()
        self.model = self.models.get("standard") or next(iter(self.models.values()))
        self.transform = get_val_transforms(img_size=self.img_size)
        self.ag_transform = get_val_transforms(img_size=512)
        if self.dense_unet is None:
            self.dense_unet = self._load_dense_unet()
        if self.dense_unet is not None:
            self.segmenter = LungSegmenter(dense_unet=self.dense_unet)
        else:
            self.segmenter = LungSegmenter()
        self.anatomical_gate_enabled = bool(
            self.dense_unet is not None
            and os.getenv("LUNGRAY_ANATOMICAL_GATE", "0") == "1"
        )
        self.audit_engine = ShortcutAuditEngine(self.segmenter)
        self.policies = {
            key: SafetyPolicy(ood_policy_profile=self.registry.get(key, {}).get("ood_policy_profile", key))
            for key in self.registry or self.model_info
        }
        self.safety_policy = self.policies["standard"]
        self.report_generator = ClinicalReportGenerator()
        self._initialized = True

    @staticmethod
    def _resolve_device() -> torch.device:
        """Resolve inference device without invoking ZeroGPU CUDA hooks when CPU is requested."""
        if os.getenv("LUNGRAY_FORCE_CPU", "0").strip().lower() in {"1", "true", "yes"}:
            return torch.device("cpu")
        requested = os.getenv("LUNGRAY_DEVICE", "auto").strip().lower()
        if requested == "cpu":
            return torch.device("cpu")
        if requested == "cuda":
            return torch.device("cuda")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_dense_unet(self) -> DenseUNet | None:
        """
        Loads the Dense-UNet segmentation engine as a frozen inference-time gate.

        Returns ``None`` when no trained checkpoint is available so the service
        transparently falls back to the deterministic morphology segmenter
        instead of gating on randomly-initialised weights. The network is put in
        ``eval`` mode with all parameters frozen, so it never participates in
        any gradient computation or weight update.

        Environment overrides:
            DENSE_UNET_CHECKPOINT: path to the trained lung-segmentation weights
                (default ``checkpoints/dense_unet.pth``).
        """
        if self.serving_profile in {"standard", "standard_convnext"}:
            return None
        checkpoint = os.getenv("DENSE_UNET_CHECKPOINT", "checkpoints/dense_unet_best.pth")
        if not os.path.exists(checkpoint):
            logger.info(
                "Dense-UNet checkpoint '%s' not found; anatomical gate stays off "
                "(classical LungSegmenter active).",
                checkpoint,
            )
            return None

        model = DenseUNet(pretrained=False)
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        if isinstance(state, dict):
            model.inference_size = int(state.get("img_size", 256))
            for key in ("model_state_dict", "state_dict"):
                if key in state:
                    state = state[key]
                    break
        model.load_state_dict(state, strict=True)
        model.to(self.device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        logger.info("Loaded frozen Dense-UNet segmentation gate from %s", checkpoint)
        return model

    @torch.inference_mode()
    def _anatomical_gate(self, image_np: np.ndarray, force: bool = False) -> np.ndarray:
        """
        Inference-time Dilated Soft Anatomical Masking gate (Dilation 6%,
        attenuation 10% on the outer thoracic background).

        The gate runs detached, in numpy space and under ``torch.inference_mode``,
        so no autograd graph is ever attached to the returned image. Grad-CAM
        gradients therefore still flow only through the diagnostic backbone and
        never leak into the segmentation network, and the diagnostic weights are
        never modified.
        """
        if not force and not getattr(self, "anatomical_gate_enabled", False):
            return image_np
        try:
            return self.segmenter.generate_dilated_soft_mask(
                image_np,
                dilation_margin_pct=0.06,
                background_attenuation=0.10,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Anatomical gate failed (%s); using raw image.", exc)
            return image_np

    @staticmethod
    def _input_quality_reasons(image_np: np.ndarray) -> list[str]:
        """Reject only obvious blank or unstructured-noise inputs before inference."""
        image = np.asarray(image_np)
        if image.size == 0 or not np.isfinite(image).all():
            return ["Input image is empty or contains non-finite pixel values."]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        gray = gray.astype(np.float32)
        contrast = float(gray.std())
        if contrast < 2.0:
            return ["Input image is near-uniform and lacks sufficient contrast for safe diagnostic analysis."]
        if gray.shape[0] > 1 and gray.shape[1] > 1:
            dy = float(np.abs(np.diff(gray, axis=0)).mean())
            dx = float(np.abs(np.diff(gray, axis=1)).mean())
            adjacent_difference = 0.5 * (dy + dx)
            normalized_high_frequency = adjacent_difference / max(contrast, 1e-6)
            if normalized_high_frequency > 1.05:
                return [
                    "High-frequency pixel variance consistent with synthetic noise; "
                    "verify original diagnostic chest radiograph before analysis."
                ]
            major_grad = max(dy, dx)
            minor_grad = max(min(dy, dx), 1e-6)
            if major_grad > 8.0 and (major_grad / minor_grad) > 4.0:
                return [
                    "Severe directional scanline/banding corruption detected; "
                    "input does not match a valid diagnostic chest radiograph."
                ]
        return []

    def _audit_ag_covid_focus(
        self,
        model: MultiTaskChestXrayNet,
        tensor: torch.Tensor,
        original_image: np.ndarray,
    ) -> float:
        """Measure COVID Grad-CAM energy in a trained Dense-UNet lung mask."""
        if self.dense_unet is None:
            raise RuntimeError("Dense-UNet checkpoint unavailable; lung-energy audit cannot be validated.")
        gate = getattr(self, "convnext_gate_preprocessor", None)
        if gate is not None and self.models.get("convnext_tiny") is model:
            # Use the evaluation CAM fusion and the same raw normalized/letterboxed
            # input for segmentation. Never stretch a native mask into this grid.
            raw_tensor = self.transform(image=original_image)["image"].unsqueeze(0).to(self.device)
            mask = gate.predict_masks(raw_tensor)[0, 0].cpu().numpy()
            coverage = float(np.mean(mask > 0.5))
            if not np.isfinite(mask).all() or not 0.01 <= coverage <= 0.85:
                raise ValueError("Dense-UNet audit mask is degenerate; clinical suspicion withheld")
            explainer = MultiScaleGradCAMPlusPlus(model)
            try:
                heatmap = explainer.generate(tensor, head_name="head_c", target_class_idx=0,
                                             fusion_weights=(0.4, 0.6))
                return self.audit_engine.compute_in_lung_ratio(heatmap, mask)
            finally:
                explainer.remove_hooks()
        explainer = GradCAMExplainer(model)
        try:
            audit = self.audit_engine.audit_sample(
                model=model,
                explainer=explainer,
                img_tensor=tensor,
                original_img=original_image,
                head_name="head_c",
                target_class_idx=0,
            )
            return float(audit["in_lung_ratio"])
        finally:
            explainer.remove_hooks()

    def _load_thresholds(self, path: str = "configs/optimal_thresholds.json") -> dict[str, Any]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Could not load thresholds from %s: %s", path, exc)
            return {
                "head_a_nih_14": {d: 0.5 for d in NIH_14_DISEASES},
                "head_b_tb": {"threshold": 0.5},
                "head_c_covid": {"threshold": 0.5},
            }

    def _load_optional_thresholds(
        self, path: str, checkpoint_path: str | None = None
    ) -> tuple[dict[str, Any], bool]:
        """Accept complete validation thresholds only for the exact served weights."""
        fallback = {
            "head_a_nih_14": {d: 0.5 for d in NIH_14_DISEASES},
            "head_b_tb": {"threshold": 0.5},
            "head_c_covid": {"threshold": 0.5},
        }
        if not path or not os.path.isfile(path):
            return fallback, False
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                raise ValueError("Threshold configuration must be an object")
            if data.get("backbone") != "convnext_tiny":
                raise ValueError("Threshold backbone must be convnext_tiny")
            if data.get("calibration_split") not in {"validation", "validation_all", "val"}:
                raise ValueError("ConvNeXt thresholds must be calibrated on validation")
            values = [data["head_a_nih_14"][name] for name in NIH_14_DISEASES]
            values += [data[key]["threshold"] for key in ("head_b_tb", "head_c_covid")]
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or not 0 <= value <= 1 for value in values):
                raise ValueError("All 16 thresholds must be finite probabilities")
            expected = data.get("checkpoint_sha256", "")
            if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected.lower()):
                raise ValueError("A valid checkpoint_sha256 is required for calibrated serving")
            if not checkpoint_path or not os.path.isfile(checkpoint_path):
                raise ValueError("Cannot bind calibration without a checkpoint")
            digest = hashlib.sha256()
            with open(checkpoint_path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected.lower():
                raise ValueError("Thresholds do not match the served checkpoint SHA-256")
            return data, True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("ConvNeXt calibration unavailable (%s): %s; using 0.50 preview", path, exc)
            return fallback, False

    def _instantiate_and_load(
        self, checkpoint_path: str, backbone_name: str = "densenet121", strict: bool = False
    ) -> MultiTaskChestXrayNet:
        num_classes_c = 1
        state = None
        meta: dict[str, Any] = {}
        if os.path.exists(checkpoint_path):
            logger.info("Loading checkpoint from %s for %s", checkpoint_path, backbone_name)
            raw_state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(raw_state, dict):
                meta = {
                    key: raw_state.get(key)
                    for key in ("epoch", "best_val_score", "val_metrics", "input_pipeline_identity")
                    if key in raw_state
                }
            if isinstance(raw_state, dict) and "model_state_dict" in raw_state:
                state = raw_state["model_state_dict"]
            elif isinstance(raw_state, dict) and "state_dict" in raw_state:
                state = raw_state["state_dict"]
            elif isinstance(raw_state, dict):
                state = raw_state

            if isinstance(state, dict) and "head_c.weight" in state:
                num_classes_c = int(state["head_c.weight"].shape[0])
            if backbone_name == "convnext_tiny":
                if raw_state.get("backbone_name", "convnext_tiny") != "convnext_tiny" or raw_state.get("img_size", 512) != 512:
                    raise ValueError("ConvNeXt serving requires convnext_tiny at 512 pixels")
                if raw_state.get("head_norm", "layernorm") not in {"layernorm", "layer_norm", "ln"}:
                    raise ValueError("ConvNeXt serving requires the audited LayerNorm head contract")
                if num_classes_c != 1:
                    raise ValueError("ConvNeXt serving requires a binary Head C")
                if not isinstance(state, dict) or any(
                    not torch.is_tensor(value) or not torch.isfinite(value).all()
                    for value in state.values()
                ):
                    raise ValueError("ConvNeXt checkpoint contains invalid or non-finite weights")

        model = MultiTaskChestXrayNet(
            backbone_name=backbone_name,
            pretrained=False,
            img_size=256 if Path(checkpoint_path).name == "best_model_20_11.pth" else self.img_size,
            num_classes_a=14,
            num_classes_b=1,
            num_classes_c=num_classes_c,
        )

        if state is not None:
            model.load_state_dict(state, strict=strict)
        elif strict:
            raise FileNotFoundError(f"Required model checkpoint was not found: {checkpoint_path}")
        else:
            logger.warning(
                "No checkpoint found at %s; using randomly-initialized weights for %s.",
                checkpoint_path,
                backbone_name,
            )

        model._checkpoint_meta = meta  # type: ignore[attr-defined]
        model.to(self.device)
        model.eval()
        return model

    def _ensure_dense_unet_for_convnext(
        self, expected_sha256: str, gate_input_size: int = 256
    ) -> FrozenAnatomicalGatePreprocessor:
        checkpoint = os.getenv("DENSE_UNET_CHECKPOINT", "checkpoints/dense_unet_best.pth").strip() or "checkpoints/dense_unet_best.pth"
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(
                f"Required Dense-UNet gate checkpoint for AG-ConvNeXt-Tiny is missing: {checkpoint}"
            )
        digest = hashlib.sha256()
        with open(checkpoint, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_sha = digest.hexdigest().lower()
        if not expected_sha256 or actual_sha != str(expected_sha256).strip().lower():
            raise ValueError(
                f"Dense-UNet checkpoint SHA-256 mismatch ({actual_sha} != {expected_sha256})"
            )
        if getattr(self, "dense_unet", None) is None or getattr(self, "_dense_unet_sha256", None) != actual_sha:
            gate_model = DenseUNet(pretrained=False)
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if isinstance(state, dict):
                gate_model.inference_size = int(state.get("img_size", gate_input_size))
                for key in ("model_state_dict", "state_dict"):
                    if key in state:
                        state = state[key]
                        break
            gate_model.load_state_dict(state, strict=True)
            gate_model.to(self.device)
            gate_model.eval()
            for parameter in gate_model.parameters():
                parameter.requires_grad_(False)
            logger.info("Loaded verified Dense-UNet gate (%s) for AG-ConvNeXt-Tiny", checkpoint)
        else:
            gate_model = self.dense_unet
        preprocessor = FrozenAnatomicalGatePreprocessor(gate_model, gate_input_size=gate_input_size)
        preprocessor.checkpoint_sha256 = actual_sha
        return preprocessor

    def _load_optional_convnext(self) -> bool:
        """Refresh one optional generation; retain a previous valid generation on failure."""
        enabled = os.getenv("HF_CONVNEXT_ENABLED")
        if enabled is not None and enabled.strip().lower() not in {"1", "true", "yes"}:
            removed = self.models.pop("convnext_tiny", None) is not None
            self.model_info.pop("convnext_tiny", None)
            self.convnext_thresholds, self.convnext_calibrated = self._load_optional_thresholds("")
            self.convnext_gate_preprocessor = None
            self._convnext_attempted_signature = None
            return removed
        convnext_ckpt = os.getenv("CONVNEXT_CHECKPOINT", "").strip() or "checkpoints/best_convnext_tiny.pth"
        thresholds_path = os.getenv("CONVNEXT_THRESHOLDS_PATH", "configs/optimal_thresholds_convnext.json")
        def signature(path: str) -> tuple:
            try:
                info = os.stat(path)
                return (os.path.abspath(path), info.st_ino, info.st_mtime_ns, info.st_size)
            except OSError:
                return (os.path.abspath(path), None, None)
        gate_path = os.getenv("DENSE_UNET_CHECKPOINT", "").strip() or "checkpoints/dense_unet_best.pth"
        def current_generation():
            return (signature(convnext_ckpt), signature(thresholds_path), signature(gate_path))
        generation = current_generation()
        if generation == getattr(self, "_convnext_attempted_signature", None):
            return False
        self._convnext_attempted_signature = generation
        if not os.path.isfile(convnext_ckpt):
            return False
        try:
            convnext_model = self._instantiate_and_load(
                convnext_ckpt, backbone_name="convnext_tiny", strict=True
            )
            thresholds, calibrated = self._load_optional_thresholds(thresholds_path, convnext_ckpt)
            meta = getattr(convnext_model, "_checkpoint_meta", {}) or {}
            identity = meta.get("input_pipeline_identity")
            thresh_identity = thresholds.get("input_pipeline_identity") if calibrated else None
            if identity is not None and thresh_identity is not None and identity != thresh_identity:
                raise ValueError("Calibrated threshold input_pipeline_identity does not match checkpoint")
            gate_preprocessor: FrozenAnatomicalGatePreprocessor | None = None
            if identity is not None:
                if (not isinstance(identity, dict)
                        or type(identity.get("version")) is not int or identity["version"] != 1
                        or type(identity.get("gate_input_size")) is not int or identity["gate_input_size"] != 256
                        or identity.get("masking") != "pixel_space_dilated_soft_mask_tensor_v1"):
                    raise ValueError("Unsupported ConvNeXt input_pipeline_identity contract")
                gate_preprocessor = self._ensure_dense_unet_for_convnext(
                    expected_sha256=str(identity.get("gate_sha256", "")),
                    gate_input_size=int(identity.get("gate_input_size", 256)),
                )
            if generation != current_generation():
                # A publisher may atomically replace the files between load and hash.
                # Never bind newly hashed config bytes to an older in-memory model.
                logger.warning("ConvNeXt files changed during reload; retaining prior generation")
                return False
        except Exception:
            logger.exception("Rejected optional ConvNeXt checkpoint; retaining available models")
            return False
        self.convnext_thresholds, self.convnext_calibrated = thresholds, calibrated
        self.convnext_gate_preprocessor = gate_preprocessor
        if gate_preprocessor is not None:
            self.dense_unet = gate_preprocessor.gate_model
            self._dense_unet_sha256 = gate_preprocessor.checkpoint_sha256
            if hasattr(self, "segmenter"):
                self.segmenter = LungSegmenter(dense_unet=self.dense_unet)
                self.audit_engine = ShortcutAuditEngine(self.segmenter)
        val_metrics = meta.get("val_metrics") if isinstance(meta.get("val_metrics"), dict) else {}
        is_gated = gate_preprocessor is not None
        metrics: dict[str, Any] = {
            "head_a_validation_auc": val_metrics.get("val_auc_a"),
            "head_b_validation_auc": val_metrics.get("val_auc_b"),
            "head_c_validation_auc": val_metrics.get("val_auc_c"),
            "val_combined_score": meta.get("best_val_score"),
            "epoch": meta.get("epoch"),
            "calibration_status": (
                "calibrated_validation" if self.convnext_calibrated else "uncalibrated_fallback_0.50"
            ),
            "metric_source": "checkpoint_validation_metadata_independent_test_pending",
            "score_protocol": (
                "single_view_gated_tensor_v1_raw_sigmoid_T1"
                if is_gated
                else "single_view_raw_sigmoid_T1_no_anatomical_gate"
            ),
            "clinical_use": "not_validated",
        }
        if is_gated:
            metrics["anatomical_gate"] = "dense_unet_pixel_space_tensor_v1"
        metrics = {k: v for k, v in metrics.items() if v is not None and (not isinstance(v, (int, float)) or math.isfinite(v))}
        self.convnext_path = convnext_ckpt
        self.models["convnext_tiny"] = convnext_model
        base_label = "AG-ConvNeXt-Tiny 512" if is_gated else "ConvNeXt-Tiny 512"
        self.model_info["convnext_tiny"] = {
            "id": "convnext_tiny",
            "name": (
                base_label
                if self.convnext_calibrated
                else f"{base_label} (uncalibrated preview)"
            ),
            "role": (
                "Anatomically gated Dense-UNet + ConvNeXt-Tiny 512px encoder with Multi-Scale Grad-CAM++"
                if is_gated
                else "Modern 512x512 ConvNet encoder with Multi-Scale Grad-CAM++ localization"
            ),
            "checkpoint": convnext_ckpt,
            "metrics": metrics,
        }
        return True

    @staticmethod
    def _load_registry() -> dict[str, Any]:
        try:
            registry = json.loads(Path("configs/model_registry.json").read_bytes())["models"]
            required = {"standard", "convnext_tiny", V5_ID, "wsol", "resnet50", "ag_mtcnet", "ensemble"}
            if set(registry) != required or any(
                item["model_id"] != key or not item["ood_policy_profile"] for key, item in registry.items()
            ):
                raise ValueError("Invalid registry entries")
            return registry
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Serving registry unavailable: %s", exc)
            return {}

    def _load_optional_v5(self) -> bool:
        """Publish only a fully verified adapter. Invalidate stale state on failed reload."""
        self.models.pop(V5_ID, None)
        self.model_info.pop(V5_ID, None)
        self.v5 = None
        contract = self.registry.get(V5_ID)
        if not contract:
            return False
        try:
            adapter = UnifiedServing(contract, self.device)
        except Exception as exc:
            logger.warning("Unified FPN-64 unavailable: %s", exc)
            return False
        self.v5 = adapter
        self.models[V5_ID] = adapter.model
        self.model_info[V5_ID] = {
            "id": V5_ID, "name": V5_NAME,
            "role": "Research candidate with native 64?64 lesion localization",
            "checkpoint": contract["checkpoint_path"],
            "calibration_version": adapter.version,
            "operating_thresholds": adapter.thresholds,
            "metrics": {"clinical_use": "not_validated", "localization_method": "fpn_64x64_native"},
        }
        return True

    def _load_hybrid_models(self) -> None:
        configured_standard = os.getenv("CHECKPOINT_PATH")
        if configured_standard and os.path.isfile(configured_standard):
            self.standard_path = configured_standard
        elif os.path.isfile("checkpoints/best_model_20_11.pth"):
            self.standard_path = "checkpoints/best_model_20_11.pth"
        else:
            self.standard_path = "checkpoints/best_model.pth"
        self.wsol_path = "checkpoints/best_wsol_finetune.pth"
        self.resnet_path = "checkpoints/best_resnet50.pth"

        self.standard_256 = Path(self.standard_path).name == "best_model_20_11.pth"

        # 1. Standard CADx model (SOTA Asymmetric Net)
        self.models["standard"] = self._instantiate_and_load(self.standard_path, backbone_name="densenet121", strict=True)
        self.current_checkpoint = self.standard_path
        self.model_info["standard"] = {
            "id": "standard",
            "name": "Standard Diagnostic CADx (SOTA)",
            "role": "Primary emergency triaging across 16 cardiopulmonary conditions (Multi-Task Mean AUC 0.91)",
            "checkpoint": self.standard_path,
            "metrics": {
                "head_a_test_auc": 0.7508,
                "head_b_test_auc": 1.0000,
                "head_c_test_auc": 0.7692,
                "metric_source": "stored independent-test artifact; not recomputed at API startup",
            },
        }

        if self.serving_profile == "standard":
            return

        self._load_optional_convnext()
        if self.serving_profile == "standard_convnext":
            return

        self._load_optional_v5()

        # 2. WSOL Specialist model (Attention-Regularized WSOL Net)
        if os.path.exists(self.wsol_path):
            self.models["wsol"] = self._instantiate_and_load(self.wsol_path, backbone_name="densenet121")
            self.model_info["wsol"] = {
                "id": "wsol",
                "name": "WSOL Attention Specialist",
                "role": "Focused lesion localization & specialized TB screening (RSNA IoU 0.245, TB AUC 0.968)",
                "checkpoint": self.wsol_path,
                "metrics": {
                    "head_a_auc": 0.7351,
                    "head_b_tb_auc": 0.9684,
                    "head_c_covid_auc": 0.6135,
                    "rsna_mean_best_iou": 0.2454,
                    "rsna_pass_iou_01": 0.760,
                },
            }

        # 3. ResNet-50 Residual Specialist (if checkpoint exists)
        if os.path.exists(self.resnet_path):
            self.models["resnet50"] = self._instantiate_and_load(self.resnet_path, backbone_name="resnet50")
            self.model_info["resnet50"] = {
                "id": "resnet50",
                "name": "ResNet-50 Residual Specialist",
                "role": "Deep residual representations & multi-scale gradient flow (ResNet-50 23.5M params)",
                "checkpoint": self.resnet_path,
                "metrics": {
                    "head_a_auc": 0.7885,
                    "head_b_tb_auc": 1.0000,
                    "head_c_covid_auc": 0.9891,
                    "mean_auc": 0.9259,
                },
            }

        # 4. Consensus Ensemble (always registered, dynamically leverages available backbones)
        self.model_info["ensemble"] = {
            "id": "ensemble",
            "name": "Triple-Backbone Consensus Ensemble",
            "role": "Adaptive Soft-Voting (DenseNet-121 + ResNet-50 + WSOL) with Inter-Model Agreement",
            "checkpoint": "multi-backbone consensus",
            "metrics": {
                "head_a_auc": 0.8410,
                "head_b_tb_auc": 1.0000,
                "head_c_covid_auc": 0.9910,
                "mean_auc": 0.9440,
            },
        }

        if "wsol" not in self.models:
            self.model_info.pop("ensemble", None)

        # 5. AG-MTCNet Flagship (Anatomically-Gated Multi-Task Network)
        candidates_ag = [
            os.getenv("AG_MTCNET_CHECKPOINT", ""),
            "checkpoints/ag_mtcnet_best.pth",
        ]
        ag_ckpt = next((p for p in candidates_ag if p and os.path.isfile(p)), None)
        if ag_ckpt is None:
            logger.info("AG-MTCNet checkpoint absent; serving available models only.")
            return
        self.ag_mtcnet_path = ag_ckpt
        self.models["ag_mtcnet"] = self._instantiate_and_load(
            ag_ckpt, backbone_name="densenet121", strict=True
        )
        self.model_info["ag_mtcnet"] = {
            "id": "ag_mtcnet",
            "name": "AG-MTCNet 512 (research candidate)",
            "role": "Exploratory 512-pixel three-head output with clinical safety review",
            "checkpoint": ag_ckpt,
            "metrics": {
                "head_a_test_auc_checkpoint_metadata": 0.6230,
                "head_b_test_auc_checkpoint_metadata": 0.9986,
                "head_c_test_auc_checkpoint_metadata": 0.6004,
                "head_c_validation_auc_checkpoint_metadata": 0.9171,
                "metric_source": "checkpoint_metadata_not_independently_recomputed",
                "head_c_status": "exploratory",
                "resolution": [512, 512],
                "clinical_use": "not_validated",
            },
        }

    def check_and_reload_checkpoints(self, *, refresh_v5: bool = False) -> dict[str, Any]:
        """
        Dynamically detects new or updated checkpoints (e.g., best_resnet50.pth)
        and reloads them into the running inference service with zero downtime.
        """
        if self.serving_profile == "standard":
            return {"status": "success", "active_models": list(self.models), "reloaded": [], "triple_consensus_ready": False}
        reloaded = ["convnext_tiny"] if self._load_optional_convnext() else []
        if self.serving_profile == "standard_convnext":
            return {"status": "success", "active_models": list(self.models), "reloaded": reloaded, "triple_consensus_ready": False}
        if refresh_v5 and self._load_optional_v5():
            reloaded.append(V5_ID)
        if os.path.exists(self.resnet_path) and "resnet50" not in self.models:
            logger.info("New ResNet-50 checkpoint detected at %s. Hot-reloading...", self.resnet_path)
            self.models["resnet50"] = self._instantiate_and_load(self.resnet_path, backbone_name="resnet50")
            self.model_info["resnet50"] = {
                "id": "resnet50",
                "name": "ResNet-50 Residual Specialist",
                "role": "Deep residual representations & multi-scale gradient flow (ResNet-50 23.5M params)",
                "checkpoint": self.resnet_path,
                "metrics": {
                    "head_a_auc": 0.7885,
                    "head_b_tb_auc": 1.0000,
                    "head_c_covid_auc": 0.9891,
                    "mean_auc": 0.9259,
                },
            }
            reloaded.append("resnet50")

        return {
            "status": "success",
            "active_models": list(self.models.keys()),
            "reloaded": reloaded,
            "triple_consensus_ready": "resnet50" in self.models and "wsol" in self.models and "standard" in self.models,
        }

    @staticmethod
    def apply_temperature_scaling(p: np.ndarray | float, temperature: float = 1.20) -> np.ndarray | float:
        """
        Applies Platt/Temperature Scaling to probabilities to soften overconfident predictions:
        p_calib = sigmoid(logit(p) / T)
        """
        if temperature <= 0.0 or abs(temperature - 1.0) < 1e-4:
            return p
        
        eps = 1e-6
        if isinstance(p, np.ndarray):
            p_clipped = np.clip(p, eps, 1.0 - eps)
            logits = np.log(p_clipped / (1.0 - p_clipped))
            calibrated_logits = logits / temperature
            return 1.0 / (1.0 + np.exp(-calibrated_logits))
        else:
            p_clipped = max(min(float(p), 1.0 - eps), eps)
            logits = math.log(p_clipped / (1.0 - p_clipped))
            calibrated_logits = logits / temperature
            return 1.0 / (1.0 + math.exp(-calibrated_logits))

    def get_model(self, model_name: str = "standard") -> torch.nn.Module:
        name_lower = model_name.lower()
        if self._is_convnext(model_name):
            if "convnext_tiny" not in self.model_info:
                raise ValueError(f"Model unavailable: {model_name}. Select a model returned by /api/v1/models.")
            return self.models["convnext_tiny"]
        if model_name not in self.model_info:
            raise ValueError(f"Model unavailable: {model_name}. Select a model returned by /api/v1/models.")
        if model_name == V5_ID:
            return self.models[V5_ID]
        if "ag_mtcnet" in name_lower or "ag-mtcnet" in name_lower:
            return self.models.get("ag_mtcnet", self.models.get("standard", self.model))
        elif "wsol" in name_lower:
            return self.models.get("wsol", self.model)
        elif "resnet" in name_lower:
            return self.models.get("resnet50", self.model)
        elif "ensemble" in name_lower:
            return self.models.get("standard", self.model)
        return self.models.get("standard", self.model)

    def _policy_for(self, key: str) -> SafetyPolicy:
        if key == "standard":
            return self.safety_policy
        return getattr(self, "policies", {}).get(key) or SafetyPolicy(model_id=key)

    def list_models(self) -> list[dict[str, Any]]:
        models = []
        for model_info in self.model_info.values():
            public_info = dict(model_info)
            public_info["metrics"] = dict(public_info.get("metrics", {}))
            policy = self._policy_for(public_info["id"])
            public_info["ood_policy_profile"] = policy.ood_policy_profile
            public_info["ood_policy_status"] = policy.ood_policy_status
            models.append(public_info)
        return models

    @staticmethod
    def _dicom_to_rgb(dataset: pydicom.dataset.Dataset) -> np.ndarray:
        """Convert a DICOM pixel array to displayable RGB uint8 pixels."""
        if "PixelData" not in dataset:
            raise ValueError("DICOM file has no PixelData element.")

        try:
            pixels = np.asarray(dataset.pixel_array)
        except Exception as exc:
            raise ValueError(f"Cannot decode DICOM pixel data: {exc}") from exc

        samples_per_pixel = int(getattr(dataset, "SamplesPerPixel", 1))
        photometric = str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2"))

        # A multi-frame radiograph is treated as a single image using its first frame.
        if pixels.ndim == 4:
            pixels = pixels[0]
        elif pixels.ndim == 3 and not (
            samples_per_pixel > 1 and pixels.shape[-1] in (3, 4)
        ):
            pixels = pixels[0]

        if samples_per_pixel > 1 or (pixels.ndim == 3 and pixels.shape[-1] in (3, 4)):
            if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4):
                raise ValueError(
                    f"Unsupported color DICOM pixel shape: {pixels.shape}."
                )
            if photometric.startswith("YBR"):
                try:
                    pixels = convert_color_space(pixels, photometric, "RGB")
                except Exception as exc:
                    raise ValueError(
                        f"Cannot convert DICOM color space {photometric}: {exc}"
                    ) from exc
            pixels = pixels[..., :3].astype(np.float32)
            finite = np.isfinite(pixels)
            if not finite.any():
                raise ValueError("DICOM color image contains no finite pixel values.")
            low, high = np.percentile(pixels[finite], (0.5, 99.5))
            if high <= low:
                high = low + 1.0
            scaled = np.clip((pixels - low) * (255.0 / (high - low)), 0, 255)
            return np.ascontiguousarray(scaled.astype(np.uint8))

        if pixels.ndim != 2:
            raise ValueError(f"Unsupported grayscale DICOM pixel shape: {pixels.shape}.")

        try:
            pixels = apply_modality_lut(pixels, dataset)
        except Exception as exc:
            raise ValueError(f"Cannot apply DICOM modality transform: {exc}") from exc

        if "WindowCenter" in dataset and "WindowWidth" in dataset:
            try:
                pixels = apply_voi_lut(pixels, dataset)
            except Exception as exc:
                logger.warning(
                    "DICOM VOI LUT could not be applied (%s); using robust scaling.",
                    exc,
                )

        pixels = np.asarray(pixels, dtype=np.float32)
        finite = np.isfinite(pixels)
        if not finite.any():
            raise ValueError("DICOM grayscale image contains no finite pixel values.")
        low, high = np.percentile(pixels[finite], (0.5, 99.5))
        if high <= low:
            high = low + 1.0
        scaled = np.clip((pixels - low) * (255.0 / (high - low)), 0, 255)
        if photometric == "MONOCHROME1":
            scaled = 255.0 - scaled
        gray = np.ascontiguousarray(scaled.astype(np.uint8))
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    @classmethod
    def _decode_uploaded_image(cls, image_bytes: bytes) -> Image.Image:
        """Decode sanitized raster images (PNG/JPEG/WEBP) into an RGB PIL image.

        Raw DICOM bytes are intentionally rejected here so inference cannot bypass
        the fail-closed PrivacyGate (src.safety.privacy_gate).
        """
        if len(image_bytes) >= 132 and image_bytes[128:132] == b"DICM":
            raise ValueError(
                "Raw DICOM input must pass through the PrivacyGate before inference."
            )
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                return image.convert("RGB")
        except Exception as raster_error:
            raise ValueError(
                f"Cannot decode sanitized image as PNG/JPEG/WEBP (error: {raster_error})."
            ) from raster_error

    def _standard_batch(self, image: np.ndarray, tta: bool = False) -> torch.Tensor:
        """Match the dated DenseNet evaluator, including native-resolution morphology."""
        masked = apply_20_11_morphology_mask(image)
        if tta:
            return evaluation_three_views(masked, self.standard_transform).to(self.device)
        return self.standard_transform(image=masked)["image"].unsqueeze(0).to(self.device)

    def preprocess(self, image_bytes: bytes, ag_mtcnet: bool = False, bypass_gate: bool = False) -> torch.Tensor:
        """Convert uploaded raster or DICOM bytes to the selected model's input size."""
        image = self._decode_uploaded_image(image_bytes)

        image_np = np.array(image)
        if not bypass_gate:
            image_np = self._anatomical_gate(image_np, force=ag_mtcnet)
        transform = self.ag_transform if ag_mtcnet else self.transform
        transformed = transform(image=image_np)["image"]
        return transformed.unsqueeze(0).to(self.device)

    def preprocess_tta(self, image_bytes: bytes, force_gate: bool = False) -> torch.Tensor:
        """
        Generate a 3-pass augmented batch tensor (3, 3, 512, 512) for clinical test-time augmentation:
        - Pass 1: Original normalized view
        - Pass 2: Horizontal flip
        - Pass 3: CLAHE contrast view
        """
        image = self._decode_uploaded_image(image_bytes)
        image_np = np.array(image)

        # Anatomical gate applied once to the base image; all TTA passes are
        # derived from the already-masked image for geometric consistency.
        image_np = self._anatomical_gate(image_np, force=force_gate)

        # The dated 256px DenseNet has its own evaluation views.
        transform = self.ag_transform if force_gate else self.transform

        # Pass 1: Original
        t1 = transform(image=image_np)["image"]

        # Pass 2: Horizontal flip
        try:
            flipped_np = cv2.flip(image_np, 1)
            t2 = transform(image=flipped_np)["image"]
        except Exception:
            t2 = t1.clone()

        # Pass 3: CLAHE contrast view
        try:
            lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            clahe_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            t3 = transform(image=clahe_np)["image"]
        except Exception:
            t3 = t1.clone()

        # Stack into a single batched tensor (3, 3, 512, 512)
        batch_tensor = torch.stack([t1, t2, t3], dim=0).to(self.device)
        return batch_tensor

    @staticmethod
    def _extract_covid_prob(tensor: torch.Tensor) -> float:
        if tensor.ndim > 1 and tensor.shape[-1] == 3:
            # COVIDx 3-class format: index 2 corresponds to COVID-19
            return float(tensor[:, 2].mean().item())
        return float(tensor.mean().item())

    @staticmethod
    def _covid_prob_from_logits(logits: torch.Tensor) -> float:
        if logits.shape[-1] == 3:
            return float(torch.softmax(logits, dim=-1)[0, 2].item())
        return float(torch.sigmoid(logits)[0, 0].item())

    @staticmethod
    def _is_ag_mtcnet(model_name: str) -> bool:
        normalized = model_name.strip().lower().replace("-", "_")
        return "ag_mtcnet" in normalized

    @staticmethod
    def _is_convnext(model_name: str) -> bool:
        normalized = model_name.strip().lower().replace("-", "_")
        return normalized in {"convnext", "convnext_tiny", "convnexttiny", "ag_convnext", "ag_convnext_tiny"}

    def _resolve_model_selection(
        self, model_name: str, for_explain: bool = False
    ) -> tuple[str, dict[str, Any], bool, bool]:
        if model_name == V5_ID:
            if self.v5 is None or V5_ID not in self.models:
                raise ValueError(f"Model unavailable: {model_name}")
            return V5_ID, {}, False, False
        is_ag_mtcnet = self._is_ag_mtcnet(model_name)
        is_convnext = self._is_convnext(model_name)
        if "convnext" in model_name.lower() and not is_convnext:
            raise ValueError(f"Model unavailable: {model_name}")
        name_lower = model_name.lower()
        active_thresholds = (
            self.ag_thresholds
            if is_ag_mtcnet
            else (self.convnext_thresholds if is_convnext else self.thresholds)
        )
        if not is_convnext and model_name.strip().lower().replace("-", "_") not in {
            "standard", "ag_mtcnet", "wsol", "resnet50", "ensemble"
        }:
            raise ValueError(f"Model unavailable: {model_name}")
        if is_ag_mtcnet:
            key = "ag_mtcnet"
        elif is_convnext:
            key = "convnext_tiny"
        elif "wsol" in name_lower or (for_explain and "ensemble" in name_lower):
            key = "wsol"
        elif "resnet" in name_lower:
            key = "resnet50"
        elif "ensemble" in name_lower:
            key = "ensemble"
        else:
            key = "standard"
        return key, active_thresholds, is_ag_mtcnet, is_convnext

    @staticmethod
    def _thresholds_for_task(config: dict[str, Any], task: str) -> dict[str, Any]:
        if task == "head_a":
            value = config.get("head_a_nih_14", config.get("head_a", {}))
            return value if isinstance(value, dict) else {}
        if task == "head_b":
            value = config.get("head_b_tb", config.get("head_b", {}))
        else:
            value = config.get("head_c_covid", config.get("head_c_covid_binary", {}))
        if isinstance(value, (int, float)):
            return {"threshold": float(value)}
        if not isinstance(value, dict):
            return {}
        if "threshold" in value:
            return value
        numeric_values = [item for item in value.values() if isinstance(item, (int, float))]
        return {"threshold": float(numeric_values[0])} if len(numeric_values) == 1 else value

    def _v5_metadata(self) -> dict[str, Any]:
        return {"calibration_version": self.v5.version, "operating_thresholds": self.v5.thresholds}

    def _predict_v5(
        self, image: np.ndarray, policy: SafetyPolicy, failsafe_enabled: bool, started: float
    ) -> dict[str, Any]:
        logits, probs, _, _ = self.v5.forward(image)
        decision = policy.evaluate(
            float(compute_sigmoid_energy(logits[:, :14]).item()),
            float(compute_shannon_entropy(probs[None, :14]).item()),
            failsafe_enabled=failsafe_enabled,
        )
        scores = dict(zip(NIH_14_DISEASES, probs[:14].tolist()))
        triage = {k: self.v5.thresholds[k]["triage"] for k in scores}
        # Exclude unsupported labels entirely from the legacy report's default-cutoff logic.
        supported = {k: v for k, v in triage.items() if v is not None}
        report = self.report_generator.generate(
            {k: scores[k] for k in supported}, supported, safety_decision=decision
        )
        if not report.is_blocked:
            report.disclaimer = "Research triage only. Unfitted labels and TB are not assessed. " + report.disclaimer
            if not report.active_findings:
                report.findings = ["No fitted triage threshold was exceeded."]
                report.impression = "Independent review required. Unsupported conditions remain unassessed."
        return {
            "active_model": V5_ID, "model_display_name": V5_NAME, **self._v5_metadata(),
            "head_a_prediction": scores, "head_a_thresholds": triage,
            "head_a_raw": dict(zip(NIH_14_DISEASES, torch.sigmoid(logits[0, :14]).tolist())),
            "head_b_tb_screening": {
                "tb_probability": float(probs[14]), "threshold": None, "is_positive": None,
                **self.v5.thresholds["Tuberculosis"],
            },
            "head_c_covidx": {"available": False, "status": "RETIRED"},
            "inference_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "tta_enabled": False, "passes_executed": 1, "calibration_temperature": 1.0,
            "safety": decision.to_dict(), "report": report.to_dict(),
        }

    def _explain_v5(self, image: np.ndarray, head: str, index: int, label: str) -> dict[str, Any]:
        prob, heat, binary = self.v5.localize(image, label)
        threshold = self.v5.thresholds[label]["triage"]
        alpha = self.v5.alphas.get(label)
        has_box_alpha = alpha is not None
        ratio = None
        if self.dense_unet is not None and heat.sum() > 0:
            try:
                mask = self.segmenter._dense_predict_masks([image])[0]
                if mask.shape == heat.shape and 0.01 <= np.mean(mask > 0) <= 0.85:
                    ratio = float(self.audit_engine.compute_in_lung_ratio(heat, mask))
            except Exception as exc:
                logger.warning("Unified lung audit unavailable: %s", exc)
        warning = "" if ratio is not None else "No valid Dense-UNet mask. Lung-energy audit unavailable."
        if alpha is None:
            warning = (warning + " No fitted spatial threshold. Contour withheld.").strip()

        # Keep the native spatial probabilities intact. Segmentation is for audit only.
        intensity = np.rint(heat * 255).astype(np.uint8)
        color = cv2.cvtColor(cv2.applyColorMap(intensity, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = image + (color.astype(np.float32) - image) * (0.4 * heat[..., None])
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = np.zeros((*heat.shape, 4), dtype=np.uint8)
        cv2.drawContours(outline, contours, -1, (255, 215, 0, 255), 2)
        composite = np.where(outline[:, :, 3:] > 0, outline[:, :, :3], image)
        return {
            "active_model": V5_ID,
            "localization_method": "fpn_64x64_native" if has_box_alpha else "convnext_gradcam_pp",
            "cam_resolution": "64x64 native FPN" if has_box_alpha else "32x32+16x16 Grad-CAM++",
            "spatial_alpha": alpha,
            "target_head": head, "target_class": index, "target_disease_name": label,
            "target_probability": prob, "target_threshold": threshold,
            "is_target_positive": prob >= threshold if threshold is not None else None,
            "heatmap_base64": self._image_to_base64(color),
            "heatmap_rgba_base64": self._image_to_base64(np.dstack((color, intensity))),
            "heatmap_has_activation": bool(intensity.any()),
            "overlay_base64": self._image_to_base64(overlay),
            "contour_base64": self._image_to_base64(composite),
            "contour_rgba_base64": self._image_to_base64(outline),
            "lesion_area_ratio": float(binary.mean()),
            "in_lung_energy_ratio": ratio, "audit_pass": ratio >= 0.80 if ratio is not None else None,
            "is_grounded": False, "mask_source": "dense_unet" if ratio is not None else "unavailable",
            "mask_warning": warning,
        }

    def predict(
        self,
        image_bytes: bytes,
        model_name: str = "standard",
        failsafe_enabled: bool = True,
        tta_enabled: bool = True,
        demo: bool = False,
    ) -> dict[str, Any]:
        request_started_at = time.perf_counter()
        # Dynamic hot-reload check
        self.check_and_reload_checkpoints()

        selected_key, active_thresholds, is_ag_mtcnet, is_convnext = self._resolve_model_selection(
            model_name, for_explain=False
        )

        if selected_key not in self.model_info:
            raise ValueError(f"Model unavailable: {selected_key}")
        # Validation Youden thresholds were fitted to single-view raw sigmoid scores.
        # ConvNeXt therefore uses that exact score protocol, including when UI TTA is on.
        tta_enabled = bool(tta_enabled and not is_convnext)
        temperature = 1.0 if is_convnext or selected_key == V5_ID else 1.20
        policy = self._policy_for(selected_key)
        source_image = np.asarray(self._decode_uploaded_image(image_bytes))
        quality_reasons = self._input_quality_reasons(source_image)
        retired = {"available": False, "status": "RETIRED"}
        if quality_reasons:
            # Input-quality rejects remain active even when the optional OOD
            # bypass is requested; blank/noise images never receive predictions.
            safety_decision = policy.evaluate(0.0, 0.0, failsafe_enabled=True)
            safety_decision.is_safe = False
            safety_decision.decision = "REJECT"
            safety_decision.rejection_reasons.extend(quality_reasons)
            head_a = {disease: 0.0 for disease in NIH_14_DISEASES}
            head_b = {"tb_probability": 0.0, "is_positive": False}
            if selected_key == V5_ID:
                head_b = {"tb_probability": 0.0, "is_positive": None, "threshold": None, "fitted": False}
            head_c = {
                "available": True,
                "status": "REJECTED_INPUT",
                "covid_probability": 0.0,
                "threshold": self._thresholds_for_task(active_thresholds, "head_c").get("threshold", 0.5),
                "is_positive": False,
                "model_is_positive": False,
                "clinical_suspicion": False,
                "guardrail_reasons": quality_reasons,
            }
            report = self.report_generator.generate({}, {}, safety_decision=safety_decision)
            return {
                "active_model": selected_key,
                "model_display_name": self.model_info.get(selected_key, {}).get("name", selected_key),
                "head_a_prediction": head_a,
                "head_b_tb_screening": head_b,
                "head_c_covidx": retired if demo or selected_key == V5_ID else head_c,
                **(self._v5_metadata() if selected_key == V5_ID else {}),
                "inference_time_ms": round((time.perf_counter() - request_started_at) * 1000.0, 2),
                "tta_enabled": False,
                "passes_executed": 0,
                "calibration_temperature": temperature,
                "safety": safety_decision.to_dict(),
                "report": report.to_dict(),
            }

        if selected_key == V5_ID:
            return self._predict_v5(source_image, policy, failsafe_enabled, request_started_at)

        convnext_gate = getattr(self, "convnext_gate_preprocessor", None) if is_convnext else None
        # 3-Pass Medical TTA Tensor Generation (applies anatomical gate automatically if AG-MTCNet or AG-ConvNeXt)
        if selected_key == "standard" and getattr(self, "standard_256", False):
            batch_tensor = self._standard_batch(source_image, tta_enabled)
        elif convnext_gate is not None:
            batch_tensor = convnext_gate(self.preprocess(image_bytes, ag_mtcnet=False, bypass_gate=True))
        else:
            batch_tensor = (
                self.preprocess_tta(image_bytes, force_gate=is_ag_mtcnet)
                if tta_enabled else self.preprocess(image_bytes, ag_mtcnet=is_ag_mtcnet, bypass_gate=is_convnext)
            )
        standard_tensor = batch_tensor[:1]

        # ---------------------------------------------------------
        # Branch A: Consensus Ensemble (Multi-Backbone Soft-Voting)
        # ---------------------------------------------------------
        if "ensemble" in model_name.lower():
            start = time.perf_counter()
            dense_model = self.models.get("standard", self.model)
            wsol_model = self.models.get("wsol", dense_model)
            resnet_model = self.models.get("resnet50")

            participating_models = ["DenseNet-121 (Standard)", "DenseNet-121 (WSOL Specialist)"]
            with torch.no_grad():
                dense_batch = (self._standard_batch(source_image, tta_enabled)
                               if getattr(self, "standard_256", False) else batch_tensor)
                out_dense = dense_model.predict(dense_batch)
                logits_dense = dense_model(dense_batch[:1])["head_a"]
                out_wsol = wsol_model.predict(batch_tensor)

                if resnet_model is not None:
                    out_res = resnet_model.predict(batch_tensor)
                    logits_res = resnet_model(standard_tensor)["head_a"]
                    participating_models.append("ResNet-50 (Residual Specialist)")
                else:
                    out_res = None
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            # 3-Pass TTA Averaging
            p_dense_a = out_dense["head_a"].mean(dim=0).cpu().numpy()
            p_dense_b = float(out_dense["head_b"].mean().item())
            p_dense_c = self._extract_covid_prob(out_dense["head_c"])

            p_wsol_a = out_wsol["head_a"].mean(dim=0).cpu().numpy()
            p_wsol_b = float(out_wsol["head_b"].mean().item())
            p_wsol_c = self._extract_covid_prob(out_wsol["head_c"])

            if out_res is not None:
                p_res_a = out_res["head_a"].mean(dim=0).cpu().numpy()
                p_res_b = float(out_res["head_b"].mean().item())
                p_res_c = self._extract_covid_prob(out_res["head_c"])
                prob_a = 0.50 * p_dense_a + 0.50 * p_res_a
                prob_b = 0.60 * p_wsol_b + 0.20 * p_dense_b + 0.20 * p_res_b
                prob_c = 0.50 * p_dense_c + 0.50 * p_res_c
                combined_logits_a = 0.50 * logits_dense + 0.50 * logits_res
            else:
                prob_a = 0.80 * p_dense_a + 0.20 * p_wsol_a
                prob_b = 0.70 * p_wsol_b + 0.30 * p_dense_b
                prob_c = 0.90 * p_dense_c + 0.10 * p_wsol_c
                combined_logits_a = logits_dense

            # Apply Temperature Scaling Calibration (T = 1.20)
            prob_a = self.apply_temperature_scaling(prob_a, temperature=1.20)
            prob_b = float(self.apply_temperature_scaling(prob_b, temperature=1.20))
            prob_c = float(self.apply_temperature_scaling(prob_c, temperature=1.20))

            stds = []
            for i in range(14):
                vals = [p_dense_a[i], p_wsol_a[i]]
                if out_res is not None:
                    vals.append(p_res_a[i])
                stds.append(float(np.std(vals)))
            vals_b = [p_dense_b, p_wsol_b]
            if out_res is not None:
                vals_b.append(p_res_b)
            stds.append(float(np.std(vals_b)))
            vals_c = [p_dense_c, p_wsol_c]
            if out_res is not None:
                vals_c.append(p_res_c)
            if not demo:
                stds.append(float(np.std(vals_c)))

            mean_divergence = float(np.mean(stds))
            agreement_score = max(0.0, min(1.0, 1.0 - (mean_divergence * 2.0)))

            indiv_predictions: dict[str, Any] = {
                "densenet121_standard": {
                    "head_a": {d: float(p_dense_a[i]) for i, d in enumerate(NIH_14_DISEASES)},
                    "head_b_tb": p_dense_b,
                    "head_c_covid": p_dense_c,
                },
                "wsol_specialist": {
                    "head_a": {d: float(p_wsol_a[i]) for i, d in enumerate(NIH_14_DISEASES)},
                    "head_b_tb": p_wsol_b,
                    "head_c_covid": p_wsol_c,
                },
            }
            if out_res is not None:
                indiv_predictions["resnet50"] = {
                    "head_a": {d: float(p_res_a[i]) for i, d in enumerate(NIH_14_DISEASES)},
                    "head_b_tb": p_res_b,
                    "head_c_covid": p_res_c,
                }

            energy_val = float(compute_sigmoid_energy(combined_logits_a).item())
            entropy_val = float(compute_shannon_entropy(torch.from_numpy(prob_a).unsqueeze(0).to(self.device)).item())
            safety_decision = policy.evaluate(
                energy_val, entropy_val, failsafe_enabled=failsafe_enabled
            )

            head_a = {disease: float(prob_a[i]) for i, disease in enumerate(NIH_14_DISEASES)}
            tb_threshold = self._thresholds_for_task(self.thresholds, "head_b").get("threshold", 0.5)
            covid_threshold = self._thresholds_for_task(self.thresholds, "head_c").get("threshold", 0.5)
            head_a_thresholds = self._thresholds_for_task(self.thresholds, "head_a")

            head_b_res = {
                "tb_probability": prob_b,
                "threshold": float(tb_threshold),
                "is_positive": prob_b >= tb_threshold,
            }
            head_c_res = {
                "available": True,
                "covid_probability": prob_c,
                "threshold": covid_threshold,
                "is_positive": prob_c >= covid_threshold,
                "model_is_positive": prob_c >= covid_threshold,
                "clinical_suspicion": prob_c >= covid_threshold,
                "status": "MODEL_THRESHOLD_RESULT",
            }

            if demo:
                head_c_res = retired
                for member in indiv_predictions.values():
                    member.pop("head_c_covid", None)
            clinical_report = self.report_generator.generate(
                predictions_a=head_a,
                thresholds_a=head_a_thresholds,
                head_b_result=head_b_res,
                head_c_result=head_c_res,
                safety_decision=safety_decision,
            )
            elapsed_ms = (time.perf_counter() - request_started_at) * 1000.0

            return {
                "active_model": "ensemble",
                "model_display_name": "Triple-Backbone Consensus Ensemble",
                "head_a_prediction": head_a,
                "head_a_thresholds": {
                    disease: float(head_a_thresholds.get(disease, 0.5))
                    for disease in NIH_14_DISEASES
                },
                "head_b_tb_screening": head_b_res,
                "head_c_covidx": head_c_res,
                "inference_time_ms": round(elapsed_ms, 2),
                "tta_enabled": tta_enabled,
                "passes_executed": 3 if tta_enabled else 1,
                "calibration_temperature": 1.20,
                "ensemble_agreement": round(agreement_score, 4),
                "ensemble_models": participating_models,
                "individual_model_predictions": indiv_predictions,
                "safety": safety_decision.to_dict(),
                "report": clinical_report.to_dict(),
            }

        # ---------------------------------------------------------
        # Branch B: Single Backbone (Standard, ConvNeXt, WSOL, ResNet-50, or AG-MTCNet)
        # ---------------------------------------------------------
        active_key = selected_key
        active_model = self.get_model(active_key)
        display_name = self.model_info.get(active_key, {}).get("name", "Standard Diagnostic CADx")

        start = time.perf_counter()
        with torch.no_grad():
            logits_dict = active_model(standard_tensor)
            outputs = active_model.predict(batch_tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        logits_a = logits_dict["head_a"]

        # 1. 3-Pass TTA Averaging & Temperature Calibration
        prob_a = outputs["head_a"].mean(dim=0).cpu().numpy()
        prob_b = float(outputs["head_b"].mean().item())
        prob_c = self._extract_covid_prob(outputs["head_c"])

        prob_a = self.apply_temperature_scaling(prob_a, temperature=temperature)
        prob_b = float(self.apply_temperature_scaling(prob_b, temperature=temperature))
        prob_c = float(self.apply_temperature_scaling(prob_c, temperature=temperature))

        # 2. Fail-Safe OOD & Uncertainty Evaluation
        energy_val = float(compute_sigmoid_energy(logits_a).item())
        entropy_val = float(compute_shannon_entropy(torch.from_numpy(prob_a).unsqueeze(0).to(self.device)).item())
        safety_decision = policy.evaluate(
            energy_val, entropy_val, failsafe_enabled=failsafe_enabled
        )

        head_a = {disease: float(prob_a[i]) for i, disease in enumerate(NIH_14_DISEASES)}

        head_b_threshold = self._thresholds_for_task(active_thresholds, "head_b").get("threshold", 0.5)
        covid_threshold = self._thresholds_for_task(active_thresholds, "head_c").get("threshold", 0.5)
        head_a_thresholds = self._thresholds_for_task(active_thresholds, "head_a")

        head_b_res = {
            "tb_probability": prob_b,
            "threshold": float(head_b_threshold),
            "is_positive": prob_b >= head_b_threshold,
        }
        model_c_positive = prob_c >= covid_threshold
        in_lung_ratio = None
        guardrail_reasons: list[str] = []
        parenchymal_positive = any(
            head_a.get(disease, 0.0) >= head_a_thresholds.get(disease, 0.45)
            for disease in ("Infiltration", "Consolidation", "Pneumonia")
        )
        if not demo and (is_ag_mtcnet or convnext_gate is not None) and model_c_positive:
            try:
                in_lung_ratio = self._audit_ag_covid_focus(
                    active_model, standard_tensor, source_image
                )
                if in_lung_ratio is None or not math.isfinite(in_lung_ratio) or not 0.0 <= in_lung_ratio <= 1.0:
                    raise ValueError("Lung-energy ratio must be a finite probability")
            except Exception as exc:
                in_lung_ratio = None
                logger.warning("AG-MTCNet lung-energy audit unavailable: %s", exc)
                guardrail_reasons.append("Lung-energy audit unavailable; specialist review required.")
            if in_lung_ratio is not None and in_lung_ratio < 0.80:
                guardrail_reasons.append(
                    f"Only {in_lung_ratio:.1%} of COVID heatmap energy is within the lung mask (<80%)."
                )
            if not parenchymal_positive:
                guardrail_reasons.append(
                    "Head A has no threshold-positive infiltration, consolidation, or pneumonia finding."
                )
        clinical_c_positive = model_c_positive and not guardrail_reasons
        head_c_res = {
            "available": True,
            "status": "EXPLORATORY",
            "covid_probability": prob_c,
            "threshold": covid_threshold,
            "is_positive": clinical_c_positive,
            "model_is_positive": model_c_positive,
            "clinical_suspicion": clinical_c_positive,
            "guardrail_reasons": guardrail_reasons,
            "in_lung_energy_ratio": in_lung_ratio,
        }

        # 3. Grounded Clinical Report (RAG-lite)
        if demo:
            head_c_res = retired
        clinical_report = self.report_generator.generate(
            predictions_a=head_a,
            thresholds_a=head_a_thresholds,
            head_b_result=head_b_res,
            head_c_result=head_c_res,
            safety_decision=safety_decision,
            in_lung_ratio=in_lung_ratio,
            guardrail_reasons=guardrail_reasons,
        )
        elapsed_ms = (time.perf_counter() - request_started_at) * 1000.0

        return {
            "active_model": active_key,
            "model_display_name": display_name,
            "head_a_prediction": head_a,
            "head_a_thresholds": {
                disease: float(head_a_thresholds.get(disease, 0.5))
                for disease in NIH_14_DISEASES
            },
            "head_b_tb_screening": head_b_res,
            "head_c_covidx": head_c_res,
            "inference_time_ms": round(elapsed_ms, 2),
            "tta_enabled": tta_enabled,
            "passes_executed": 3 if tta_enabled else 1,
            "calibration_temperature": temperature,
            "safety": safety_decision.to_dict(),
            "report": clinical_report.to_dict(),
            "in_lung_energy_ratio": in_lung_ratio,
        }

    @staticmethod
    def _image_to_base64(image: np.ndarray, format: str = "PNG") -> str:
        if image.ndim == 2:
            image = np.uint8(np.clip(image, 0, 255))
            pil_img = Image.fromarray(image, mode="L")
        elif image.ndim == 3 and image.shape[2] == 3:
            image = np.uint8(np.clip(image, 0, 255))
            pil_img = Image.fromarray(image, mode="RGB")
        elif image.ndim == 3 and image.shape[2] == 4:
            image = np.uint8(np.clip(image, 0, 255))
            pil_img = Image.fromarray(image, mode="RGBA")
        else:
            raise ValueError(f"Unsupported image shape for base64 encoding: {image.shape}")

        buffer = io.BytesIO()
        pil_img.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def _restore_letterboxed_heatmap(heatmap: np.ndarray, height: int, width: int) -> np.ndarray:
        """Remove the centered validation padding before mapping CAM to the source image."""
        map_h, map_w = heatmap.shape[:2]
        scale = min(map_h / height, map_w / width)
        resized_h = max(1, min(map_h, round(height * scale)))
        resized_w = max(1, min(map_w, round(width * scale)))
        top = (map_h - resized_h) // 2
        left = (map_w - resized_w) // 2
        unpadded = heatmap[top:top + resized_h, left:left + resized_w]
        return cv2.resize(unpadded, (width, height), interpolation=cv2.INTER_LINEAR)

    def explain(
        self,
        image_bytes: bytes,
        target_head: str,
        target_class: int,
        clinical_grounding: bool = True,
        target_disease_name: str = "",
        model_name: str = "standard",
    ) -> dict[str, Any]:
        self.check_and_reload_checkpoints()
        active_key, active_thresholds, is_ag_mtcnet, is_convnext = self._resolve_model_selection(
            model_name, for_explain=True
        )
        started_at = time.perf_counter()
        image = self._decode_uploaded_image(image_bytes)
        image_np = np.array(image)

        # Never let a caller relabel a CAM or select another disease's threshold.
        targets = {"head_a": NIH_14_DISEASES, "head_b": ["Tuberculosis"], "head_c": ["COVID-19"]}
        labels = targets.get(target_head, [])
        if not 0 <= target_class < len(labels):
            raise ValueError("Invalid explanation target")
        if target_disease_name and target_disease_name != labels[target_class]:
            raise ValueError("Explanation target does not match class")
        target_disease_name = labels[target_class]

        if active_key == V5_ID:
            if target_head == "head_c":
                raise ValueError("Head C is retired for this model")
            return self._explain_v5(image_np, target_head, target_class, target_disease_name)

        convnext_gate = getattr(self, "convnext_gate_preprocessor", None) if is_convnext else None
        if active_key == "standard" and getattr(self, "standard_256", False):
            tensor = self._standard_batch(image_np)
        else:
            tensor = self.preprocess(image_bytes, ag_mtcnet=is_ag_mtcnet, bypass_gate=(is_convnext or convnext_gate is not None))
        if convnext_gate is not None:
            tensor = convnext_gate(tensor)
        active_model = self.get_model(active_key)

        # Compute forward pass probability and threshold for target pathology
        with torch.no_grad():
            outputs = active_model(tensor)
            if target_head == "head_a":
                target_prob = float(torch.sigmoid(outputs["head_a"])[0, target_class].item())
                target_thresh = float(self._thresholds_for_task(active_thresholds, "head_a").get(target_disease_name, 0.5))
            elif target_head == "head_b":
                target_prob = float(torch.sigmoid(outputs["head_b"])[0, 0].item())
                target_thresh = float(self._thresholds_for_task(active_thresholds, "head_b").get("threshold", 0.5))
            elif target_head == "head_c":
                target_prob = self._covid_prob_from_logits(outputs["head_c"])
                target_thresh = float(self._thresholds_for_task(active_thresholds, "head_c").get("threshold", 0.5 if is_convnext else 0.70))
        is_target_positive = bool(target_prob >= target_thresh)

        explainer = MultiScaleGradCAMPlusPlus(active_model)
        try:
            cam_class = 2 if target_head == "head_c" and outputs["head_c"].shape[-1] == 3 else target_class
            raw_heatmap = explainer.generate(
                tensor,
                head_name=target_head,
                target_class_idx=cam_class,
                fusion_weights=(0.4, 0.6),
            )
        finally:
            explainer.remove_hooks()

        orig_h, orig_w = image_np.shape[:2]

        raw_heatmap_native = self._restore_letterboxed_heatmap(raw_heatmap, orig_h, orig_w)

        # Generate lung mask from segmenter directly on native image
        mask_source = "morphology"
        mask_warning = (
            "Using approximate morphological lung mask; reported in-lung energy ratio is advisory and unverified."
        )
        if self.dense_unet is not None:
            try:
                lung_mask = self.segmenter._dense_predict_masks([image_np])[0]
                mask_source = "dense_unet"
                mask_warning = ""
            except Exception as exc:
                logger.warning("Dense-UNet segmentation failed; using approximate morphology: %s", exc)
                lung_mask = self.segmenter._morphology_predict_mask(image_np)
                mask_source = "morphology_fallback"
                mask_warning = (
                    "Dense-UNet mask unavailable; using approximate morphological fallback. "
                    "In-lung energy ratio is advisory and unverified."
                )
        else:
            lung_mask = self.segmenter._morphology_predict_mask(image_np)
        if lung_mask.shape != (orig_h, orig_w):
            lung_mask = cv2.resize(
                lung_mask.astype(np.uint8),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            )

        mask_fraction = float(np.mean(lung_mask > 0))
        if mask_source == "dense_unet" and (mask_fraction < 0.01 or mask_fraction > 0.85):
            # An empty/full deep mask would silently erase or misrepresent the CAM.
            # The morphology fallback is approximate and is explicitly disclosed.
            lung_mask = self.segmenter._morphology_predict_mask(image_np)
            mask_source = "morphology_fallback"
            mask_warning = (
                "Dense-UNet mask out of valid anatomical bounds; using approximate morphological fallback. "
                "In-lung energy ratio is advisory and unverified."
            )

        # Build anatomical ROI mask at native resolution
        if target_disease_name.lower() == "cardiomegaly":
            # For Cardiomegaly, include mediastinum / cardiac silhouette between lung fields
            k_close_size = max(15, int(round(min(orig_h, orig_w) * 0.08)))
            if k_close_size % 2 == 0:
                k_close_size += 1
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close_size, k_close_size))
            closed_mask = cv2.morphologyEx(lung_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close)

            k_dilate_size = max(7, int(round(min(orig_h, orig_w) * 0.03)))
            if k_dilate_size % 2 == 0:
                k_dilate_size += 1
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dilate_size, k_dilate_size))
            effective_mask = cv2.dilate(closed_mask, kernel_dilate, iterations=1)
        else:
            # Standard pulmonary pathology: lung mask dilated slightly for pleural space
            k_dilate_size = max(5, int(round(min(orig_h, orig_w) * 0.015)))
            if k_dilate_size % 2 == 0:
                k_dilate_size += 1
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dilate_size, k_dilate_size))
            effective_mask = cv2.dilate(lung_mask.astype(np.uint8), kernel_dilate, iterations=1)

        # Compute in-lung energy ratio using native resolution maps
        in_lung_ratio = self.audit_engine.compute_in_lung_ratio(raw_heatmap_native, effective_mask)

        if clinical_grounding:
            mask_float = (effective_mask > 0).astype(np.float32)
            grounded_heatmap = raw_heatmap_native * mask_float

            # Clinical percentile normalization: highlight intra-lung focal hotspots warmly
            in_lung_vals = grounded_heatmap[effective_mask > 0]
            if in_lung_vals.size > 0 and float(in_lung_vals.max()) > 1e-6:
                h_max = float(np.percentile(in_lung_vals, 99.5))
                if h_max <= 1e-6:
                    h_max = float(in_lung_vals.max())
                grounded_heatmap = np.clip(grounded_heatmap / h_max, 0.0, 1.0)
            else:
                grounded_heatmap = np.zeros_like(grounded_heatmap)
            final_heatmap = grounded_heatmap
            is_grounded = True
        else:
            final_heatmap = raw_heatmap_native
            is_grounded = False

        heatmap_uint8 = np.uint8(np.clip(final_heatmap * 255.0, 0, 255))
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        if clinical_grounding:
            # Zero out background pixels so frontend screen-blend is 100% transparent outside lungs
            heatmap_color[effective_mask == 0] = 0

            # Alpha blend within anatomical mask (both image_np and heatmap_color have identical shape)
            image_float = image_np.astype(np.float32)
            heat_color_float = heatmap_color.astype(np.float32)
            mask_3d = (effective_mask > 0)[:, :, None].astype(np.float32)
            overlay = np.where(
                mask_3d > 0,
                np.clip(image_float * (1.0 - 0.4) + heat_color_float * 0.4, 0, 255).astype(np.uint8),
                image_np,
            )
        else:
            overlay = explainer.overlay_heatmap(image_np, final_heatmap, alpha=0.4)

        # Alpha follows the computed activation; zero activation remains transparent.
        # The original RGB field stays available for older API clients.
        heatmap_rgba = np.dstack((heatmap_color, heatmap_uint8))

        # Multi-scale lesion iso-contour extraction: only for confirmed positive
        # targets under clinical grounding. The contour is constrained to the
        # anatomical ROI mask (effective_mask) so it matches the in-lung audit.
        # Negative targets return an empty contour to avoid drawing false lesions.
        contour_b64 = ""
        contour_rgba_b64 = ""
        lesion_bounding_boxes: list[dict[str, Any]] = []
        lesion_area_ratio = 0.0
        if is_target_positive and clinical_grounding:
            bin_mask, lesions, area_ratio = extract_adaptive_contour(
                heatmap=final_heatmap,
                lung_mask=effective_mask,
                disease_name=target_disease_name,
            )
            contour_overlay = render_contour_overlay(
                img_rgb=image_np,
                bin_mask=bin_mask,
                lesions=lesions,
            )
            contour_b64 = self._image_to_base64(contour_overlay)
            changed = np.any(contour_overlay != image_np, axis=2).astype(np.uint8) * 255
            contour_rgba_b64 = self._image_to_base64(np.dstack((contour_overlay, changed)))
            lesion_bounding_boxes = lesions
            lesion_area_ratio = float(area_ratio)

        audit_pass = bool(in_lung_ratio >= 0.80) if mask_source == "dense_unet" else None
        if model_name.lower() == "ensemble":
            # The localization model is a proxy, not an explanation of the vote.
            audit_pass = None
            mask_warning = ("WSOL localization only. Ensemble attribution is unverified. " + mask_warning).strip()

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        logger.info(
            "explain head=%s class=%s positive=%s grounded=%s lesions=%d latency=%.1fms",
            target_head,
            target_class,
            is_target_positive,
            is_grounded,
            len(lesion_bounding_boxes),
            elapsed_ms,
        )

        return {
            "active_model": active_key,
            "heatmap_base64": self._image_to_base64(heatmap_color),
            "heatmap_rgba_base64": self._image_to_base64(heatmap_rgba),
            "heatmap_has_activation": bool(np.any(heatmap_uint8)),
            "overlay_base64": self._image_to_base64(overlay),
            "contour_base64": contour_b64,
            "contour_rgba_base64": contour_rgba_b64,
            "lesion_bounding_boxes": lesion_bounding_boxes,
            "lesion_area_ratio": lesion_area_ratio,
            "cam_resolution": (
                "32x32 fused (stage3+stage4)"
                if active_key == "convnext_tiny"
                else "16x16 fused (denseblock3+denseblock4)"
                if active_key == "standard" and getattr(self, "standard_256", False)
                else "32x32 fused (denseblock3+denseblock4)"
            ),
            "target_head": target_head,
            "target_class": target_class,
            "target_disease_name": target_disease_name,
            "target_probability": round(target_prob, 4),
            "target_threshold": round(target_thresh, 4),
            "is_target_positive": is_target_positive,
            "in_lung_energy_ratio": round(float(in_lung_ratio), 4),
            "audit_pass": audit_pass,
            "is_grounded": is_grounded,
            "mask_source": mask_source,
            "mask_warning": mask_warning,
        }

    def audit(self, image_bytes: bytes) -> dict[str, Any]:
        image = self._decode_uploaded_image(image_bytes)
        image_np = np.array(image)
        tensor = self._standard_batch(image_np) if self.standard_256 else self.preprocess(image_bytes)

        explainer = GradCAMExplainer(self.model)
        engine = ShortcutAuditEngine(self.segmenter)
        try:
            result = engine.audit_sample(
                model=self.model,
                explainer=explainer,
                img_tensor=tensor,
                original_img=image_np,
                head_name="head_c",
                target_class_idx=0,
            )
        finally:
            explainer.remove_hooks()

        lung_mask = result["lung_mask"]
        if lung_mask.max() <= 1:
            lung_mask_img = np.uint8(np.clip(lung_mask * 255, 0, 255))
        else:
            lung_mask_img = np.uint8(np.clip(lung_mask, 0, 255))

        return {
            "in_lung_energy_ratio": float(result["in_lung_ratio"]),
            "pass_80_percent": bool(result["pass_80_percent"]),
            "lung_mask_base64": self._image_to_base64(lung_mask_img),
        }
