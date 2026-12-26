"""Unified 1-Head multi-dataset architecture (v2) excluding COVIDx Head C.

Combines NIH ChestX-ray14 (14 labels) and Tuberculosis (1 label) inside one
shared 15-class clinical label space trained with Partial-Label Asymmetric Loss
(masked strictly over observed annotations per dataset). Also provides:
- LayerCAM (32x32 high-resolution activation localization for small lesions)
- Calibration & PR metrics (AUROC, AUPRC, ECE, Brier)
- Precision-constrained threshold fitting (fixes rare-class Youden FP spikes)
- Validation-learned ensemble weight optimization (replaces manual 0.5/0.5)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

UNIFIED_15_CLASSES: tuple[str, ...] = (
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
    "Tuberculosis",
)

CLINICAL_TIERS: dict[str, str] = {
    "Atelectasis": "core",
    "Cardiomegaly": "core",
    "Effusion": "core",
    "Mass": "core",
    "Nodule": "core",
    "Pneumothorax": "core",
    "Infiltration": "airspace",
    "Consolidation": "airspace",
    "Pneumonia": "airspace",
    "Edema": "research",
    "Emphysema": "research",
    "Fibrosis": "research",
    "Pleural_Thickening": "research",
    "Hernia": "research",
    "Tuberculosis": "screening",
}

NIH_TO_UNIFIED: dict[str, int] = {name: i for i, name in enumerate(UNIFIED_15_CLASSES[:14])}
TB_TO_UNIFIED: dict[str, int] = {"Tuberculosis": 14}
CHEXPERT_TO_UNIFIED: dict[str, int] = {
    "Atelectasis": 0,
    "Cardiomegaly": 1,
    "Pleural Effusion": 2,
    "Lung Lesion": 5,
    "Pneumonia": 6,
    "Pneumothorax": 7,
    "Consolidation": 8,
    "Edema": 9,
}
VINDR_TO_UNIFIED: dict[str, int] = {
    "Atelectasis": 0,
    "Cardiomegaly": 1,
    "Pleural effusion": 2,
    "Effusion": 2,
    "Infiltration": 3,
    "Lung tumor": 4,
    "Mass": 4,
    "Nodule/Mass": 5,
    "Nodule": 5,
    "Pneumonia": 6,
    "Pneumothorax": 7,
    "Consolidation": 8,
    "Pulmonary fibrosis": 11,
    "Fibrosis": 11,
    "Pleural thickening": 12,
    "Pleural_Thickening": 12,
    "Tuberculosis": 14,
}


def encode_chexpert_row(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Encode a CheXpert CSV row using strict U-Ignore masking.

    - ``1.0`` -> ``(target=1.0, mask=1.0)``
    - ``0.0`` -> ``(target=0.0, mask=1.0)``
    - ``-1.0`` (uncertain), ``NaN``, blank, or invalid -> ``(target=0.0, mask=0.0)``
    - Unmapped classes remain ``(target=0.0, mask=0.0)``.
    """
    target = np.zeros(len(UNIFIED_15_CLASSES), dtype=np.float32)
    label_mask = np.zeros(len(UNIFIED_15_CLASSES), dtype=np.float32)
    for col, cls_idx in CHEXPERT_TO_UNIFIED.items():
        raw = row.get(col)
        if raw is None or isinstance(raw, (bool, np.bool_)):
            continue
        if isinstance(raw, str) and not raw.strip():
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if not np.isfinite(val):
            continue
        if val == 1.0:
            target[cls_idx] = 1.0
            label_mask[cls_idx] = 1.0
        elif val == 0.0:
            target[cls_idx] = 0.0
            label_mask[cls_idx] = 1.0
    return target, label_mask


class PartialLabelAsymmetricLoss(nn.Module):
    """Asymmetric Focal Loss computed strictly over observed label entries."""

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, label_mask: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape or logits.shape != label_mask.shape:
            raise ValueError(
                f"Shape mismatch: logits={tuple(logits.shape)}, targets={tuple(targets.shape)}, mask={tuple(label_mask.shape)}"
            )
        # eps=1e-8 underflows in fp16, so even a masked log(0) can poison the batch.
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        mask = (label_mask > 0).to(logits.dtype)
        denom = mask.sum().clamp(min=1.0)

        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos
        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))

        pt0 = xs_pos * targets
        pt1 = xs_neg * (1.0 - targets)
        pt = pt0 + pt1
        one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
        one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)

        per_entry = -(los_pos + los_neg) * one_sided_w * mask
        return per_entry.sum() / denom


class UnifiedChestXrayNet(nn.Module):
    """Single-head 15-class CXR classifier supporting CNN or linear probing."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        num_classes: int = len(UNIFIED_15_CLASSES),
        pretrained: bool = False,
        dropout: float = 0.2,
        linear_probe: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = int(num_classes)
        self.linear_probe = bool(linear_probe)

        if backbone == "densenet121":
            from torchvision import models

            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            net = models.densenet121(weights=weights)
            self.encoder = net.features
            feat_dim = net.classifier.in_features
            self._is_timm = False
        elif backbone == "convnext_tiny":
            import timm

            self.encoder = timm.create_model(
                "convnext_tiny",
                pretrained=pretrained,
                num_classes=0,
                global_pool="",
            )
            feat_dim = int(self.encoder.num_features)
            self._is_timm = True
        else:
            raise ValueError(f"Unsupported backbone for UnifiedChestXrayNet: {backbone}")

        if self.linear_probe:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.norm = nn.LayerNorm(feat_dim, elementwise_affine=False)
        self.drop = nn.Dropout(p=float(dropout))
        self.head = nn.Linear(feat_dim, self.num_classes)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.linear_probe:
            self.encoder.eval()  # freeze batch statistics and stochastic depth too
        return self

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self._is_timm:
            return self.encoder.forward_features(x)
        return torch.relu(self.encoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.forward_features(x)
        pooled = self.pool(fmap).flatten(1)
        normed = self.norm(pooled)
        return self.head(self.drop(normed))


def compute_layercam(activations: torch.Tensor, gradients: torch.Tensor, eps: float = 1e-8) -> np.ndarray:
    """Compute LayerCAM heatmap (ReLU(grad) * activation) for high-res 32x32 localization."""
    if activations.shape != gradients.shape:
        raise ValueError(f"Shape mismatch: act={tuple(activations.shape)}, grad={tuple(gradients.shape)}")
    act = activations.detach().float()
    grad = gradients.detach().float()
    if act.ndim == 4:
        act = act[0]
        grad = grad[0]
    if act.ndim != 3:
        raise ValueError(f"Expected 3D or 4D feature maps, got shape {tuple(activations.shape)}")
    cam = (torch.relu(grad) * act).sum(dim=0)
    cam = torch.relu(cam)
    cam_min = cam.min()
    cam_max = cam.max()
    denom = (cam_max - cam_min).clamp(min=eps)
    norm = ((cam - cam_min) / denom).cpu().numpy()
    return norm.astype(np.float32)


def _binary_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def compute_calibration_and_pr_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, Expected Calibration Error (ECE), and Brier score."""
    from sklearn.metrics import average_precision_score

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays of identical shape")

    brier = float(np.mean((yp - yt) ** 2))
    auroc = _binary_auroc(yt, yp)
    auprc = float(average_precision_score(yt, yp)) if len(np.unique(yt)) >= 2 else float("nan")

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(yt.size)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            sel = (yp >= lo) & (yp <= hi)
        else:
            sel = (yp >= lo) & (yp < hi)
        if np.any(sel):
            conf = float(np.mean(yp[sel]))
            acc = float(np.mean(yt[sel]))
            ece += (float(np.sum(sel)) / n) * abs(acc - conf)

    return {
        "auroc": round(auroc, 6) if np.isfinite(auroc) else float("nan"),
        "auprc": round(auprc, 6) if np.isfinite(auprc) else float("nan"),
        "ece": round(float(ece), 6),
        "brier": round(brier, 6),
    }


def fit_precision_constrained_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.25,
) -> dict[str, float]:
    """Pick threshold maximizing recall subject to precision >= min_precision (fallback: max F1)."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays of identical shape")
    if int(yt.sum()) == 0:
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0, "constraint_met": 0.0}

    from sklearn.metrics import precision_recall_curve

    # Include rare positives above the 99th percentile and preserve exact cutoffs.
    precision, recall, thresholds = precision_recall_curve(yt, yp)
    precision, recall = precision[:-1], recall[:-1]
    f1_scores = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    eligible = np.flatnonzero(precision >= min_precision)
    if eligible.size:
        idx = max(eligible, key=lambda i: (recall[i], f1_scores[i]))
    else:
        idx = int(np.argmax(f1_scores))
    return {
        "threshold": float(thresholds[idx]),
        "precision": round(float(precision[idx]), 6),
        "recall": round(float(recall[idx]), 6),
        "f1": round(float(f1_scores[idx]), 6),
        "constraint_met": float(eligible.size > 0),
    }


def fit_validation_ensemble_weights(
    val_probs_list: list[np.ndarray],
    val_targets: np.ndarray,
    steps: int = 20,
) -> dict[str, Any]:
    """Learn non-negative simplex ensemble weights strictly on validation AUROC."""
    if not val_probs_list:
        raise ValueError("val_probs_list cannot be empty")
    m = len(val_probs_list)
    probs = [np.asarray(p, dtype=np.float64) for p in val_probs_list]
    y = np.asarray(val_targets, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
        probs = [p[:, None] if p.ndim == 1 else p for p in probs]

    if y.ndim != 2 or any(p.shape != y.shape for p in probs):
        raise ValueError("Validation predictions and targets must have identical shapes")
    if steps < 1 or not any(np.unique(col).size == 2 for col in y.T):
        raise ValueError("Require positive steps and a validation class with both outcomes")
    if not all(np.isfinite(arr).all() for arr in [y, *probs]):
        raise ValueError("Non-finite ensemble inputs")

    def score_weights(w: np.ndarray) -> float:
        blend = sum(wi * pi for wi, pi in zip(w, probs))
        aucs = []
        for c in range(y.shape[1]):
            auc = _binary_auroc(y[:, c], blend[:, c])
            if np.isfinite(auc):
                aucs.append(auc)
        return float(np.mean(aucs)) if aucs else float("nan")

    if m == 1:
        return {"weights": [1.0], "val_macro_auroc": round(score_weights(np.array([1.0])), 6)}

    if m == 2:
        best_w = np.array([0.5, 0.5])
        best_s = -1.0
        for a in np.linspace(0.0, 1.0, int(steps) + 1):
            w = np.array([a, 1.0 - a])
            s = score_weights(w)
            if np.isfinite(s) and s > best_s:
                best_s = s
                best_w = w
        return {"weights": [round(float(x), 6) for x in best_w], "val_macro_auroc": round(best_s, 6)}

    # Coordinate search on simplex for m >= 3 models
    w = np.full(m, 1.0 / m, dtype=np.float64)
    best_s = score_weights(w)
    for delta in (0.2, 0.1, 0.05):
        improved = True
        while improved:
            improved = False
            for i in range(m):
                for j in range(m):
                    if i == j or w[j] < delta:
                        continue
                    cand = w.copy()
                    cand[i] += delta
                    cand[j] -= delta
                    s = score_weights(cand)
                    if np.isfinite(s) and s > best_s + 1e-7:
                        best_s = s
                        w = cand
                        improved = True
    w = w / w.sum()
    return {"weights": [round(float(x), 6) for x in w], "val_macro_auroc": round(best_s, 6)}
