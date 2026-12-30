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

from collections.abc import Sequence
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


def _sigmoid_clip(logits: np.ndarray, clip: float = 30.0) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -clip, clip)))


def _binary_nll(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-7) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))


def fit_per_class_platt_calibration(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_mask: np.ndarray,
    l2_reg: float = 0.05,
    class_names: tuple[str, ...] = UNIFIED_15_CLASSES,
) -> dict[str, dict[str, Any]]:
    """Fit L2-regularized per-class logistic (Platt) calibration strictly on validation data.

    Models ``p = sigmoid(a * z + b)`` per class minimizing
    ``NLL(a, b) + l2_reg * ((a - 1.0)^2 + b^2)`` over observed entries (``val_mask > 0``).
    Unobserved or single-class columns fall back to identity ``(a=1.0, b=0.0, fitted=False)``.
    """
    from scipy.optimize import minimize

    z_all = np.asarray(val_logits, dtype=np.float64)
    y_all = np.asarray(val_targets, dtype=np.float64)
    m_all = np.asarray(val_mask, dtype=np.float64)
    if z_all.shape != y_all.shape or z_all.shape != m_all.shape or z_all.ndim != 2:
        raise ValueError("val_logits, val_targets, and val_mask must be 2D arrays of identical shape")
    if z_all.shape[1] != len(class_names):
        raise ValueError(f"Expected {len(class_names)} columns, got {z_all.shape[1]}")
    if not np.isfinite(l2_reg) or l2_reg < 0.0:
        raise ValueError("l2_reg must be finite and non-negative")
    if not np.isfinite(m_all).all():
        raise ValueError("Non-finite validation mask")

    params: dict[str, dict[str, Any]] = {}
    for c, name in enumerate(class_names):
        valid = m_all[:, c] > 0
        zc = z_all[valid, c]
        yc = y_all[valid, c]
        if not np.isfinite(zc).all() or not np.isin(yc, [0, 1]).all():
            raise ValueError(f"Invalid observed logits or binary targets for {name}")
        if zc.size == 0:
            params[name] = {
                "a": 1.0,
                "b": 0.0,
                "val_n": int(zc.size),
                "val_positives": 0,
                "val_nll_before": None,
                "val_nll_after": None,
                "fitted": False,
            }
            continue
        pos = int(np.sum(yc >= 0.5))
        nll_before = _binary_nll(yc, _sigmoid_clip(zc))
        if len(np.unique(yc)) < 2:
            params[name] = {
                "a": 1.0,
                "b": 0.0,
                "val_n": int(zc.size),
                "val_positives": pos,
                "val_nll_before": round(nll_before, 6),
                "val_nll_after": round(nll_before, 6),
                "fitted": False,
            }
            continue

        def objective(ab: np.ndarray, _zc: np.ndarray = zc, _yc: np.ndarray = yc) -> float:
            a, b = float(ab[0]), float(ab[1])
            p = _sigmoid_clip(a * _zc + b)
            reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
            return _binary_nll(_yc, p) + reg

        res = minimize(
            objective,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.05, 10.0), (-10.0, 10.0)],
        )
        if not res.success or not np.isfinite(res.x).all() or not np.isfinite(res.fun):
            raise RuntimeError(f"Platt fit failed for {name}: {res.message}")
        a_opt, b_opt = float(res.x[0]), float(res.x[1])
        nll_after = _binary_nll(yc, _sigmoid_clip(a_opt * zc + b_opt))
        params[name] = {
            "a": round(a_opt, 6),
            "b": round(b_opt, 6),
            "val_n": int(zc.size),
            "val_positives": pos,
            "val_nll_before": round(nll_before, 6),
            "val_nll_after": round(nll_after, 6),
            "fitted": True,
        }
    return params


def apply_per_class_platt(
    logits: np.ndarray,
    params: dict[str, dict[str, Any]],
    class_names: tuple[str, ...] = UNIFIED_15_CLASSES,
) -> np.ndarray:
    """Apply per-class logistic calibration parameters ``sigmoid(a * z + b)``."""
    z_all = np.asarray(logits, dtype=np.float64)
    if z_all.ndim != 2 or z_all.shape[1] != len(class_names):
        raise ValueError(f"Expected 2D logits with {len(class_names)} columns, got {z_all.shape}")
    out = np.empty_like(z_all, dtype=np.float64)
    for c, name in enumerate(class_names):
        entry = params.get(name, {})
        a = float(entry.get("a", 1.0))
        b = float(entry.get("b", 0.0))
        if not np.isfinite([a, b]).all() or not np.isfinite(z_all[:, c]).all():
            raise ValueError(f"Non-finite Platt inputs for {name}")
        out[:, c] = _sigmoid_clip(a * z_all[:, c] + b)
    return out


def _confusion_metrics(yt: np.ndarray, yp: np.ndarray, thr: float) -> dict[str, Any]:
    pred = yp >= thr
    tp = int(np.sum(pred & (yt == 1)))
    fp = int(np.sum(pred & (yt == 0)))
    fn = int(np.sum((~pred) & (yt == 1)))
    tn = int(np.sum((~pred) & (yt == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "threshold": float(thr),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "specificity": round(float(spec), 6),
        "f1": round(float(f1), 6),
    }


def fit_dual_operating_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    triage_min_recall: float = 0.90,
    confirm_min_ppv: float = 0.70,
    confirm_min_spec: float = 0.98,
    min_val_positives: int = 20,
) -> dict[str, Any]:
    """Fit high-sensitivity triage and high-specificity confirmation thresholds on validation data."""
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays of identical shape")
    if not np.isin(yt, [0, 1]).all() or not ((yp >= 0) & (yp <= 1)).all():
        raise ValueError("Expected binary targets and finite probabilities in [0, 1]")
    if min_val_positives < 1 or not all(0 <= x <= 1 for x in (triage_min_recall, confirm_min_ppv, confirm_min_spec)):
        raise ValueError("Invalid operating-point constraints")

    pos = int(np.sum(yt == 1))
    if pos == 0 or int(np.sum(yt == 0)) == 0:
        return {
            "val_positives": pos,
            "triage": {"eligible": False, "constraint_met": False, **_confusion_metrics(yt, yp, 0.5)},
            "confirm": {"eligible": False, "constraint_met": False, **_confusion_metrics(yt, yp, 0.5)},
        }

    # A quantile grid can skip the only feasible cutoff for a sparse class.
    candidates = np.unique(np.r_[0.0, yp, 1.0])

    best_triage: tuple[tuple[float, float, float], dict[str, Any]] | None = None
    best_triage_fallback: tuple[tuple[float, float], dict[str, Any]] | None = None
    best_confirm: tuple[tuple[float, float, float], dict[str, Any]] | None = None
    best_confirm_fallback: tuple[tuple[float, float], dict[str, Any]] | None = None

    for thr in candidates:
        m = _confusion_metrics(yt, yp, float(thr))
        recall = m["tp"] / pos
        precision = m["tp"] / max(1, m["tp"] + m["fp"])
        specificity = m["tn"] / (yt.size - pos)
        if recall >= triage_min_recall:
            key = (specificity, precision, float(thr))
            if best_triage is None or key > best_triage[0]:
                best_triage = (key, m)
        fb_t = (m["f1"], m["specificity"])
        if best_triage_fallback is None or fb_t > best_triage_fallback[0]:
            best_triage_fallback = (fb_t, m)

        if pos >= min_val_positives:
            if m["tp"] > 0 and precision >= confirm_min_ppv and specificity >= confirm_min_spec:
                key_c = (recall, precision, float(thr))
                if best_confirm is None or key_c > best_confirm[0]:
                    best_confirm = (key_c, m)
            if specificity >= confirm_min_spec:
                fb_c = (m["precision"], m["recall"])
                if best_confirm_fallback is None or fb_c > best_confirm_fallback[0]:
                    best_confirm_fallback = (fb_c, m)

    triage_out = (
        {"eligible": True, "constraint_met": True, **best_triage[1]}
        if best_triage is not None
        else {"eligible": True, "constraint_met": False, **best_triage_fallback[1]}
    )

    if pos < min_val_positives:
        confirm_out = {
            "eligible": False,
            "constraint_met": False,
            "reason": f"val_positives={pos} < min_val_positives={min_val_positives}",
            **_confusion_metrics(yt, yp, 1.0),
        }
    elif best_confirm is not None:
        confirm_out = {"eligible": True, "constraint_met": True, **best_confirm[1]}
    elif best_confirm_fallback is not None:
        confirm_out = {"eligible": False, "constraint_met": False, "reason": "ppv_target_unmet_at_spec", **best_confirm_fallback[1]}
    else:
        confirm_out = {"eligible": False, "constraint_met": False, "reason": "no_threshold_met_spec", **_confusion_metrics(yt, yp, 1.0)}

    return {
        "val_positives": pos,
        "triage": triage_out,
        "confirm": confirm_out,
    }


def compute_alert_burden(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float | None],
    mask: np.ndarray,
    class_names: tuple[str, ...] = UNIFIED_15_CLASSES,
) -> dict[str, Any]:
    """Measure image-level false-alert burden across observed classes (threshold=None disables alerts)."""
    yt_all = np.asarray(y_true)
    yp_all = np.asarray(y_prob, dtype=np.float64)
    m_all = np.asarray(mask, dtype=np.float64)
    if yt_all.shape != yp_all.shape or yt_all.shape != m_all.shape or yt_all.ndim != 2:
        raise ValueError("y_true, y_prob, and mask must be 2D arrays of identical shape")
    if yt_all.shape[1] != len(class_names):
        raise ValueError(f"Expected {len(class_names)} columns, got {yt_all.shape[1]}")

    n_imgs = int(yt_all.shape[0])
    if not n_imgs or not np.isfinite(m_all).all():
        raise ValueError("Expected non-empty inputs and a finite mask")
    obs_cols = [c for c in range(len(class_names)) if bool(np.all(m_all[:, c] > 0))]
    if not np.isin(yt_all[:, obs_cols], [0, 1]).all():
        raise ValueError("Expected binary observed targets")
    if not obs_cols:
        raise ValueError("No globally observed classes available for alert-burden calculation")

    pred_matrix = np.zeros_like(yt_all, dtype=bool)
    per_class: dict[str, dict[str, Any]] = {}
    total_tp = 0
    total_fp = 0
    total_preds = 0
    active_classes = 0

    for c in obs_cols:
        name = class_names[c]
        thr_raw = thresholds.get(name)
        if thr_raw is None:
            per_class[name] = {"active": False, "threshold": None, "tp": 0, "fp": 0, "fn": int(np.sum(yt_all[:, c] == 1)), "tn": int(np.sum(yt_all[:, c] == 0))}
            continue
        thr = float(thr_raw)
        if not 0 <= thr <= 1 or not ((yp_all[:, c] >= 0) & (yp_all[:, c] <= 1)).all():
            raise ValueError(f"Invalid threshold or probabilities for {name}")
        active_classes += 1
        cm = _confusion_metrics(yt_all[:, c], yp_all[:, c], thr)
        pred_matrix[:, c] = yp_all[:, c] >= thr
        total_tp += cm["tp"]
        total_fp += cm["fp"]
        total_preds += cm["tp"] + cm["fp"]
        per_class[name] = {"active": True, **cm}

    obs_yt = yt_all[:, obs_cols]
    obs_pred = pred_matrix[:, obs_cols]
    neg_img_mask = np.sum(obs_yt == 1, axis=1) == 0
    n_neg = int(np.sum(neg_img_mask))
    neg_alert = int(np.sum(np.any(obs_pred[neg_img_mask], axis=1))) if n_neg > 0 else 0
    any_fp = int(np.sum(np.any(obs_pred & (obs_yt == 0), axis=1)))

    return {
        "total_images": n_imgs,
        "observed_classes": len(obs_cols),
        "active_classes": active_classes,
        "total_positive_preds": total_preds,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "images_with_any_fp": any_fp,
        "negative_images": n_neg,
        "negative_images_with_alert": neg_alert,
        "negative_image_alert_rate": round(float(neg_alert / n_neg), 6) if n_neg > 0 else None,
        "per_class": per_class,
    }


class SpatialLesionHead(nn.Module):
    """Lightweight multi-scale 32x32 spatial lesion decoder for box-guided localization."""

    def __init__(self, c32: int = 384, c16: int = 768, num_classes: int = len(UNIFIED_15_CLASSES)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(int(c32) + int(c16), 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, int(num_classes), kernel_size=1),
        )

    def forward(self, f32: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        up16 = nn.functional.interpolate(f16, size=f32.shape[-2:], mode="bilinear", align_corners=False)
        return self.net(torch.cat([f32, up16], dim=1))


class UnifiedLocalizationNet(nn.Module):
    """ConvNeXt-Tiny classifier paired with a 32x32 semi-supervised SpatialLesionHead."""

    def __init__(
        self,
        num_classes: int = len(UNIFIED_15_CLASSES),
        pretrained: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.classifier = UnifiedChestXrayNet(
            backbone="convnext_tiny",
            num_classes=self.num_classes,
            pretrained=pretrained,
            dropout=dropout,
            linear_probe=False,
        )
        fi = getattr(self.classifier.encoder, "feature_info", None)
        if hasattr(fi, "channels"):
            c32 = int(fi.channels()[2])
        elif isinstance(fi, list) and len(fi) > 2 and isinstance(fi[2], dict) and "num_chs" in fi[2]:
            c32 = int(fi[2]["num_chs"])
        else:
            c32 = 384
        c16 = int(self.classifier.encoder.num_features)
        self.spatial_head = SpatialLesionHead(c32=c32, c16=c16, num_classes=self.num_classes)

    def load_classifier_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> Any:
        return self.classifier.load_state_dict(state_dict, strict=strict)

    def forward_multiscale(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.classifier.encoder
        h = enc.stem(x)
        h = enc.stages[0](h)
        h = enc.stages[1](h)
        f32 = enc.stages[2](h)
        f16 = enc.stages[3](f32)
        if hasattr(enc, "norm_pre") and enc.norm_pre is not None:
            f16 = enc.norm_pre(f16)
        return f32, f16

    def forward(self, x: torch.Tensor, return_spatial: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        f32, f16 = self.forward_multiscale(x)
        pooled = self.classifier.pool(f16).flatten(1)
        normed = self.classifier.norm(pooled)
        cls_logits = self.classifier.head(self.classifier.drop(normed))
        if not return_spatial:
            return cls_logits
        return cls_logits, self.spatial_head(f32, f16)


def rasterize_boxes_to_grid(
    norm_boxes: list[tuple[float, float, float, float, int]],
    num_classes: int = len(UNIFIED_15_CLASSES),
    grid_size: int = 32,
) -> np.ndarray:
    """Rasterize normalized [0, 1] (x1, y1, x2, y2, cls_idx) boxes onto a binary [C, G, G] mask."""
    mask = np.zeros((int(num_classes), int(grid_size), int(grid_size)), dtype=np.float32)
    g = int(grid_size)
    for x1, y1, x2, y2, cls_idx in norm_boxes:
        if not np.isfinite((x1, y1, x2, y2, cls_idx)).all():
            continue
        c = int(cls_idx)
        if not (0 <= c < num_classes):
            continue
        bx1, bx2 = float(np.clip(x1, 0.0, 1.0)), float(np.clip(x2, 0.0, 1.0))
        by1, by2 = float(np.clip(y1, 0.0, 1.0)), float(np.clip(y2, 0.0, 1.0))
        if bx2 <= bx1 or by2 <= by1:
            continue
        ix1 = int(np.clip(np.floor(bx1 * g), 0, g - 1))
        ix2 = int(np.clip(np.ceil(bx2 * g), ix1 + 1, g))
        iy1 = int(np.clip(np.floor(by1 * g), 0, g - 1))
        iy2 = int(np.clip(np.ceil(by2 * g), iy1 + 1, g))
        mask[c, iy1:iy2, ix1:ix2] = 1.0
    return mask


class MultiscaleFPNSpatialHead(nn.Module):
    """Top-down 64x64 multiscale FPN lesion decoder (128+64+32+16 -> 64x64).

    Provides 4x the spatial cell density of the 32x32 NB16 head (8px/cell vs 16px/cell
    at 512x512 input) to sharpen localization of small nodules and thin pleural plaques
    while retaining global thoracic context from stage 3.
    """

    def __init__(
        self,
        c128: int = 96,
        c64: int = 192,
        c32: int = 384,
        c16: int = 768,
        num_classes: int = len(UNIFIED_15_CLASSES),
        fpn_dim: int = 128,
    ) -> None:
        super().__init__()
        d = int(fpn_dim)
        self.lat16 = nn.Conv2d(int(c16), d, kernel_size=1, bias=False)
        self.lat32 = nn.Conv2d(int(c32), d, kernel_size=1, bias=False)
        self.lat64 = nn.Conv2d(int(c64), d, kernel_size=1, bias=False)
        self.lat128 = nn.Sequential(
            nn.Conv2d(int(c128), d, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        self.fuse32 = nn.Sequential(
            nn.Conv2d(d, d, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        self.fuse64 = nn.Sequential(
            nn.Conv2d(d * 2, d, kernel_size=1, bias=False),
            nn.GroupNorm(8, d),
            nn.GELU(),
            # Depthwise-separable spatial refinement block for sharp small-lesion boundaries
            nn.Conv2d(d, d, kernel_size=3, padding=1, groups=d, bias=False),
            nn.Conv2d(d, d, kernel_size=1, bias=False),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        self.out_conv = nn.Conv2d(d, int(num_classes), kernel_size=1)

    def forward(
        self,
        f128: torch.Tensor,
        f64: torch.Tensor,
        f32: torch.Tensor,
        f16: torch.Tensor,
    ) -> torch.Tensor:
        p16_up = nn.functional.interpolate(
            self.lat16(f16), size=f32.shape[-2:], mode="bilinear", align_corners=False
        )
        p32 = self.fuse32(self.lat32(f32) + p16_up)
        p32_up = nn.functional.interpolate(
            p32, size=f64.shape[-2:], mode="bilinear", align_corners=False
        )
        p64_base = self.lat64(f64) + p32_up
        p128_down = self.lat128(f128)
        if p128_down.shape[-2:] != f64.shape[-2:]:
            p128_down = nn.functional.interpolate(
                p128_down, size=f64.shape[-2:], mode="bilinear", align_corners=False
            )
        fused = self.fuse64(torch.cat([p64_base, p128_down], dim=1))
        return self.out_conv(fused)


class UnifiedFPNLocalizationNet(nn.Module):
    """ConvNeXt-Tiny classifier paired with a 64x64 MultiscaleFPNSpatialHead."""

    def __init__(
        self,
        num_classes: int = len(UNIFIED_15_CLASSES),
        pretrained: bool = False,
        dropout: float = 0.2,
        fpn_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.classifier = UnifiedChestXrayNet(
            backbone="convnext_tiny",
            num_classes=self.num_classes,
            pretrained=pretrained,
            dropout=dropout,
            linear_probe=False,
        )
        fi = getattr(self.classifier.encoder, "feature_info", None)

        def _stage_ch(idx: int, fallback: int) -> int:
            if hasattr(fi, "channels"):
                return int(fi.channels()[idx])
            if isinstance(fi, list) and len(fi) > idx and isinstance(fi[idx], dict) and "num_chs" in fi[idx]:
                return int(fi[idx]["num_chs"])
            return fallback

        c128 = _stage_ch(0, 96)
        c64 = _stage_ch(1, 192)
        c32 = _stage_ch(2, 384)
        c16 = int(self.classifier.encoder.num_features)
        self.spatial_head = MultiscaleFPNSpatialHead(
            c128=c128, c64=c64, c32=c32, c16=c16, num_classes=self.num_classes, fpn_dim=fpn_dim
        )

    def load_classifier_from_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Warm-start classifier strictly from either UnifiedChestXrayNet or NB16 UnifiedLocalizationNet."""
        if any(k.startswith("classifier.") for k in state_dict):
            cls_state = {
                k[len("classifier.") :]: v
                for k, v in state_dict.items()
                if k.startswith("classifier.")
            }
        else:
            cls_state = dict(state_dict)
        self.classifier.load_state_dict(cls_state, strict=True)

    def forward_pyramid(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.classifier.encoder
        h = enc.stem(x)
        f128 = enc.stages[0](h)
        f64 = enc.stages[1](f128)
        f32 = enc.stages[2](f64)
        f16 = enc.stages[3](f32)
        if hasattr(enc, "norm_pre") and enc.norm_pre is not None:
            f16 = enc.norm_pre(f16)
        return f128, f64, f32, f16

    def forward(
        self, x: torch.Tensor, return_spatial: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        f128, f64, f32, f16 = self.forward_pyramid(x)
        pooled = self.classifier.pool(f16).flatten(1)
        normed = self.classifier.norm(pooled)
        cls_logits = self.classifier.head(self.classifier.drop(normed))
        if not return_spatial:
            return cls_logits
        return cls_logits, self.spatial_head(f128, f64, f32, f16)


class MaskedBoxDiceFocalLoss(nn.Module):
    """Box-guided spatial Focal BCE + positive-class Soft Dice loss masked per image/class."""

    def __init__(
        self,
        gamma: float = 2.0,
        dice_weight: float = 0.5,
        eps: float = 1e-6,
        class_weights: list[float] | tuple[float, ...] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.dice_weight = float(dice_weight)
        self.eps = float(eps)
        if class_weights is not None:
            cw = torch.as_tensor(class_weights, dtype=torch.float32)
            if cw.ndim != 1 or not torch.isfinite(cw).all() or (cw <= 0).any():
                raise ValueError("class_weights must be a finite positive 1D tensor/sequence.")
            self.register_buffer("class_weights", cw)
        else:
            self.register_buffer("class_weights", None)

    def forward(
        self,
        spatial_logits: torch.Tensor,
        box_targets: torch.Tensor,
        box_mask: torch.Tensor,
    ) -> torch.Tensor:
        if spatial_logits.shape != box_targets.shape:
            raise ValueError(f"Shape mismatch: logits={tuple(spatial_logits.shape)}, targets={tuple(box_targets.shape)}")
        if box_mask.ndim != 2 or box_mask.shape != spatial_logits.shape[:2]:
            raise ValueError(f"box_mask must have shape {tuple(spatial_logits.shape[:2])}, got {tuple(box_mask.shape)}")

        logits = spatial_logits.float()
        targets = box_targets.float()
        m = (box_mask > 0).float()
        if self.class_weights is not None:
            if self.class_weights.numel() != logits.shape[1]:
                raise ValueError(
                    f"class_weights length {self.class_weights.numel()} != num_classes {logits.shape[1]}"
                )
            cw = self.class_weights.to(device=logits.device, dtype=torch.float32)[None, :]
            m = m * cw
        if float(m.sum().item()) == 0.0:
            return logits.sum() * 0.0

        # Spatial Focal BCE across all observed (image, class) entries (box-positive & box-negative)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = ((1.0 - pt).clamp(min=0.0) ** self.gamma) * bce
        m_spatial = m[:, :, None, None]
        spatial_denom = (m_spatial.sum() * logits.shape[-2] * logits.shape[-1]).clamp(min=1.0)
        focal_loss = (focal * m_spatial).sum() / spatial_denom

        # Soft Dice strictly over observed positive-box entries
        has_box = (targets.sum(dim=(2, 3)) > 0).float() * m
        if float(has_box.sum().item()) == 0.0:
            return focal_loss
        inter = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_per = 1.0 - (2.0 * inter + self.eps) / (union + self.eps)
        dice_loss = (dice_per * has_box).sum() / has_box.sum().clamp(min=1.0)
        return focal_loss + self.dice_weight * dice_loss


DEFAULT_SPATIAL_ALPHA_GRID: tuple[float, ...] = tuple(round(0.20 + 0.05 * i, 2) for i in range(15))


def _box_iou_xyxy(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if a is None or b is None:
        return 0.0
    if len(a) != 4 or len(b) != 4:
        return 0.0
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
        return 0.0
    x1, y1 = max(float(arr_a[0]), float(arr_b[0])), max(float(arr_a[1]), float(arr_b[1]))
    x2, y2 = min(float(arr_a[2]), float(arr_b[2])), min(float(arr_a[3]), float(arr_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = max(0.0, float(arr_a[2]) - float(arr_a[0])) * max(0.0, float(arr_a[3]) - float(arr_a[1]))
    ub = max(0.0, float(arr_b[2]) - float(arr_b[0])) * max(0.0, float(arr_b[3]) - float(arr_b[1]))
    union = ua + ub - inter
    return float(inter / union) if union > 0.0 else 0.0


def _prob_map_to_box_xyxy(prob_map: np.ndarray, alpha: float) -> tuple[float, float, float, float] | None:
    arr = np.asarray(prob_map, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("prob_map must be a finite 2D array")
    ys, xs = np.where(arr >= float(alpha))
    if len(xs) == 0:
        return None
    h, w = arr.shape
    return (
        float(xs.min()) / w,
        float(ys.min()) / h,
        float(xs.max() + 1) / w,
        float(ys.max() + 1) / h,
    )


def _normalize_spatial_inputs(
    val_pairs: Sequence[dict[str, Any]],
    val_maps: np.ndarray | dict[str, np.ndarray],
    image_ids: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    if isinstance(val_maps, dict):
        id_to_map = {str(k): np.asarray(v, dtype=np.float32) for k, v in val_maps.items()}
    else:
        maps_arr = np.asarray(val_maps, dtype=np.float32)
        if image_ids is None:
            raise ValueError("image_ids is required when val_maps is a numpy array")
        if maps_arr.ndim != 4 or len(image_ids) != maps_arr.shape[0]:
            raise ValueError("val_maps must have shape (N, C, H, W) matching len(image_ids)")
        id_to_map = {str(img_id): maps_arr[i] for i, img_id in enumerate(image_ids)}
    pairs_list = list(val_pairs)
    for pair in pairs_list:
        img_id = str(pair["image_id"])
        if img_id not in id_to_map:
            raise KeyError(f"Missing spatial probability map for image_id={img_id}")
        cls_idx = int(pair["class_idx"])
        if cls_idx < 0 or cls_idx >= id_to_map[img_id].shape[0]:
            raise IndexError(f"class_idx={cls_idx} out of range for image_id={img_id}")
        if not pair.get("gt_boxes"):
            raise ValueError(f"Pair ({img_id}, {cls_idx}) has no gt_boxes")
    return pairs_list, id_to_map


def _precompute_pair_alpha_scores(
    pairs_list: Sequence[dict[str, Any]],
    id_to_map: dict[str, np.ndarray],
    alphas: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = len(pairs_list)
    n_alphas = len(alphas)
    ious = np.zeros((n_pairs, n_alphas), dtype=np.float64)
    empties = np.zeros((n_pairs, n_alphas), dtype=bool)
    for i, pair in enumerate(pairs_list):
        prob_map = id_to_map[str(pair["image_id"])][int(pair["class_idx"])]
        refs = pair["gt_boxes"]
        for j, alpha in enumerate(alphas):
            pb = _prob_map_to_box_xyxy(prob_map, alpha)
            if pb is None:
                empties[i, j] = True
                ious[i, j] = 0.0
            else:
                ious[i, j] = max(_box_iou_xyxy(pb, ref) for ref in refs)
    return ious, empties


def select_global_and_per_class_spatial_alpha(
    val_pairs: Sequence[dict[str, Any]],
    val_maps: np.ndarray | dict[str, np.ndarray],
    image_ids: Sequence[str] | None = None,
    alphas: Sequence[float] = DEFAULT_SPATIAL_ALPHA_GRID,
    max_empty_rate: float = 0.10,
    min_val_images: int = 5,
    expected_classes: Sequence[str] | None = None,
    _precomputed: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Select expanded global alpha (NB18-A) and constrained per-class alpha (NB18-B) on validation data only."""
    alpha_grid = tuple(sorted({round(float(a), 6) for a in alphas}))
    if not alpha_grid or not all(0.0 < a < 1.0 for a in alpha_grid):
        raise ValueError("alphas must be non-empty values strictly inside (0, 1)")
    if not (0.0 <= float(max_empty_rate) <= 1.0):
        raise ValueError("max_empty_rate must be in [0, 1]")
    if int(min_val_images) < 1:
        raise ValueError("min_val_images must be >= 1")

    pairs_list, id_to_map = _normalize_spatial_inputs(val_pairs, val_maps, image_ids=image_ids)
    if not pairs_list:
        raise ValueError("val_pairs must be non-empty")
    if _precomputed is not None:
        ious, empties = _precomputed
    else:
        ious, empties = _precompute_pair_alpha_scores(pairs_list, id_to_map, alpha_grid)

    # Global alpha (NB18-A): max pair-weighted mean IoU; tie-break by lower alpha.
    global_curve: dict[str, dict[str, Any]] = {}
    best_global_idx = 0
    best_global_iou = -1.0
    for j, alpha in enumerate(alpha_grid):
        mean_iou = float(ious[:, j].mean())
        empty_rate = float(empties[:, j].mean())
        global_curve[f"{alpha:.2f}"] = {
            "alpha": float(alpha),
            "pairs": int(ious.shape[0]),
            "mean_iou": round(mean_iou, 6),
            "empty_rate": round(empty_rate, 6),
            "empty_count": int(empties[:, j].sum()),
            "succ_030": round(float((ious[:, j] >= 0.30).mean()), 6),
            "succ_050": round(float((ious[:, j] >= 0.50).mean()), 6),
        }
        if mean_iou > best_global_iou + 1e-12:
            best_global_iou = mean_iou
            best_global_idx = j
    global_alpha = float(alpha_grid[best_global_idx])
    global_boundary = "lower" if best_global_idx == 0 else ("upper" if best_global_idx == len(alpha_grid) - 1 else None)

    # Group indices by class name and include any zero-support expected classes.
    cls_to_indices: dict[str, list[int]] = {}
    if expected_classes is not None:
        for ec in expected_classes:
            cls_to_indices.setdefault(str(ec), [])
    for i, pair in enumerate(pairs_list):
        cls_to_indices.setdefault(str(pair["class_name"]), []).append(i)

    per_class: dict[str, dict[str, Any]] = {}
    for cls_name in sorted(cls_to_indices):
        idxs = cls_to_indices[cls_name]
        if not idxs:
            per_class[cls_name] = {
                "alpha": global_alpha,
                "supported": False,
                "fallback_reason": f"val_images=0 < min_val_images={int(min_val_images)}",
                "val_images": 0,
                "val_pairs": 0,
                "val_mean_iou": None,
                "val_empty_rate": None,
                "val_empty_count": 0,
                "boundary_hit": global_boundary,
                "curve": {},
            }
            continue
        n_imgs = len({str(pairs_list[i]["image_id"]) for i in idxs})
        n_pairs = len(idxs)
        curve: dict[str, dict[str, Any]] = {}
        feasible: list[tuple[int, float, float]] = []
        for j, alpha in enumerate(alpha_grid):
            sub_iou = ious[idxs, j]
            sub_empty = empties[idxs, j]
            m_iou = float(sub_iou.mean())
            e_rate = float(sub_empty.mean())
            curve[f"{alpha:.2f}"] = {
                "alpha": float(alpha),
                "mean_iou": round(m_iou, 6),
                "empty_rate": round(e_rate, 6),
                "empty_count": int(sub_empty.sum()),
                "feasible": bool(e_rate <= float(max_empty_rate) + 1e-12),
            }
            if e_rate <= float(max_empty_rate) + 1e-12:
                feasible.append((j, m_iou, e_rate))

        if n_imgs < int(min_val_images):
            per_class[cls_name] = {
                "alpha": global_alpha,
                "supported": False,
                "fallback_reason": f"val_images={n_imgs} < min_val_images={int(min_val_images)}",
                "val_images": n_imgs,
                "val_pairs": n_pairs,
                "val_mean_iou": round(float(ious[idxs, best_global_idx].mean()), 6),
                "val_empty_rate": round(float(empties[idxs, best_global_idx].mean()), 6),
                "val_empty_count": int(empties[idxs, best_global_idx].sum()),
                "boundary_hit": global_boundary,
                "curve": curve,
            }
            continue

        if not feasible:
            per_class[cls_name] = {
                "alpha": global_alpha,
                "supported": False,
                "fallback_reason": f"no_alpha_with_empty_rate_le_{float(max_empty_rate):.2f}",
                "val_images": n_imgs,
                "val_pairs": n_pairs,
                "val_mean_iou": round(float(ious[idxs, best_global_idx].mean()), 6),
                "val_empty_rate": round(float(empties[idxs, best_global_idx].mean()), 6),
                "val_empty_count": int(empties[idxs, best_global_idx].sum()),
                "boundary_hit": global_boundary,
                "curve": curve,
            }
            continue

        # Maximize mean IoU; tie-break by proximity to global_alpha, then lower alpha.
        best_j, best_iou, best_er = max(
            feasible,
            key=lambda item: (round(item[1], 12), -abs(alpha_grid[item[0]] - global_alpha), -alpha_grid[item[0]]),
        )
        b_hit = "lower" if best_j == 0 else ("upper" if best_j == len(alpha_grid) - 1 else None)
        per_class[cls_name] = {
            "alpha": float(alpha_grid[best_j]),
            "supported": True,
            "fallback_reason": None,
            "val_images": n_imgs,
            "val_pairs": n_pairs,
            "val_mean_iou": round(best_iou, 6),
            "val_empty_rate": round(best_er, 6),
            "val_empty_count": int(empties[idxs, best_j].sum()),
            "boundary_hit": b_hit,
            "curve": curve,
        }

    return {
        "alpha_grid": list(alpha_grid),
        "max_empty_rate": float(max_empty_rate),
        "min_val_images": int(min_val_images),
        "global_alpha": global_alpha,
        "global_val_mean_iou": round(best_global_iou, 6),
        "global_val_empty_rate": round(float(empties[:, best_global_idx].mean()), 6),
        "global_boundary_hit": global_boundary,
        "global_curve": global_curve,
        "per_class": per_class,
    }


def run_5fold_spatial_alpha_stability(
    val_pairs: Sequence[dict[str, Any]],
    val_maps: np.ndarray | dict[str, np.ndarray],
    image_ids: Sequence[str] | None = None,
    alphas: Sequence[float] = DEFAULT_SPATIAL_ALPHA_GRID,
    max_empty_rate: float = 0.10,
    min_val_images: int = 5,
    expected_classes: Sequence[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic image-grouped K-fold sensitivity analysis for spatial alpha selection."""
    alpha_grid = tuple(sorted({round(float(a), 6) for a in alphas}))
    pairs_list, id_to_map = _normalize_spatial_inputs(val_pairs, val_maps, image_ids=image_ids)
    all_expected = sorted(
        ({str(c) for c in expected_classes} if expected_classes is not None else set())
        | {str(p["class_name"]) for p in pairs_list}
    )
    unique_imgs = sorted({str(p["image_id"]) for p in pairs_list})
    if len(unique_imgs) < int(n_splits):
        raise ValueError(f"Need at least {n_splits} distinct images, got {len(unique_imgs)}")

    ious, empties = _precompute_pair_alpha_scores(pairs_list, id_to_map, alpha_grid)
    rng = np.random.default_rng(int(seed))
    shuffled = list(unique_imgs)
    rng.shuffle(shuffled)
    folds = [set(shuffled[k::int(n_splits)]) for k in range(int(n_splits))]

    fold_global: list[float] = []
    fold_cls: dict[str, list[float]] = {c: [] for c in all_expected}
    fold_cls_boundary: dict[str, int] = {c: 0 for c in all_expected}
    fold_cls_unsupported: dict[str, int] = {c: 0 for c in all_expected}

    for fold_idx in range(int(n_splits)):
        held = folds[fold_idx]
        tr_idx = [i for i, p in enumerate(pairs_list) if str(p["image_id"]) not in held]
        tr_pairs = [pairs_list[i] for i in tr_idx]
        res = select_global_and_per_class_spatial_alpha(
            tr_pairs,
            id_to_map,
            alphas=alpha_grid,
            max_empty_rate=max_empty_rate,
            min_val_images=min_val_images,
            expected_classes=all_expected,
            _precomputed=(ious[tr_idx], empties[tr_idx]),
        )
        fold_global.append(float(res["global_alpha"]))
        for cls_name, info in res["per_class"].items():
            fold_cls[cls_name].append(float(info["alpha"]))
            fold_cls_boundary[cls_name] += 1 if info["boundary_hit"] is not None else 0
            fold_cls_unsupported[cls_name] += 0 if info["supported"] else 1

    g_arr = np.asarray(fold_global, dtype=np.float64)
    per_class_summary: dict[str, dict[str, Any]] = {}
    for cls_name in sorted(fold_cls):
        arr = np.asarray(fold_cls[cls_name], dtype=np.float64)
        per_class_summary[cls_name] = {
            "fold_alphas": [float(x) for x in arr],
            "min": round(float(arr.min()), 4),
            "median": round(float(np.median(arr)), 4),
            "max": round(float(arr.max()), 4),
            "std": round(float(arr.std()), 4),
            "boundary_hits": int(fold_cls_boundary.get(cls_name, 0)),
            "unsupported_folds": int(fold_cls_unsupported.get(cls_name, 0)),
            "unstable": bool(arr.max() - arr.min() > 0.20 + 1e-12),
        }

    return {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "n_images": len(unique_imgs),
        "global_fold_alphas": [float(x) for x in g_arr],
        "global_min": round(float(g_arr.min()), 4),
        "global_median": round(float(np.median(g_arr)), 4),
        "global_max": round(float(g_arr.max()), 4),
        "global_std": round(float(g_arr.std()), 4),
        "per_class": per_class_summary,
    }


def compute_binary_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if yt.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_ids = np.clip(np.searchsorted(edges, yp, side="right") - 1, 0, int(n_bins) - 1)
    ece = 0.0
    n = float(yt.size)
    for b in range(int(n_bins)):
        sel = bin_ids == b
        cnt = int(sel.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(yp[sel].mean()) - float(yt[sel].mean()))
    return float(ece)


def fit_5fold_oof_platt_and_operating_points(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_mask: np.ndarray,
    class_names: tuple[str, ...] = UNIFIED_15_CLASSES,
    l2_reg: float = 0.05,
    n_splits: int = 5,
    seed: int = 42,
    triage_min_recall: float = 0.90,
    confirm_min_ppv: float = 0.70,
    confirm_min_spec: float = 0.98,
    min_val_positives: int = 20,
) -> dict[str, Any]:
    """Fit 5-fold OOF Platt-L2 probabilities, dual operating points (null if unmet), and full-val Platt refit."""
    z_all = np.asarray(val_logits, dtype=np.float64)
    y_all = np.asarray(val_targets, dtype=np.float64)
    m_all = np.asarray(val_mask, dtype=np.float64)
    if z_all.shape != y_all.shape or z_all.shape != m_all.shape or z_all.ndim != 2:
        raise ValueError("val_logits, val_targets, and val_mask must be 2D arrays of identical shape")
    n = z_all.shape[0]
    if n < int(n_splits):
        raise ValueError(f"Need at least {n_splits} rows for K-fold OOF calibration, got {n}")

    # Build deterministic stratified-ish fold assignment via sorted RNG permutation
    # (uses KFold with fixed seed so multi-label classes remain well-mixed).
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    fold_ids = np.empty(n, dtype=np.int64)
    for k in range(int(n_splits)):
        fold_ids[perm[k::int(n_splits)]] = k

    oof_probs = np.zeros_like(z_all, dtype=np.float64)
    for k in range(int(n_splits)):
        va = fold_ids == k
        tr = ~va
        fold_platt = fit_per_class_platt_calibration(
            z_all[tr], y_all[tr], m_all[tr], l2_reg=l2_reg, class_names=class_names
        )
        oof_probs[va] = apply_per_class_platt(z_all[va], fold_platt, class_names=class_names)

    full_platt = fit_per_class_platt_calibration(
        z_all, y_all, m_all, l2_reg=l2_reg, class_names=class_names
    )

    triage_thresholds: dict[str, float | None] = {}
    confirm_thresholds: dict[str, float | None] = {}
    diagnostics: dict[str, dict[str, Any]] = {}

    for c, name in enumerate(class_names):
        valid = m_all[:, c] > 0
        if int(valid.sum()) == 0:
            triage_thresholds[name] = None
            confirm_thresholds[name] = None
            diagnostics[name] = {
                "observed": False,
                "val_n": 0,
                "val_positives": 0,
                "triage": {"eligible": False, "constraint_met": False, "threshold": None},
                "confirm": {"eligible": False, "constraint_met": False, "threshold": None},
                "confirm_ge_triage_ok": True,
            }
            continue
        yt = y_all[valid, c]
        yp = oof_probs[valid, c]
        ops = fit_dual_operating_points(
            yt,
            yp,
            triage_min_recall=triage_min_recall,
            confirm_min_ppv=confirm_min_ppv,
            confirm_min_spec=confirm_min_spec,
            min_val_positives=min_val_positives,
        )
        tri = ops["triage"]
        cfm = ops["confirm"]
        tri_thr: float | None = float(tri["threshold"]) if (tri.get("eligible") and tri.get("constraint_met")) else None
        cfm_thr: float | None = float(cfm["threshold"]) if (cfm.get("eligible") and cfm.get("constraint_met")) else None
        confirm_ge_triage_ok = True
        if tri_thr is not None and cfm_thr is not None and cfm_thr < tri_thr:
            pos = int(np.sum(yt == 1))
            neg = int(yt.size - pos)
            best_c: tuple[tuple[float, float, float], dict[str, Any]] | None = None
            if pos >= min_val_positives and neg > 0:
                cands_ge = np.unique(np.r_[tri_thr, yp[yp >= tri_thr], 1.0])
                for thr in cands_ge:
                    m_c = _confusion_metrics(yt, yp, float(thr))
                    rec_c = m_c["tp"] / pos
                    prec_c = m_c["tp"] / max(1, m_c["tp"] + m_c["fp"])
                    spec_c = m_c["tn"] / neg
                    if m_c["tp"] > 0 and prec_c >= confirm_min_ppv and spec_c >= confirm_min_spec:
                        key_c = (rec_c, prec_c, float(thr))
                        if best_c is None or key_c > best_c[0]:
                            best_c = (key_c, m_c)
            if best_c is not None:
                cfm_thr = float(best_c[1]["threshold"])
                cfm = {"eligible": True, "constraint_met": True, "constrained_to_ge_triage": True, **best_c[1]}
                confirm_ge_triage_ok = True
            else:
                confirm_ge_triage_ok = False
                cfm_thr = None
                cfm = {**cfm, "eligible": False, "constraint_met": False, "reason": "no_confirm_threshold_ge_triage"}
        triage_thresholds[name] = tri_thr
        confirm_thresholds[name] = cfm_thr
        diagnostics[name] = {
            "observed": True,
            "val_n": int(valid.sum()),
            "val_positives": int(ops["val_positives"]),
            "oof_nll": round(_binary_nll(yt, yp), 6),
            "oof_brier": round(float(np.mean((yp - yt) ** 2)), 6),
            "oof_ece": round(compute_binary_ece(yt, yp, n_bins=15), 6),
            "triage": tri,
            "confirm": cfm,
            "confirm_ge_triage_ok": confirm_ge_triage_ok,
        }

    return {
        "l2_reg": float(l2_reg),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "platt_params": full_platt,
        "oof_probs": oof_probs,
        "triage_thresholds": triage_thresholds,
        "confirm_thresholds": confirm_thresholds,
        "diagnostics": diagnostics,
    }


def _percentile_ci(samples: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "valid_replicates": 0}
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "mean": round(float(valid.mean()), 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
        "valid_replicates": int(valid.size),
    }


def compute_paired_image_bootstrap_localization(
    pairs_by_variant: dict[str, Sequence[dict[str, Any]]],
    n_boot: int = 10000,
    seed: int = 42,
    comparisons: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Paired image-cluster bootstrap (percentile 95% CI) for localization metrics across variants."""
    if not pairs_by_variant:
        raise ValueError("pairs_by_variant must be non-empty")
    variant_names = sorted(pairs_by_variant.keys())
    key_maps: dict[str, dict[tuple[str, str], float]] = {}
    for v in variant_names:
        km: dict[tuple[str, str], float] = {}
        for p in pairs_by_variant[v]:
            key = (str(p["image_id"]), str(p["class_name"]))
            if key in km:
                raise ValueError(f"Duplicate pair {key} in variant {v}")
            km[key] = float(p["iou"])
        key_maps[v] = km

    ref_keys = sorted(key_maps[variant_names[0]].keys())
    for v in variant_names[1:]:
        if sorted(key_maps[v].keys()) != ref_keys:
            raise ValueError(f"Variant {v} pair keys differ from {variant_names[0]}")

    unique_imgs = sorted({k[0] for k in ref_keys})
    img_to_idx = {img_id: i for i, img_id in enumerate(unique_imgs)}
    n_imgs = len(unique_imgs)
    all_classes = sorted({k[1] for k in ref_keys})
    cls_to_idx = {c: i for i, c in enumerate(all_classes)}
    n_cls = len(all_classes)

    pair_img_idx = np.array([img_to_idx[k[0]] for k in ref_keys], dtype=np.int64)
    pair_cls_idx = np.array([cls_to_idx[k[1]] for k in ref_keys], dtype=np.int64)
    non_cm_mask = np.array([k[1] != "Cardiomegaly" for k in ref_keys], dtype=bool)

    # Pre-aggregate per-image sums and counts for fast exact cluster resampling.
    img_pair_cnt = np.bincount(pair_img_idx, minlength=n_imgs).astype(np.float64)
    img_non_cm_cnt = np.bincount(pair_img_idx[non_cm_mask], minlength=n_imgs).astype(np.float64)
    img_cls_cnt = np.zeros((n_imgs, n_cls), dtype=np.float64)
    np.add.at(img_cls_cnt, (pair_img_idx, pair_cls_idx), 1.0)

    per_variant_sums: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for v in variant_names:
        vals = np.array([key_maps[v][k] for k in ref_keys], dtype=np.float64)
        s_all = np.bincount(pair_img_idx, weights=vals, minlength=n_imgs)
        s_non_cm = np.bincount(pair_img_idx[non_cm_mask], weights=vals[non_cm_mask], minlength=n_imgs)
        s_cls = np.zeros((n_imgs, n_cls), dtype=np.float64)
        np.add.at(s_cls, (pair_img_idx, pair_cls_idx), vals)
        per_variant_sums[v] = (s_all, s_non_cm, s_cls)

    boot_metrics: dict[str, dict[str, np.ndarray]] = {
        v: {
            "pair_weighted": np.full(int(n_boot), np.nan, dtype=np.float64),
            "macro_6": np.full(int(n_boot), np.nan, dtype=np.float64),
            "non_cardiomegaly": np.full(int(n_boot), np.nan, dtype=np.float64),
            **{f"cls::{c}": np.full(int(n_boot), np.nan, dtype=np.float64) for c in all_classes},
        }
        for v in variant_names
    }

    rng = np.random.default_rng(int(seed))
    probs = np.full(n_imgs, 1.0 / n_imgs, dtype=np.float64)
    chunk = 500
    for start in range(0, int(n_boot), chunk):
        end = min(int(n_boot), start + chunk)
        weights = rng.multinomial(n_imgs, probs, size=end - start).astype(np.float64)
        denom_all = weights @ img_pair_cnt
        denom_non_cm = weights @ img_non_cm_cnt
        denom_cls = weights @ img_cls_cnt
        for v in variant_names:
            s_all, s_non_cm, s_cls = per_variant_sums[v]
            num_all = weights @ s_all
            num_non_cm = weights @ s_non_cm
            num_cls = weights @ s_cls
            with np.errstate(divide="ignore", invalid="ignore"):
                boot_metrics[v]["pair_weighted"][start:end] = np.where(denom_all > 0, num_all / denom_all, np.nan)
                boot_metrics[v]["non_cardiomegaly"][start:end] = np.where(denom_non_cm > 0, num_non_cm / denom_non_cm, np.nan)
                cls_means = np.where(denom_cls > 0, num_cls / denom_cls, np.nan)
                for ci, c in enumerate(all_classes):
                    boot_metrics[v][f"cls::{c}"][start:end] = cls_means[:, ci]
                valid_all_cls = np.all(denom_cls > 0, axis=1)
                if np.any(valid_all_cls):
                    boot_metrics[v]["macro_6"][start:end][valid_all_cls] = cls_means[valid_all_cls].mean(axis=1)

    variants_out: dict[str, dict[str, Any]] = {}
    for v in variant_names:
        variants_out[v] = {
            "pair_weighted": _percentile_ci(boot_metrics[v]["pair_weighted"]),
            "macro_6": _percentile_ci(boot_metrics[v]["macro_6"]),
            "non_cardiomegaly": _percentile_ci(boot_metrics[v]["non_cardiomegaly"]),
            "per_class": {c: _percentile_ci(boot_metrics[v][f"cls::{c}"]) for c in all_classes},
        }

    deltas_out: dict[str, dict[str, Any]] = {}
    for a, b in comparisons:
        if a not in boot_metrics or b not in boot_metrics:
            continue
        key = f"{a}_minus_{b}"
        deltas_out[key] = {
            "pair_weighted": _percentile_ci(boot_metrics[a]["pair_weighted"] - boot_metrics[b]["pair_weighted"]),
            "macro_6": _percentile_ci(boot_metrics[a]["macro_6"] - boot_metrics[b]["macro_6"]),
            "non_cardiomegaly": _percentile_ci(boot_metrics[a]["non_cardiomegaly"] - boot_metrics[b]["non_cardiomegaly"]),
            "per_class": {
                c: _percentile_ci(boot_metrics[a][f"cls::{c}"] - boot_metrics[b][f"cls::{c}"])
                for c in all_classes
            },
        }

    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_images": n_imgs,
        "n_pairs": len(ref_keys),
        "classes": all_classes,
        "variants": variants_out,
        "paired_deltas": deltas_out,
    }


def compute_paired_image_bootstrap_classification(
    y_true: np.ndarray,
    mask: np.ndarray,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    class_names: tuple[str, ...] = UNIFIED_15_CLASSES,
    n_boot: int = 10000,
    seed: int = 42,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Paired image-level bootstrap (percentile 95% CI) for Brier, NLL, and 15-bin ECE (calibrated vs raw)."""
    yt = np.asarray(y_true, dtype=np.float64)
    mk = (np.asarray(mask, dtype=np.float64) > 0) & np.isfinite(yt)
    pr = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pc = np.clip(np.asarray(p_cal, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if yt.shape != mk.shape or yt.shape != pr.shape or yt.shape != pc.shape or yt.ndim != 2:
        raise ValueError("y_true, mask, p_raw, p_cal must be 2D arrays of identical shape")
    n_imgs, n_cls = yt.shape
    if n_cls != len(class_names):
        raise ValueError(f"Expected {len(class_names)} columns, got {n_cls}")

    obs_cols = [c for c in range(n_cls) if int(mk[:, c].sum()) > 0]
    if not obs_cols:
        raise ValueError("No observed columns in mask")
    n_obs = len(obs_cols)
    obs_names = [class_names[c] for c in obs_cols]

    # Per-image masked Brier and NLL arrays for active columns.
    brier_r = np.zeros((n_imgs, n_obs), dtype=np.float64)
    brier_c = np.zeros((n_imgs, n_obs), dtype=np.float64)
    nll_r = np.zeros((n_imgs, n_obs), dtype=np.float64)
    nll_c = np.zeros((n_imgs, n_obs), dtype=np.float64)
    cnt_mat = np.zeros((n_imgs, n_obs), dtype=np.float64)
    for j, c in enumerate(obs_cols):
        m = mk[:, c]
        y = yt[m, c]
        r = pr[m, c]
        q = pc[m, c]
        cnt_mat[m, j] = 1.0
        brier_r[m, j] = (r - y) ** 2
        brier_c[m, j] = (q - y) ** 2
        nll_r[m, j] = -(y * np.log(r) + (1.0 - y) * np.log(1.0 - r))
        nll_c[m, j] = -(y * np.log(q) + (1.0 - y) * np.log(1.0 - q))

    # Exact chunked 15-bin ECE bootstrap using compact per-class (n_imgs, n_bins) float32 bin-diff arrays.
    # Memory: ~1.2 MB/class at N=20k, ~17 MB total for 14 classes.
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)

    def _ece_bin_diffs(probs_col: np.ndarray, y_col: np.ndarray, m_col: np.ndarray) -> np.ndarray:
        bids = np.clip(np.searchsorted(edges, probs_col, side="right") - 1, 0, int(n_bins) - 1)
        diffs = np.zeros((n_imgs, int(n_bins)), dtype=np.float32)
        rows = np.nonzero(m_col)[0]
        if rows.size:
            diffs[rows, bids[rows]] = (probs_col[rows] - y_col[rows]).astype(np.float32)
        return diffs

    exact_ece_boot = True
    ece_diffs_r = [_ece_bin_diffs(pr[:, c], yt[:, c], mk[:, c]) for c in obs_cols]
    ece_diffs_c = [_ece_bin_diffs(pc[:, c], yt[:, c], mk[:, c]) for c in obs_cols]

    point_ece_r = [compute_binary_ece(yt[mk[:, c], c], pr[mk[:, c], c], n_bins=n_bins) for c in obs_cols]
    point_ece_c = [compute_binary_ece(yt[mk[:, c], c], pc[mk[:, c], c], n_bins=n_bins) for c in obs_cols]

    mb_r = np.full(int(n_boot), np.nan, dtype=np.float64)
    mb_c = np.full(int(n_boot), np.nan, dtype=np.float64)
    mn_r = np.full(int(n_boot), np.nan, dtype=np.float64)
    mn_c = np.full(int(n_boot), np.nan, dtype=np.float64)
    me_r = np.full(int(n_boot), np.nan, dtype=np.float64)
    me_c = np.full(int(n_boot), np.nan, dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    p_unif = np.full(n_imgs, 1.0 / n_imgs, dtype=np.float64)
    chunk = 250 if n_imgs > 5000 else 500
    for start in range(0, int(n_boot), chunk):
        end = min(int(n_boot), start + chunk)
        weights = rng.multinomial(n_imgs, p_unif, size=end - start).astype(np.float64)
        denom = weights @ cnt_mat
        with np.errstate(divide="ignore", invalid="ignore"):
            br_mat = np.where(denom > 0, (weights @ brier_r) / denom, np.nan)
            bc_mat = np.where(denom > 0, (weights @ brier_c) / denom, np.nan)
            nr_mat = np.where(denom > 0, (weights @ nll_r) / denom, np.nan)
            nc_mat = np.where(denom > 0, (weights @ nll_c) / denom, np.nan)
        valid_row = np.all(denom > 0, axis=1)
        if np.any(valid_row):
            mb_r[start:end][valid_row] = br_mat[valid_row].mean(axis=1)
            mb_c[start:end][valid_row] = bc_mat[valid_row].mean(axis=1)
            mn_r[start:end][valid_row] = nr_mat[valid_row].mean(axis=1)
            mn_c[start:end][valid_row] = nc_mat[valid_row].mean(axis=1)
            w_val = weights[valid_row]
            er_acc = np.zeros(int(valid_row.sum()), dtype=np.float64)
            ec_acc = np.zeros(int(valid_row.sum()), dtype=np.float64)
            for j in range(n_obs):
                dj = denom[valid_row, j]
                er_acc += np.abs(w_val @ ece_diffs_r[j].astype(np.float64)).sum(axis=1) / dj
                ec_acc += np.abs(w_val @ ece_diffs_c[j].astype(np.float64)).sum(axis=1) / dj
            me_r[start:end][valid_row] = er_acc / n_obs
            me_c[start:end][valid_row] = ec_acc / n_obs

    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_images": n_imgs,
        "observed_classes": obs_names,
        "ece_bootstrap_computed": bool(exact_ece_boot),
        "raw": {
            "mean_brier": _percentile_ci(mb_r),
            "mean_nll": _percentile_ci(mn_r),
            "mean_ece_point": round(float(np.mean(point_ece_r)), 6),
            "mean_ece": _percentile_ci(me_r) if exact_ece_boot else None,
        },
        "calibrated": {
            "mean_brier": _percentile_ci(mb_c),
            "mean_nll": _percentile_ci(mn_c),
            "mean_ece_point": round(float(np.mean(point_ece_c)), 6),
            "mean_ece": _percentile_ci(me_c) if exact_ece_boot else None,
        },
        "delta_cal_minus_raw": {
            "mean_brier": _percentile_ci(mb_c - mb_r),
            "mean_nll": _percentile_ci(mn_c - mn_r),
            "mean_ece_point": round(float(np.mean(point_ece_c) - np.mean(point_ece_r)), 6),
            "mean_ece": _percentile_ci(me_c - me_r) if exact_ece_boot else None,
        },
    }
