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
