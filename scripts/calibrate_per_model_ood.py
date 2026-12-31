"""Fit provisional Head A safety bounds from archived predictions (run from repo root)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.backend.v5_serving import V5_ID
from src.models.unified_multidataset import CHEXPERT_TO_UNIFIED, UNIFIED_15_CLASSES
from src.safety.reject_policy import SafetyPolicy

SEED = 42
REPLICATES = 2000
STATUS = "provisional_multi_cohort_calibrated"
AUDIT = Path("eval_results/nb14_v16_26_12/step1_audit")
FILES = {
    V5_ID: Path("eval_results/nb17_v1_30_12/phase_b5_fpn64/phase_b5_cls_preds.npz"),
    "convnext_tiny": AUDIT / "ag_convnext_tiny_vindr_preds.npz",
    "standard": AUDIT / "densenet121_raw_256_vindr_preds.npz",
}
CONFIG = Path("configs/ood_thresholds.json")
REPORT = Path("configs/ood_calibration_report.json")


def patient_groups(data) -> dict[str, np.ndarray]:
    """Replay the ordered notebook loaders. Abort on any label/mask mismatch."""
    splits = pd.read_csv("dataset/splits/patient_splits.csv")
    nih = pd.read_csv("dataset/nih-chestXray-14/Data_Entry_2017.csv")
    nih = nih[nih["Patient ID"].isin(splits.loc[splits.split == "test", "Patient ID"])]
    labels = nih["Finding Labels"].str.get_dummies(sep="|")
    np.testing.assert_array_equal(labels[list(UNIFIED_15_CLASSES[:14])], data["y_nih"][:, :14])
    with zipfile.ZipFile("dataset/cheXpert.zip") as archive, archive.open("train.csv") as stream:
        cxp = pd.read_csv(stream, usecols=["Path", "Frontal/Lateral", *CHEXPERT_TO_UNIFIED])
    cxp = cxp[cxp["Frontal/Lateral"].str.strip().str.lower() == "frontal"].copy()
    cxp["pid"] = cxp.Path.str.lower().str.extract(r"(patient\d+)/", expand=False)
    if cxp.pid.isna().any():
        raise ValueError("Missing CheXpert patient identifier")
    ids = np.unique(cxp.pid)
    held = np.sort(np.random.default_rng(SEED).permutation(ids)[int(.85 * len(ids)):])
    held = np.random.default_rng(SEED + 2).permutation(held)
    cut = max(1, int(.15 * len(held)))
    eligible = cxp[list(CHEXPERT_TO_UNIFIED)].isin([0, 1]).any(axis=1)
    rng = np.random.default_rng(SEED + 3)
    rng.permutation(int((eligible & cxp.pid.isin(held[:cut])).sum()))  # dev monitor draw
    cxp = cxp[eligible & cxp.pid.isin(held[cut:])]
    cxp = cxp.iloc[rng.permutation(len(cxp))[:20000]]
    for name, idx in CHEXPERT_TO_UNIFIED.items():
        np.testing.assert_array_equal(cxp[name].isin([0, 1]), data["m_cxp"][:, idx])
        np.testing.assert_array_equal(cxp[name] == 1, data["y_cxp"][:, idx])
    return {"nih": nih["Patient ID"].to_numpy(), "cxp": cxp.pid.to_numpy(),
            "vin": data["hold_image_ids"]}


def split_half(groups: np.ndarray) -> np.ndarray:
    """Randomize whole groups, filling an exact half with remaining smaller groups."""
    ids, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    fit = np.zeros(len(ids), dtype=bool)
    remaining = len(groups) // 2
    for i in np.random.default_rng(SEED).permutation(len(ids)):
        if sizes[i] <= remaining:
            fit[i] = True
            remaining -= sizes[i]
    if remaining or len(groups) % 2:
        raise ValueError("Cannot partition into equal halves without splitting groups")
    return fit[inverse]


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p)).mean(axis=1)


def scores(model: str, matrix: np.ndarray) -> tuple[np.ndarray, dict]:
    """Use unscaled energy and the same entropy transform as single-view serving."""
    if matrix.ndim != 2 or matrix.shape[1] != 15 or not np.isfinite(matrix).all():
        raise ValueError("Expected finite 15-column predictions")
    x = matrix[:, :14].astype(np.float64)
    info = {"dtype": str(matrix.dtype), "shape": list(matrix.shape)}
    if model == V5_ID:
        energy = np.logaddexp(0., x).sum(axis=1)
        platt = json.loads(Path("configs/v5_serving/platt_l2_v5.json").read_bytes())
        params = platt["source_calibrators"]["vindr_majority"]
        a, b = np.array([[params[k][f] for k in UNIFIED_15_CLASSES[:14]] for f in ("a", "b")])
        p = 1 / (1 + np.exp(-x))
        served = 1 / (1 + np.exp(-(a * x + b)))
        info["entropy_transform"] = "frozen serving Platt-L2 vindr_majority"
    else:
        if np.any((x < 0) | (x > 1)):
            raise ValueError("Invalid probability")
        p = x
        info.update(zeros=int((p == 0).sum()), ones=int((p == 1).sum()),
                    fp16_roundtrip_exact=bool(np.array_equal(p, p.astype(np.float16))))
        # -log(1-p) is softplus(logit(p)). Only saturated ones need replacement.
        energy = -np.log1p(-np.where(p == 1, 1 - 1e-7, p)).sum(axis=1)
        served = p
        info["entropy_transform"] = "raw sigmoid"
        if model == "standard":
            clipped = np.clip(p, 1e-6, 1 - 1e-6)
            served = 1 / (1 + np.exp(-np.log(clipped / (1 - clipped)) / 1.2))
            info["entropy_transform"] = "single-view temperature 1.20"
    return np.column_stack((energy, entropy(served), entropy(p))), info


def fit_bounds(halves: list[np.ndarray]) -> tuple[float, float, float]:
    """Fixed 0.5% fit tail budget per test, envelope over cohorts."""
    return (min(np.quantile(x[:, 0], .005) for x in halves),
            max(np.quantile(x[:, 0], .995) for x in halves),
            max(np.quantile(x[:, 1], .995) for x in halves))


def retained(x: np.ndarray, bounds: tuple) -> np.ndarray:
    low, high, h = bounds
    return (x[:, 0] >= low) & (x[:, 0] <= high) & (x[:, 1] <= h)


def bootstrap(accepted: np.ndarray, groups: np.ndarray) -> list[float]:
    """Cluster bootstrap of the image-weighted rate with bounds held fixed."""
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    hits = np.bincount(idx, weights=accepted)
    rng = np.random.default_rng(SEED)
    rates = []
    for _ in range(REPLICATES // 50):
        draw = rng.integers(len(counts), size=(50, len(counts)))
        rates.extend(hits[draw].sum(axis=1) / counts[draw].sum(axis=1))
    return np.quantile(rates, [.025, .975]).tolist()


def calibrate(model: str, groups: dict, registry: dict) -> dict:
    path = FILES[model]
    with np.load(path) as data:
        if model != V5_ID and tuple(data["classes"]) != UNIFIED_15_CLASSES:
            raise ValueError(f"Wrong class order in {path}")
        ids = data["hold_image_ids" if model == V5_ID else "image_ids"]
        if len(np.unique(ids)) != 3000 or set(ids) != set(groups["vin"]):
            raise ValueError("Inconsistent VinDr membership")
        cohorts = {}
        for name in (groups if model == V5_ID else ["vin"]):
            key = "z_" + name if model == V5_ID else "probs"
            g = ids if name == "vin" else groups[name]
            if len(g) != {"nih": 21884, "cxp": 20000, "vin": 3000}[name] or len(data[key]) != len(g):
                raise ValueError(f"Wrong cohort size for {name}")
            mask = split_half(g)
            x, info = scores(model, data[key])
            cohorts[name] = (x, mask, g, dict(info, key=key))
    bounds = fit_bounds([x[mask] for x, mask, _, _ in cohorts.values()])
    provenance = {"archive": path.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "checkpoint_sha256": registry[model]["checkpoint_sha256"],
                  "cohorts": list(cohorts), "seed": SEED, "report": REPORT.as_posix()}
    profile = {"status": STATUS, "calibration_status": STATUS, "provenance": provenance,
               "energy_score": {"threshold": bounds[0], "upper_threshold": bounds[1]},
               "entropy_score": {"threshold": bounds[2]}}
    results = {}
    total = hits = 0
    for name, (x, fit, g, info) in cohorts.items():
        test = x[~fit]
        ok = retained(test, bounds)
        total += len(ok)
        hits += int(ok.sum())
        results[name] = dict(info, fit_n=int(fit.sum()), eval_n=len(ok),
            fit_groups=len(np.unique(g[fit])), eval_groups=len(np.unique(g[~fit])),
            group_unit="image_id" if name == "vin" else "patient",
            fit_membership_sha256=hashlib.sha256("\n".join(map(str, np.unique(g[fit]))).encode()).hexdigest(),
            fit_retention=float(retained(x[fit], bounds).mean()), eval_accepted=int(ok.sum()),
            eval_retention=float(ok.mean()), ci95=bootstrap(ok, g[~fit]),
            legacy_eval_retention=float(retained(test, (5.5, 24., .68)).mean()),
            eval_mean_energy_entropy_raw_entropy=test.mean(axis=0).tolist())
    return {"profile": profile, "cohorts": results, "eval_retention": hits / total,
            "retention_target_met": hits / total >= .98 and all(
                c["eval_retention"] >= .95 for c in results.values())}


def probes():
    """Use only local TB database normal images for paired corruption probes."""
    rng = np.random.default_rng(SEED)
    root = Path("dataset/tb_meta/TB_Chest_Radiography_Database/Normal/images")
    images = sorted(root.glob("Normal-*.png"))[:5]
    if len(images) != 5:
        raise ValueError(f"Expected five probe sources under {root}")
    for i, path in enumerate(images):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        yield "blank", np.full_like(gray, [0, 64, 128, 192, 255][i])
        yield "gaussian_noise", rng.normal(128, 45, gray.shape).clip(0, 255).astype(np.uint8)
        yield "uniform_noise", rng.integers(0, 256, gray.shape, dtype=np.uint8)
        yield "inverted_grayscale", 255 - gray
        yield "extreme_washout", 252 + gray // 85


@torch.no_grad()
def audit_probes(results: dict) -> None:
    """Measure score-only rejection even for inputs normally stopped before inference."""
    from app.backend.services import LungRayService
    from src.safety.ood_scores import compute_shannon_entropy, compute_sigmoid_energy

    service = LungRayService()
    if not service.standard_256 or service.convnext_gate_preprocessor is None or not service._load_optional_v5():
        raise RuntimeError("Verified 256px DenseNet, gated ConvNeXt and V5 are required")
    samples = list(probes())
    for model, result in results.items():
        profile = result["profile"]
        policy = SafetyPolicy(model_id=model, energy_threshold=profile["energy_score"]["threshold"],
                              energy_upper_threshold=profile["energy_score"]["upper_threshold"],
                              entropy_threshold=profile["entropy_score"]["threshold"])
        counts = {}
        for name, gray in samples:
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            quality = bool(service._input_quality_reasons(image))
            if model == V5_ID:
                logits, p, _, _ = service.v5.forward(image)
                logits, p = logits[:, :14], p[:14]
            else:
                if model == "standard":
                    batch = service._standard_batch(image, False)
                else:
                    png = cv2.imencode(".png", gray)[1].tobytes()
                    batch = service.convnext_gate_preprocessor(service.preprocess(png, bypass_gate=True))
                logits = service.get_model(model)(batch)["head_a"]
                p = logits.sigmoid()
                if model == "standard":
                    p = torch.from_numpy(service.apply_temperature_scaling(p.cpu().numpy(), 1.2))
            e, h = compute_sigmoid_energy(logits).item(), compute_shannon_entropy(p).item()
            if not np.isfinite([e, h]).all():
                raise ValueError("Non-finite probe output")
            rejected = not policy.evaluate(e, h).is_safe
            row = counts.setdefault(name, dict(n=0, quality_rejected=0, score_rejected=0, rejected=0))
            row["n"] += 1
            row["quality_rejected"] += int(quality)
            row["score_rejected"] += int(rejected)
            row["rejected"] += int(quality or rejected)
        for key in ("score_rejected", "rejected"):
            result[key + "_rate"] = sum(c[key] for c in counts.values()) / len(samples)
        result["probes"] = counts
        result["p2_2_trigger"] = not result["retention_target_met"] or result["score_rejected_rate"] < 1
        print(model, result["eval_retention"], counts, flush=True)


def main() -> None:
    os.environ.update(NO_ALBUMENTATIONS_UPDATE="1", LUNGRAY_FORCE_CPU="1",
                      LUNGRAY_SERVING_PROFILE="standard_convnext", HF_CONVNEXT_ENABLED="1")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    registry = json.loads(Path("configs/model_registry.json").read_bytes())["models"]
    for model in FILES:
        path = Path(registry[model]["checkpoint_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != registry[model]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch for {model}")
    with np.load(FILES[V5_ID]) as data:
        groups = patient_groups(data)
    results = {model: calibrate(model, groups, registry) for model in FILES}
    audit_probes(results)
    report = {
        "seed": SEED, "calibration_status": STATUS,
        "split": "50/50 by image count, seeded whole-patient groups for NIH/CheXpert (replayed metadata checked against targets), shared unique image IDs for VinDr",
        "fit": "Envelope across fit cohorts of E quantiles 0.005 and 0.995 and H quantile 0.995. No evaluation or probe tuning.",
        "scores": "First 14 columns. E=sum softplus(raw z) or -sum log(1-p). H=mean binary entropy in nats on serving probabilities clipped to [1e-7,1-1e-7]. Raw sigmoid H also summarized.",
        "bootstrap_replicates": REPLICATES,
        "ci95": "Percentile cluster bootstrap on evaluation groups, image-weighted, conditional on fixed fit bounds.",
        "probe_protocol": "CPU single-view serving transforms and weights. Five levels of blank, five each Gaussian (128,45 SD) and uniform uint8 noise, inversion and 252-255 washout on first five sorted TB Normal PNGs. Score-only evaluated even on quality rejects. Combined rejection is the union.",
        "p2_2_rule": "Trigger dedicated input-eligibility classifier if pooled retention <98%, any cohort <95%, or any score-only probe escapes.",
        "scientific_limitations": [
            "Real external-hospital lateral, pediatric, CT and non-CXR cohorts are still required before clinical OOD certification.",
            "Retrospective reused archives, not a prospective independent test. ID retention excludes the input-quality check. VinDr lacks patient IDs. NIH/CheXpert identities reconstructed from notebook ordering, not embedded in the archive.",
            "Legacy models have only VinDr data despite the common provisional status. Float32 sigmoid probabilities from autocast can be rounded. Saturated p=1 replaced by 1-1e-7 for energy. Original logits cannot be recovered exactly.",
            "DenseNet raw 256px archive does not establish parity with serving CLAHE/morphology or multi-view entropy. Revalidate with matched preprocessing and TTA.",
            "Small correlated synthetic stress set cannot establish clinical sensitivity or specificity. An escaped probe demonstrates a failure at these bounds, not impossibility for every policy."
        ],
        "models": results,
    }
    config = json.loads(CONFIG.read_bytes())
    config.update(version="2.0.0-provisional", legacy_status="calibrated_legacy_densenet")
    config.pop("updated_at", None)
    config["profiles"].update({k: v["profile"] for k, v in results.items()})
    for path, obj in ((REPORT, report), (CONFIG, config)):
        path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if json.loads(path.read_bytes()) != obj:
            raise RuntimeError(f"Failed to verify {path}")


if __name__ == "__main__":
    main()
