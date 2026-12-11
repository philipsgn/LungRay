"""Provision verified serving checkpoints before starting the HF API."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
import tempfile

from typing import Optional

FILENAME = "best_model_20_11.pth"
CONVNEXT_FILENAME = "best_convnext_tiny.pth"
DENSE_UNET_FILENAME = "dense_unet_best.pth"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_checkpoint(root: Path = Path("/app")) -> Path:
    checkpoint = root / "checkpoints" / FILENAME
    config = json.loads((root / "configs/optimal_thresholds_20_11.json").read_text(encoding="utf-8"))
    expected = config["checkpoint_sha256"]
    if not checkpoint.is_file():
        repo = os.getenv("HF_MODEL_REPO")
        if not repo:
            raise RuntimeError("Checkpoint missing. Set HF_MODEL_REPO or provide checkpoints/best_model_20_11.pth.")
        from huggingface_hub import hf_hub_download
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkpoint.parent) as staging:
            source = hf_hub_download(repo_id=repo, filename=FILENAME,
                revision=os.getenv("HF_MODEL_REVISION", "main"), token=os.getenv("HF_TOKEN"), local_dir=staging)
            candidate = Path(source)
            downloaded_hash = _sha256_file(candidate)
            if downloaded_hash != expected:
                raise RuntimeError("Downloaded checkpoint SHA-256 does not match the bundled threshold artifact.")
            os.replace(candidate, checkpoint)
    actual = _sha256_file(checkpoint)
    if actual != expected:
        raise RuntimeError("Checkpoint SHA-256 does not match the bundled threshold artifact.")
    return checkpoint


def ensure_optional_convnext_checkpoint(root: Path = Path("/app")) -> Optional[Path]:
    """Download and verify ConvNeXt-Tiny only after explicit deployment opt-in."""
    root = root.resolve()
    checkpoint = root / "checkpoints" / CONVNEXT_FILENAME
    enabled = os.getenv("HF_CONVNEXT_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
    if not enabled:
        return None

    expected = os.getenv("CONVNEXT_CHECKPOINT_SHA256", "").strip().lower()
    if not expected:
        thresholds_path = Path(os.getenv("CONVNEXT_THRESHOLDS_PATH", str(root / "configs/optimal_thresholds_convnext.json")))
        if not thresholds_path.is_absolute():
            thresholds_path = root / thresholds_path
        if thresholds_path.is_file():
            try:
                config = json.loads(thresholds_path.read_text(encoding="utf-8"))
                expected = str(config.get("checkpoint_sha256", "")).strip().lower()
            except Exception:
                expected = ""

    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError(
            "ConvNeXt checkpoint verification requires CONVNEXT_CHECKPOINT_SHA256 or "
            "configs/optimal_thresholds_convnext.json with checkpoint_sha256."
        )

    if not checkpoint.is_file():
        repo = os.getenv("HF_MODEL_REPO")
        if not repo:
            raise RuntimeError("ConvNeXt checkpoint missing. Set HF_MODEL_REPO or bundle checkpoints/best_convnext_tiny.pth.")
        from huggingface_hub import hf_hub_download
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkpoint.parent) as staging:
            source = hf_hub_download(
                repo_id=repo,
                filename=CONVNEXT_FILENAME,
                revision=os.getenv("HF_MODEL_REVISION", "main"),
                token=os.getenv("HF_TOKEN"),
                local_dir=staging,
            )
            candidate = Path(source)
            downloaded_hash = _sha256_file(candidate)
            if downloaded_hash != expected:
                raise RuntimeError("Downloaded ConvNeXt checkpoint SHA-256 does not match expected hash.")
            os.replace(candidate, checkpoint)

    actual = _sha256_file(checkpoint)
    if actual != expected:
        raise RuntimeError("ConvNeXt checkpoint SHA-256 does not match expected hash.")
    return checkpoint


def ensure_optional_dense_unet_checkpoint(root: Path = Path("/app")) -> Optional[Path]:
    """Download and verify Dense-UNet gate weights when ConvNeXt config specifies input_pipeline_identity."""
    root = root.resolve()
    if not (os.getenv("HF_CONVNEXT_ENABLED", "0").strip().lower() in {"1", "true", "yes"}):
        return None
    thresholds_path = Path(os.getenv("CONVNEXT_THRESHOLDS_PATH", str(root / "configs/optimal_thresholds_convnext.json")))
    if not thresholds_path.is_absolute():
        thresholds_path = root / thresholds_path
    expected = os.getenv("DENSE_UNET_SHA256", "").strip().lower()
    if not expected and thresholds_path.is_file():
        try:
            config = json.loads(thresholds_path.read_text(encoding="utf-8"))
            identity = config.get("input_pipeline_identity")
            if isinstance(identity, dict):
                expected = str(identity.get("gate_sha256", "")).strip().lower()
        except Exception:
            expected = ""
    if not expected:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError("Invalid gate_sha256 in Dense-UNet gate configuration.")
    checkpoint = Path(os.getenv("DENSE_UNET_CHECKPOINT", str(root / "checkpoints" / DENSE_UNET_FILENAME)))
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    if not checkpoint.is_file():
        repo = os.getenv("HF_MODEL_REPO")
        if not repo:
            raise RuntimeError("Dense-UNet checkpoint missing. Set HF_MODEL_REPO or bundle checkpoints/dense_unet_best.pth.")
        from huggingface_hub import hf_hub_download
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkpoint.parent) as staging:
            source = hf_hub_download(
                repo_id=repo,
                filename=DENSE_UNET_FILENAME,
                revision=os.getenv("HF_MODEL_REVISION", "main"),
                token=os.getenv("HF_TOKEN"),
                local_dir=staging,
            )
            candidate = Path(source)
            if _sha256_file(candidate) != expected:
                raise RuntimeError("Downloaded Dense-UNet checkpoint SHA-256 does not match expected hash.")
            os.replace(candidate, checkpoint)
    if _sha256_file(checkpoint) != expected:
        raise RuntimeError("Dense-UNet checkpoint SHA-256 does not match expected hash.")
    return checkpoint


def configure_verified_serving(root: Path = Path("/app")) -> tuple[Path, Optional[Path]]:
    """Share checkpoint verification and profile selection across HF entrypoints."""
    root = root.resolve()
    # Deployment must not inherit local auto-discovery when opt-in is absent.
    os.environ.setdefault("HF_CONVNEXT_ENABLED", "0")
    standard_path = ensure_checkpoint(root)
    convnext_path = ensure_optional_convnext_checkpoint(root)
    dense_unet_path = ensure_optional_dense_unet_checkpoint(root) if convnext_path is not None else None
    os.environ["CHECKPOINT_PATH"] = str(standard_path)
    profile = os.getenv("LUNGRAY_SERVING_PROFILE", "standard").strip().lower()
    if convnext_path is not None:
        os.environ["CONVNEXT_CHECKPOINT"] = str(convnext_path)
        if dense_unet_path is not None:
            os.environ["DENSE_UNET_CHECKPOINT"] = str(dense_unet_path)
        if profile == "standard":
            profile = "standard_convnext"
    else:
        # Do not retain a stale verified path from an earlier bootstrap.
        os.environ.pop("CONVNEXT_CHECKPOINT", None)
    os.environ["LUNGRAY_SERVING_PROFILE"] = profile
    return standard_path, convnext_path


if __name__ == "__main__":
    os.chdir("/app")
    configure_verified_serving()
    os.execvp("uvicorn", ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"])
