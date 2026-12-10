"""Download and verify the single serving checkpoint before starting uvicorn."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

from typing import Optional

FILENAME = "best_model_20_11.pth"
CONVNEXT_FILENAME = "best_convnext_tiny.pth"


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
    """Download and verify ConvNeXt-Tiny inference weights when enabled or bundled."""
    checkpoint = root / "checkpoints" / CONVNEXT_FILENAME
    enabled = os.getenv("HF_CONVNEXT_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
    if not enabled and not checkpoint.is_file():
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

    if not expected:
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


if __name__ == "__main__":
    ensure_checkpoint()
    os.environ["LUNGRAY_SERVING_PROFILE"] = "standard"
    os.environ["CHECKPOINT_PATH"] = "/app/checkpoints/" + FILENAME
    os.execvp("uvicorn", ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"])
