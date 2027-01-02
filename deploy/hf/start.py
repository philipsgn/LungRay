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
V5_ID = "unified_convnext_v5_fpn64"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_config(path: Path, expected: str | None = None) -> dict:
    try:
        data = path.read_bytes()
        if expected is not None and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("SHA-256 mismatch")
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Restore the verified serving artifact {path}: {exc}") from exc


def validate_serving_artifacts(root: Path = Path("/app")) -> None:
    """Validate bundled contracts before any network calls, migrations or API startup."""
    configs = root / "configs"
    registry = _read_config(configs / "model_registry.json")
    models = registry.get("models")
    required = {"standard", "convnext_tiny", V5_ID, "wsol", "resnet50", "ag_mtcnet", "ensemble"}
    if registry.get("schema_version") != 1 or not isinstance(models, dict) or set(models) != required:
        raise RuntimeError("Invalid model_registry.json schema or missing model entries")
    for key, item in models.items():
        if (not isinstance(item, dict) or item.get("model_id") != key
                or item.get("ood_policy_profile") != key
                or (key != "ensemble" and not re.fullmatch("[a-f0-9]{64}", str(item.get("checkpoint_sha256"))))):
            raise RuntimeError(f"Invalid model_registry.json entry for {key}")
    for key, name in (("standard", "optimal_thresholds_20_11.json"),
                      ("convnext_tiny", "optimal_thresholds_convnext.json")):
        entry = models[key]
        config = _read_config(configs / name, entry.get("operating_thresholds_sha256") or "")
        if config.get("checkpoint_sha256") != entry["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint identity mismatch in {name}")
    entry = models[V5_ID]
    if (entry.get("input_resolution") != 512 or not entry.get("calibration_version")
            or entry.get("checkpoint_path") != "checkpoints/best_unified_convnext_v5_fpn64.pth"
            or entry.get("operating_thresholds_path") != "configs/v5_serving/operating_thresholds_v5.json"):
        raise RuntimeError("Invalid V5 contract in model_registry.json")
    for name, field in (("manifest.json", "manifest_sha256"), ("platt_l2_v5.json", "calibration_sha256"),
                        ("operating_thresholds_v5.json", "operating_thresholds_sha256"),
                        ("spatial_thresholds_v5.json", "spatial_thresholds_sha256")):
        artifact = _read_config(configs / "v5_serving" / name, entry.get(field) or "")
        if (artifact.get("model_id") != V5_ID or artifact.get("checkpoint_sha256") != entry["checkpoint_sha256"]
                or (name != "spatial_thresholds_v5.json" and artifact.get("class_order") != entry.get("class_order"))
                or (name == "manifest.json" and (artifact.get("checkpoint_name") != Path(entry["checkpoint_path"]).name
                    or artifact.get("img_size") != 512 or artifact.get("grid_size") != 64))
                or (name in {"platt_l2_v5.json", "operating_thresholds_v5.json"}
                    and artifact.get("calibration_version") != entry["calibration_version"])):
            raise RuntimeError(f"V5 registry identity mismatch in {name}")
    weights = root / entry["checkpoint_path"]
    if weights.exists() and _sha256_file(weights) != entry["checkpoint_sha256"]:
        raise RuntimeError(f"Bundled V5 checkpoint SHA-256 mismatch at {weights}")
    validate_privacy_artifacts(root)


def validate_privacy_artifacts(root: Path = Path("/app")) -> None:
    """Verify vendored MedDeID-VN profile, model card, and ONNX digest (reject LFS pointers)."""
    import sys

    privacy_dir = root / "configs" / "privacy"
    profile_path = privacy_dir / "vn_strict_v1.yaml"
    card_path = privacy_dir / "meddeid_burnin_vn_v3.model_card.json"
    onnx_path = privacy_dir / "meddeid_burnin_vn_v3.onnx"
    for p in (profile_path, card_path, onnx_path):
        if not p.is_file():
            raise RuntimeError(f"Missing vendored privacy artifact: {p}")
    # Reject unresolved Git LFS pointers before hashing/parsing.
    if onnx_path.stat().st_size < 1_000_000 or onnx_path.read_bytes()[:40].startswith(b"version https://git-lfs"):
        raise RuntimeError(f"Privacy ONNX artifact is invalid or an unresolved LFS pointer: {onnx_path}")
    card = _read_config(card_path)
    expected_sha = str(card.get("sha256", "")).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise RuntimeError("Invalid sha256 in meddeid_burnin_vn_v3.model_card.json")
    actual_sha = _sha256_file(onnx_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"Privacy ONNX SHA-256 mismatch at {onnx_path}: expected {expected_sha}, got {actual_sha}")
    vendor_dir = str((root / "src" / "vendor").resolve())
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)
    from meddeid_vn.config import load_profile  # noqa: PLC0415

    profile = load_profile(profile_path)
    if profile.mode != "whitelist_only" or not profile.quarantine.require_second_pass_ocr:
        raise RuntimeError("Privacy profile vn_strict_v1.yaml violates fail-closed whitelist/2nd-pass invariants")


def ensure_database_ready(root: Path = Path("/app")) -> None:
    """Migrate the configured persistent database and verify the actual serving schema."""
    from alembic import command
    from alembic.config import Config
    from alembic.runtime.migration import MigrationContext
    from alembic.script import ScriptDirectory
    from sqlalchemy import select
    from app.backend.database import Base, create_db_engine

    ini = root / "alembic.ini"
    if not ini.is_file() or not (root / "alembic/versions").is_dir():
        raise RuntimeError("Bundle alembic.ini and alembic/versions before starting the API")
    engine = None
    try:
        engine = create_db_engine()
        cfg = Config(str(ini))
        cfg.set_main_option("script_location", str(root / "alembic"))
        heads = ScriptDirectory.from_config(cfg).get_heads()
        if not heads:
            raise RuntimeError("No bundled migration revisions")
        command.upgrade(cfg, "head")
        with engine.connect() as connection:
            if set(MigrationContext.configure(connection).get_current_heads()) != set(heads):
                raise RuntimeError("Database revision does not match the bundled migrations")
            for table in Base.metadata.sorted_tables:
                connection.execute(select(table).limit(0)).close()
    except Exception as exc:
        raise RuntimeError("HF database readiness failed. Check LUNGRAY_DATABASE_URL, write access and Alembic migrations.") from exc
    finally:
        if engine is not None:
            engine.dispose()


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
    validate_serving_artifacts()
    configure_verified_serving()
    ensure_database_ready()
    os.execvp("uvicorn", ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"])
