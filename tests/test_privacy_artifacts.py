"""Phase 1 tests: vendored MedDeID-VN artifacts, SHA-256 pinning, and runtime parity."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from deploy.hf.start import validate_privacy_artifacts, validate_serving_artifacts

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_ONNX_SHA256 = "0d233f08b64e715e92cee44a498eb0fc975b3a3d6cc34e114181f5b3efe0c2db"


def test_vendored_privacy_artifacts_and_serving_contract_pass() -> None:
    validate_serving_artifacts(ROOT)
    validate_privacy_artifacts(ROOT)


def test_vendored_meddeid_imports_and_profile_invariants() -> None:
    vendor_dir = str((ROOT / "src" / "vendor").resolve())
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)
    from meddeid_vn.config import load_profile
    from meddeid_vn.models import PipelineStatus, QuarantineReason
    from meddeid_vn.quarantine import run_deid_pipeline

    assert PipelineStatus.CLEAN == "CLEAN"
    assert PipelineStatus.QUARANTINE == "QUARANTINE"
    assert QuarantineReason.RESIDUAL_TEXT_SECOND_PASS == "RESIDUAL_TEXT_SECOND_PASS"
    assert callable(run_deid_pipeline)

    profile = load_profile(ROOT / "configs" / "privacy" / "vn_strict_v1.yaml")
    assert profile.profile_id == "vn_strict_v1"
    assert profile.mode == "whitelist_only"
    assert profile.quarantine.require_second_pass_ocr is True


def test_validate_privacy_artifacts_rejects_tampered_onnx(tmp_path: Path) -> None:
    dst_privacy = tmp_path / "configs" / "privacy"
    dst_privacy.mkdir(parents=True)
    for name in ("vn_strict_v1.yaml", "meddeid_burnin_vn_v3.model_card.json"):
        shutil.copy2(ROOT / "configs" / "privacy" / name, dst_privacy / name)
    (tmp_path / "src" / "vendor").mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "vendor" / "meddeid_vn", tmp_path / "src" / "vendor" / "meddeid_vn")

    # Tampered full-size bytes must fail SHA-256 verification.
    (dst_privacy / "meddeid_burnin_vn_v3.onnx").write_bytes(b"\x00" * 1_100_000)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        validate_privacy_artifacts(tmp_path)

    # Unresolved Git LFS pointer must also fail immediately.
    (dst_privacy / "meddeid_burnin_vn_v3.onnx").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:" + EXPECTED_ONNX_SHA256.encode()
    )
    with pytest.raises(RuntimeError, match="LFS pointer"):
        validate_privacy_artifacts(tmp_path)


def test_runtime_config_files_allowlist_privacy_artifacts() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    hf_ignore = (ROOT / "Dockerfile.hf.dockerignore").read_text(encoding="utf-8")
    dockerfile_backend = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    dockerfile_hf = (ROOT / "Dockerfile.hf").read_text(encoding="utf-8")
    assert "!configs/privacy/meddeid_burnin_vn_v3.onnx" in gitignore
    assert "!configs/privacy/**" in hf_ignore
    assert "python:3.11-slim" in dockerfile_backend
    assert "PYTHONPATH=/app:/app/src/vendor" in dockerfile_backend
    assert "PYTHONPATH=/app:/app/src/vendor" in dockerfile_hf
