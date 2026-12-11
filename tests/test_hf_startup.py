"""HF startup provisions a verified single checkpoint without embedded credentials."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from deploy.hf.start import (
    CONVNEXT_FILENAME,
    FILENAME,
    configure_verified_serving,
    ensure_checkpoint,
    ensure_optional_convnext_checkpoint,
)


@pytest.fixture(autouse=True)
def isolate_bootstrap_environment(monkeypatch):
    """Bootstrap writes env itself; register original values even when absent."""
    for name in ("HF_CONVNEXT_ENABLED", "CHECKPOINT_PATH", "CONVNEXT_CHECKPOINT", "LUNGRAY_SERVING_PROFILE"):
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)


def prepare(root, contents=b"test-only-checkpoint"):
    (root / "configs").mkdir()
    (root / "configs/optimal_thresholds_20_11.json").write_text(json.dumps({"checkpoint_sha256": hashlib.sha256(contents).hexdigest()}))
    return contents


def test_hf_existing_checkpoint_verified_without_hub(tmp_path):
    data = prepare(tmp_path)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / FILENAME).write_bytes(data)
    assert ensure_checkpoint(tmp_path).read_bytes() == data
    (tmp_path / "checkpoints" / FILENAME).write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256"):
        ensure_checkpoint(tmp_path)


def test_hf_missing_checkpoint_requires_repository(tmp_path, monkeypatch):
    prepare(tmp_path)
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    with pytest.raises(RuntimeError, match="HF_MODEL_REPO"):
        ensure_checkpoint(tmp_path)


def test_hf_download_verifies_before_installing(tmp_path, monkeypatch):
    data = prepare(tmp_path)
    monkeypatch.setenv("HF_MODEL_REPO", "owner/model")
    def download(**kwargs):
        assert kwargs["repo_id"] == "owner/model" and kwargs["filename"] == FILENAME
        path = Path(kwargs["local_dir"]) / FILENAME
        path.write_bytes(data)
        return str(path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    assert ensure_checkpoint(tmp_path).read_bytes() == data
    assert [path.name for path in (tmp_path / "checkpoints").iterdir()] == [FILENAME]


def test_hf_optional_convnext_disabled_returns_none(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_CONVNEXT_ENABLED", raising=False)
    assert ensure_optional_convnext_checkpoint(tmp_path) is None


def test_hf_optional_convnext_verifies_hash_and_downloads_when_enabled(tmp_path, monkeypatch):
    data = b"convnext-inference-weights"
    expected_sha = hashlib.sha256(data).hexdigest()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/optimal_thresholds_convnext.json").write_text(
        json.dumps({"checkpoint_sha256": expected_sha}), encoding="utf-8"
    )
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    monkeypatch.setenv("HF_MODEL_REPO", "owner/model")
    monkeypatch.delenv("CONVNEXT_CHECKPOINT_SHA256", raising=False)

    def download(**kwargs):
        assert kwargs["repo_id"] == "owner/model" and kwargs["filename"] == CONVNEXT_FILENAME
        path = Path(kwargs["local_dir"]) / CONVNEXT_FILENAME
        path.write_bytes(data)
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    installed = ensure_optional_convnext_checkpoint(tmp_path)
    assert installed is not None and installed.read_bytes() == data

    installed.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256"):
        ensure_optional_convnext_checkpoint(tmp_path)


@pytest.mark.parametrize("flag", [None, "0", "false", "no"])
def test_hf_disabled_convnext_does_not_inspect_bundled_weights(tmp_path, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("HF_CONVNEXT_ENABLED", raising=False)
    else:
        monkeypatch.setenv("HF_CONVNEXT_ENABLED", flag)
    (tmp_path / "checkpoints").mkdir()
    bundled = tmp_path / "checkpoints" / CONVNEXT_FILENAME
    bundled.write_bytes(b"unverified optional bytes")
    monkeypatch.delenv("CONVNEXT_CHECKPOINT_SHA256", raising=False)
    assert ensure_optional_convnext_checkpoint(tmp_path) is None
    assert bundled.read_bytes() == b"unverified optional bytes"


@pytest.mark.parametrize("expected", ["", "None", "f" * 63, "g" * 64])
def test_hf_enabled_requires_valid_sha_before_download(tmp_path, monkeypatch, expected):
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "true")
    monkeypatch.setenv("HF_MODEL_REPO", "owner/model")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT_SHA256", expected)
    monkeypatch.setenv("CONVNEXT_THRESHOLDS_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda **kwargs: pytest.fail("invalid SHA must fail before network")))
    with pytest.raises(RuntimeError, match="SHA256|SHA-256"):
        ensure_optional_convnext_checkpoint(tmp_path)
    assert not (tmp_path / "checkpoints").exists()


def test_hf_corrupt_convnext_download_is_never_installed_or_left_staged(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    monkeypatch.setenv("HF_MODEL_REPO", "owner/model")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT_SHA256", hashlib.sha256(b"trusted").hexdigest())
    def download(**kwargs):
        target = Path(kwargs["local_dir"]) / CONVNEXT_FILENAME
        target.write_bytes(b"corrupt")
        return str(target)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    with pytest.raises(RuntimeError, match="SHA-256"):
        ensure_optional_convnext_checkpoint(tmp_path)
    assert list((tmp_path / "checkpoints").iterdir()) == []


@pytest.mark.parametrize("enabled,profile,expected_profile", [(False, "standard", "standard"),
    (False, "auto", "auto"), (True, "standard", "standard_convnext"), (True, "auto", "auto")])
def test_shared_hf_bootstrap_profiles_and_verified_paths(tmp_path, monkeypatch, enabled, profile, expected_profile):
    data = prepare(tmp_path)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / FILENAME).write_bytes(data)
    optional = checkpoint_dir / CONVNEXT_FILENAME
    optional.write_bytes(b"convnext")
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1" if enabled else "0")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT_SHA256", hashlib.sha256(b"convnext").hexdigest())
    monkeypatch.setenv("LUNGRAY_SERVING_PROFILE", profile)
    monkeypatch.setenv("CONVNEXT_CHECKPOINT", "stale-path")
    monkeypatch.setenv("CHECKPOINT_PATH", "stale-standard")
    standard, convnext = configure_verified_serving(tmp_path)
    assert standard == checkpoint_dir / FILENAME
    assert convnext == (optional if enabled else None)
    assert os.environ["LUNGRAY_SERVING_PROFILE"] == expected_profile
    assert os.environ.get("CONVNEXT_CHECKPOINT") == (str(optional) if enabled else None)


def test_hf_relative_root_resolves_default_threshold_path_once(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    (root / "configs").mkdir(parents=True)
    (root / "checkpoints").mkdir()
    data = b"convnext"
    checkpoint = root / "checkpoints" / CONVNEXT_FILENAME
    checkpoint.write_bytes(data)
    (root / "configs/optimal_thresholds_convnext.json").write_text(
        json.dumps({"checkpoint_sha256": hashlib.sha256(data).hexdigest()}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_CONVNEXT_ENABLED", "1")
    monkeypatch.delenv("CONVNEXT_THRESHOLDS_PATH", raising=False)
    monkeypatch.delenv("CONVNEXT_CHECKPOINT_SHA256", raising=False)
    assert ensure_optional_convnext_checkpoint(Path("bundle")) == checkpoint


def test_hf_default_optout_is_explicit_even_with_auto_profile(tmp_path, monkeypatch):
    data = prepare(tmp_path)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / FILENAME).write_bytes(data)
    (tmp_path / "checkpoints" / CONVNEXT_FILENAME).write_bytes(b"unverified")
    monkeypatch.delenv("HF_CONVNEXT_ENABLED", raising=False)
    monkeypatch.setenv("LUNGRAY_SERVING_PROFILE", "auto")
    monkeypatch.setenv("CHECKPOINT_PATH", "old-standard")
    monkeypatch.setenv("CONVNEXT_CHECKPOINT", "old-optional")
    _, optional = configure_verified_serving(tmp_path)
    assert optional is None and os.environ["HF_CONVNEXT_ENABLED"] == "0"
    assert "CONVNEXT_CHECKPOINT" not in os.environ


def test_hf_entrypoints_share_bootstrap_and_docker_bundles_optional_artifacts():
    import ast
    root = Path(__file__).resolve().parents[1]
    for relative in ("deploy/hf/start.py", "deploy/hf_gradio/run_api.py"):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"))
        assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id == "configure_verified_serving" for node in ast.walk(tree))
    allowlist = (root / "Dockerfile.hf.dockerignore").read_text().splitlines()
    assert "!configs/optimal_thresholds_convnext.json" in allowlist
    assert "!checkpoints/best_convnext_tiny.pth" in allowlist


@pytest.mark.parametrize("case", ["disabled", "no_repo", "bad_download", "good_download", "bad_local"])
def test_hf_ag_gate_provisioning_fails_closed_and_publishes_only_verified_bytes(tmp_path,monkeypatch,case):
    from deploy.hf.start import ensure_optional_dense_unet_checkpoint,DENSE_UNET_FILENAME
    data=b"verified dense unet fixture"
    for key in ("DENSE_UNET_SHA256","DENSE_UNET_CHECKPOINT","CONVNEXT_THRESHOLDS_PATH","HF_MODEL_REPO"):
        monkeypatch.delenv(key,raising=False)
    monkeypatch.setenv("HF_CONVNEXT_ENABLED","0" if case=="disabled" else "1")
    if case=="disabled":
        assert ensure_optional_dense_unet_checkpoint(tmp_path) is None
        return
    (tmp_path/"configs").mkdir()
    (tmp_path/"configs/optimal_thresholds_convnext.json").write_text(json.dumps({"input_pipeline_identity":{"gate_sha256":hashlib.sha256(data).hexdigest()}}))
    checkpoint=tmp_path/"checkpoints"/DENSE_UNET_FILENAME
    if case=="bad_local":
        checkpoint.parent.mkdir();checkpoint.write_bytes(b"corrupt")
        with pytest.raises(RuntimeError,match="SHA-256"):
            ensure_optional_dense_unet_checkpoint(tmp_path)
        return
    if case=="no_repo":
        with pytest.raises(RuntimeError,match="HF_MODEL_REPO"):
            ensure_optional_dense_unet_checkpoint(tmp_path)
        return
    monkeypatch.setenv("HF_MODEL_REPO","fixture/model")
    def download(**kw):
        assert kw["filename"]==DENSE_UNET_FILENAME
        staged=Path(kw["local_dir"])/DENSE_UNET_FILENAME
        staged.write_bytes(data if case=="good_download" else b"corrupt")
        return str(staged)
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(hf_hub_download=download))
    if case=="bad_download":
        with pytest.raises(RuntimeError,match="SHA-256"):
            ensure_optional_dense_unet_checkpoint(tmp_path)
        assert not checkpoint.exists() and list(checkpoint.parent.iterdir())==[]
    else:
        assert ensure_optional_dense_unet_checkpoint(tmp_path).read_bytes()==data
        assert list(checkpoint.parent.iterdir())==[checkpoint]
