"""Notebook JSON/AST and offline/bootstrap/empty-quota integration contracts.

Control-flow doubles do not represent CUDA execution or medical measurements.
"""
import ast
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
NB11 = ROOT / "notebooks/11_train_convnext_tiny_kaggle.ipynb"
NB09 = ROOT / "notebooks/09_finetune_ag_mtcnet_backbones.ipynb"
NB12 = ROOT / "notebooks/12_train_ag_convnext_tiny_kaggle.ipynb"


def check_fixture_disk_guard(cells, work_root, monkeypatch):
    """Exercise the real preflight boundary independently of the host disk."""
    tree = ast.parse("".join(cells[2]["source"]))
    guard = next(node for node in tree.body if isinstance(node, ast.If)
                 and "shutil.disk_usage" in ast.unparse(node.test))
    code = compile(ast.Module(body=[guard], type_ignores=[]), "disk-preflight", "exec")
    free = 2 * 1024**3 - 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free))
    with pytest.raises(RuntimeError, match="Insufficient checkpoint disk space"):
        exec(code, {"shutil": shutil, "WORK_ROOT": work_root})
    free += 1  # full control-flow fixture runs exactly at the accepted boundary


def notebook(path):
    return json.loads(path.read_text(encoding="utf-8"))


def function(name, nb_path=NB11):
    for cell in notebook(nb_path)["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                namespace = dict(Path=Path, os=os, sys=sys, subprocess=subprocess,
                                 importlib=importlib, torch=torch, pd=pd, time=time)
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(nb_path), "exec"), namespace)
                return namespace[name]
    raise AssertionError(name)


@pytest.mark.parametrize("path", [NB11, NB09, NB12])
def test_notebook_json_and_every_code_cell_ast(path):
    data = notebook(path)
    assert data["nbformat"] == 4
    assert data["nbformat_minor"] >= 5
    assert len({c["id"] for c in data["cells"]}) == len(data["cells"])
    for idx, cell in enumerate(data["cells"]):
        assert cell["cell_type"] in {"code", "markdown", "raw"}
        assert isinstance(cell["source"], (list, str))
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        tree = ast.parse(source, filename=f"{path.name}:cell{idx}")
        compile(tree, f"{path.name}:cell{idx}", "exec")
        assert cell["execution_count"] is None and cell["outputs"] == []
        assert "display(Image(" not in source
        assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "display" for node in ast.walk(tree))


def fake_repository(path):
    (path / "src/models").mkdir(parents=True)
    (path / "kaggle").mkdir()
    (path / "src/models/trainer.py").write_text("# fixture", encoding="utf-8")
    (path / "kaggle/train_multitask_kaggle.py").write_text("# fixture", encoding="utf-8")
    return path


def test_existing_repository_never_pulls_even_with_network_allowed(tmp_path, monkeypatch):
    repo = fake_repository(tmp_path / "working/LungRay")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("no source mutation"))
    assert function("resolve_notebook_repository")(tmp_path / "working", tmp_path / "input", "", "", True) == repo


def test_offline_mounted_repository_is_found_without_git_or_network(tmp_path, monkeypatch):
    repo = fake_repository(tmp_path / "input/datasets/owner/repo")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("no network"))
    assert function("resolve_notebook_repository")(tmp_path / "working", tmp_path / "input", "", "", False) == repo
    with pytest.raises(FileNotFoundError, match="Offline"):
        function("resolve_notebook_repository")(tmp_path / "other", tmp_path / "absent", "", "", False)


def test_ambiguous_or_wrong_repository_revision_fails_without_reset(tmp_path, monkeypatch):
    first = fake_repository(tmp_path / "input/first")
    fake_repository(tmp_path / "input/second")
    with pytest.raises(RuntimeError, match="Multiple"):
        function("resolve_notebook_repository")(tmp_path / "work", tmp_path / "input", "", "", False)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "aaaaaaa\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("never reset an existing checkout"))
    with pytest.raises(RuntimeError, match="mismatch"):
        function("resolve_notebook_repository")(tmp_path / "work", tmp_path / "input", str(first), "bbbbbbb", True)


def test_missing_offline_dependency_does_not_invoke_pip(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "timm" else object())
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("offline pip must not touch network"))
    with pytest.raises(RuntimeError, match="Offline dependencies missing"):
        function("ensure_notebook_dependencies")(False, "")


def test_installed_dependencies_skip_pip_and_wheelhouse_is_explicit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    function("ensure_notebook_dependencies")(True, "")
    assert not calls
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "timm" else object())
    function("ensure_notebook_dependencies")(False, str(tmp_path))
    assert "--no-index" in calls[0][0] and "--find-links" in calls[0][0]
    assert calls[0][0][-1] == "timm"
    assert calls[0][1]["check"] is True


@pytest.mark.parametrize("content", [b"", b"\n", b"epoch,train_loss\n"])
def test_empty_quota_history_can_be_inspected(content, tmp_path):
    path = tmp_path / "training_history.csv"
    path.write_bytes(content)
    assert function("read_notebook_history")(path).empty
    assert function("read_notebook_history")(tmp_path / "absent.csv").empty


def test_first_trained_checkpoint_can_resume_without_a_best(tmp_path):
    last, best = tmp_path / "last.pth", tmp_path / "best.pth"
    torch.save(dict(stage="trained", best_val_score=-1, backbone_name="convnext_tiny", img_size=512), last)
    assert function("verify_notebook_resume")(last, best)
    torch.save(dict(stage="validated", best_val_score=0.7, backbone_name="convnext_tiny", img_size=512), last)
    with pytest.raises(FileNotFoundError, match="matching best"):
        function("verify_notebook_resume")(last, best)


def test_all_nb11_cells_survive_empty_quota_and_resume_without_pretrained(tmp_path, monkeypatch):
    import train_kaggle
    import src.data.ingestion as ingestion
    import src.models.backbones as backbones
    monkeypatch.chdir(tmp_path)
    for key in ("LUNGRAY_PRETRAINED_WEIGHTS", "PYTHONUNBUFFERED", "NO_ALBUMENTATIONS_UPDATE"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    monkeypatch.setenv("LUNGRAY_REPO_SOURCE", str(ROOT))
    monkeypatch.setenv("LUNGRAY_OFFLINE", "1")
    monkeypatch.setenv("LUNGRAY_NUM_WORKERS", "0")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: json.dumps(dict(available=True, name="control-flow fixture", vram_gib=16, torch="fixture", cuda="fixture")))
    nih = pd.DataFrame({"Patient ID": range(100), "filename": [f"n{i}.png" for i in range(100)], "split": ["train"] * 70 + ["val"] * 10 + ["test"] * 20})
    covid = pd.DataFrame({"patient_id": range(100), "filename": [f"c{i}.png" for i in range(100)], "split": nih["split"], "data_source": ["source"] * 100, "label": [i % 2 for i in range(100)]})
    nih.to_csv(tmp_path / "nih.csv", index=False)
    (tmp_path / "tb.csv").write_text("patient_id,split,label\nt1,train,0\n", encoding="utf-8")
    paths = dict(output_dir=str(tmp_path / "checkpoints"), results_dir=str(tmp_path / "results"), split_dir=str(tmp_path), nih_split_csv=str(tmp_path / "nih.csv"), tb_split_csv=str(tmp_path / "tb.csv"), covid_dir=str(tmp_path), missing=[])
    monkeypatch.setattr(ingestion, "resolve_dataset_paths", lambda: dict(paths))
    monkeypatch.setattr(ingestion, "load_covid_dataframe", lambda *a, **kw: covid.copy())
    warmed = []
    def encoder(*args, **kwargs):
        warmed.append(True)
        model = torch.nn.Linear(1, 1)
        model.pretrained_loaded = True
        return model, 768
    monkeypatch.setattr(backbones, "build_backbone", encoder)
    launched = []
    def child(command, **kwargs):
        assert "--resume" not in command
        assert "-u" in command and kwargs["env"]["LUNGRAY_OFFLINE"] == "1"
        assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
        assert "--max-val-batches" in command
        assert kwargs["cwd"] == str(tmp_path)
        assert Path(kwargs["env"]["LUNGRAY_PRETRAINED_WEIGHTS"]).is_file()
        launched.append(command)
        results = tmp_path / "results/convnext_tiny"; results.mkdir(parents=True, exist_ok=True)
        (results / "run_summary.json").write_text(json.dumps(dict(calibration_status="deferred_quota_no_validated_checkpoint", checkpoint_path=None)), encoding="utf-8")
        (results / "training_history.csv").write_text("\n", encoding="utf-8")
        return SimpleNamespace(stdout=io.StringIO("[Epoch 01] fixture streaming log\n"), wait=lambda: 0)
    monkeypatch.setattr(subprocess, "Popen", child)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("no implicit pip/git calls"))
    namespace = {}
    cells = notebook(NB11)["cells"]
    check_fixture_disk_guard(cells, tmp_path, monkeypatch)
    for index in range(1, len(cells)):
        exec(compile("".join(cells[index]["source"]), f"nb11-cell{index}", "exec"), namespace)
    assert len(launched) == len(warmed) == 1
    assert namespace["df_hist"].empty
    # No checkpoint was completed: a smaller-batch retry can update the identity.
    namespace["BATCH_SIZE"] = 8
    exec(compile("".join(cells[2]["source"]), "retry-preflight", "exec"), namespace)
    assert len(warmed) == 2
    checkpoint = tmp_path / "checkpoints/convnext_tiny/last_model.pth"
    torch.save(dict(stage="trained", best_val_score=-1, backbone_name="convnext_tiny", img_size=512), checkpoint)
    monkeypatch.setattr(backbones, "build_backbone", lambda *a, **kw: pytest.fail("resume must not warm/download pretrained"))
    exec(compile("".join(cells[2]["source"]), "resume-preflight", "exec"), namespace)
    assert namespace["RESUMING"] is True
    namespace["BATCH_SIZE"] = 16
    with pytest.raises(RuntimeError, match="configuration/code/split"):
        exec(compile("".join(cells[2]["source"]), "changed-resume", "exec"), namespace)


def test_nb09_checkpoint_directory_survives_clone_cleanup(tmp_path):
    source = "".join(notebook(NB09)["cells"][6]["source"])
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ckpt_dir" for t in n.targets))
    namespace = dict(WORK=tmp_path / "working")
    exec(compile(ast.Module(body=[node], type_ignores=[]), "nb09-output", "exec"), namespace)
    assert namespace["ckpt_dir"] == tmp_path / "working/checkpoints/ag_mtcnet"


def test_nb09_cleanup_does_not_delete_notebook11_repository(tmp_path, monkeypatch):
    cells = notebook(NB09)["cells"]
    source = "".join(cells[8]["source"]).split("# 7. Lean Kaggle output cleanup", 1)[1].split("\n", 1)[1]
    work = tmp_path / "working"; work.mkdir()
    other_repo = work / "LungRay"; other_repo.mkdir()
    for name in ("ag_mtcnet_best.pth", "ag_mtcnet_thresholds.json", "ag_mtcnet_training_history.csv", "ag_mtcnet_training_curves.png"):
        (work / name).write_bytes(b"fixture")
    calls = []
    namespace = dict(IS_KAGGLE=True, WORK=work, Path=Path, REPO=other_repo, OWNED_TEMP_REPO=False, os=os, shutil=SimpleNamespace(rmtree=lambda path: calls.append(path)))
    exec(compile(source, "nb09-cleanup", "exec"), namespace)
    assert not calls and other_repo.is_dir()


def test_explicit_pretrained_path_is_resolved_and_missing_path_is_actionable(tmp_path, monkeypatch):
    from src.models.backbones import _find_local_weights
    weights = tmp_path / "mounted-file.pth"; weights.write_bytes(b"fixture")
    monkeypatch.setenv("LUNGRAY_PRETRAINED_WEIGHTS", str(weights))
    assert _find_local_weights("convnext_tiny") == str(weights.resolve())
    monkeypatch.setenv("LUNGRAY_PRETRAINED_WEIGHTS", str(tmp_path / "absent.pth"))
    with pytest.raises(FileNotFoundError, match="LUNGRAY_PRETRAINED_WEIGHTS"):
        _find_local_weights("convnext_tiny")


def test_notebook09_calibrates_validation_before_heldout_test_evaluation():
    source = "".join(notebook(NB09)["cells"][8]["source"])
    assert source.index('val_full, val_preds = evaluate_heads(val_loaders') < source.index('thresholds_a = tune_youden')
    assert source.index('thresholds_c = tune_youden') < source.index('test_metrics = evaluate_heads(test_loaders')
    assert 'y_a, p_a = val_preds["a"]' in source
    assert 'y_b, p_b = val_preds["b"]' in source
    assert 'y_c, p_c = val_preds["c"]' in source
    # The training/checkpoint-selection cell must never run inference on test loaders.
    assert "test_loaders" not in "".join(notebook(NB09)["cells"][7]["source"])


@pytest.mark.parametrize("path", [NB11, NB12])
def test_notebook_launch_has_unbuffered_full_caps_and_preserves_offline_parameter(path):
    data = notebook(path)
    assert data["cells"][1]["metadata"]["tags"] == ["parameters"]
    preflight = "".join(data["cells"][2]["source"])
    launch = "".join(data["cells"][3]["source"])
    assert '"0" if ALLOW_NETWORK else "1"' in preflight
    assert '["git", "-C", str(repo_dir), "pull"' not in preflight
    assert 'env = os.environ.copy()' in launch
    assert 'env["LUNGRAY_OFFLINE"] = "0"' not in launch
    assert '"-u"' in launch and '"--max-val-batches", str(MAX_VAL_BATCHES)' in launch
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                assert any(kw.arg == "flush" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords)


def test_notebook_budget_counts_bootstrap_and_zero_is_only_explicit_disable(monkeypatch):
    monkeypatch.setattr(time, "monotonic", lambda: 120.0)
    budget = function("remaining_notebook_runtime")
    assert budget(5, 0) == 3.0
    assert budget(1, 0) == 0.0
    assert budget(0, 0) == 0.0


def test_expired_bootstrap_does_not_launch_child_with_zero_disabling_quota(tmp_path, monkeypatch):
    from src.models.trainer import atomic_output
    summary_root = tmp_path / "results"
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("expired budget must not spawn training"))
    namespace = dict(os=os, sys=sys, Path=Path, json=json, subprocess=subprocess, atomic_output=atomic_output,
                     ckpt_dir=tmp_path, best_ckpt=tmp_path / "absent-best.pth", paths={"results_dir": str(summary_root)},
                     REPO=ROOT, WORK_ROOT=tmp_path, EPOCHS=25, BATCH_SIZE=16, MAX_BATCHES=0, MAX_VAL_BATCHES=0,
                     PATIENCE=4, MIN_DELTA=0.001, MAX_RUNTIME_MINUTES=1, NOTEBOOK_STARTED=0,
                     NUM_WORKERS=0, RESUMING=False, remaining_notebook_runtime=lambda *args: 0.0,
                     stream_notebook_training=lambda *a, **kw: pytest.fail("no expired child"))
    source = "".join(notebook(NB11)["cells"][3]["source"])
    exec(compile(source, "nb11-expired-before-launch", "exec"), namespace)
    summary = json.loads((summary_root / "convnext_tiny/run_summary.json").read_text())
    assert summary["checkpoint_path"] is summary["thresholds_path"] is None
    assert summary["calibration_status"] == "deferred_quota_before_launch"


def test_child_logs_are_streamed_and_nonzero_exit_is_not_swallowed(monkeypatch, capsys):
    closed = []
    class Output(io.StringIO):
        def close(self):
            closed.append(True)
            super().close()
    process = SimpleNamespace(stdout=Output("[Epoch 1] Loss A/B/C\n[Quota Guard] deferred\n"), wait=lambda: 2, poll=lambda: 2)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: process)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        function("stream_notebook_training")(["python", "train.py"], {}, Path.cwd())
    assert exc.value.returncode == 2
    output = capsys.readouterr().out
    assert "[Epoch 1]" in output and "[Quota Guard]" in output
    assert closed == [True]


def test_interrupting_notebook_stops_child_instead_of_orphaning_gpu_work(monkeypatch):
    calls = []
    class InterruptedOutput:
        def __iter__(self):
            raise KeyboardInterrupt()
        def close(self):
            calls.append("close")
    process = SimpleNamespace(stdout=InterruptedOutput(), poll=lambda: None,
                              terminate=lambda: calls.append("terminate"), wait=lambda **kwargs: calls.append("wait"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: process)
    with pytest.raises(KeyboardInterrupt):
        function("stream_notebook_training")(["python", "train.py"], {}, Path.cwd())
    assert calls == ["terminate", "wait", "close"]


def test_nb12_ag_convnext_discovers_checkpoints_and_isolates_run_tag(tmp_path):
    gate_dir = tmp_path / "input/seg"
    gate_dir.mkdir(parents=True)
    gate_file = gate_dir / "dense_unet_best.pth"
    gate_file.write_bytes(b"gate")
    resolved = function("resolve_checkpoint_artifact", NB12)(
        "", ["dense_unet_best.pth"], [tmp_path / "working", tmp_path / "input"]
    )
    assert resolved == gate_file
    with pytest.raises(FileNotFoundError, match="Missing required checkpoint"):
        function("resolve_checkpoint_artifact", NB12)(
            "", ["missing.pth"], [tmp_path / "input"]
        )
    launch_src = "".join(notebook(NB12)["cells"][3]["source"])
    assert "--run-tag" in launch_src and "--anatomical-gate-checkpoint" in launch_src
    assert "--init-checkpoint" in launch_src and "best_ag_convnext_tiny.pth" in launch_src


@pytest.mark.parametrize("names", [[], ["../dense_unet_best.pth"], ["x\\dense_unet_best.pth"], ["C:evil.pth"], ["."]])
def test_nb12_checkpoint_candidates_must_be_safe_basenames(tmp_path, names):
    with pytest.raises(ValueError, match="safe exact basenames"):
        function("resolve_checkpoint_artifact", NB12)("", names, [tmp_path])


def test_nb12_checkpoint_ambiguity_requires_explicit_selection_and_deduplicates_roots(tmp_path):
    first = tmp_path / "first/dense_unet_best.pth"
    first.parent.mkdir(); first.write_bytes(b"first")
    resolve = function("resolve_checkpoint_artifact", NB12)
    assert resolve("", [first.name], [tmp_path, first.parent]) == first
    # Near matches are never selected.
    (tmp_path / "dense_unet_best.pth.backup").write_bytes(b"wrong")
    second = tmp_path / "second/dense_unet_best.pth"
    second.parent.mkdir(); second.write_bytes(b"second")
    with pytest.raises(RuntimeError, match="Multiple checkpoint artifacts") as exc:
        resolve("", [first.name], [tmp_path])
    assert str(first) in str(exc.value) and str(second) in str(exc.value)
    assert resolve(str(second), [first.name], [tmp_path]) == second
    with pytest.raises(FileNotFoundError, match="Configured checkpoint not found"):
        resolve(str(tmp_path / "absent.pth"), [first.name], [tmp_path])


@pytest.mark.parametrize("mode", ["success", "checksum", "deadline", "timeout", "missing_digest"])
def test_nb12_fallback_download_is_bounded_verified_and_atomic(tmp_path, monkeypatch, mode):
    import hashlib
    import urllib.request
    from src.models.trainer import atomic_output
    resolve = function("resolve_checkpoint_artifact", NB12)
    payload = b"inference weights fixture"
    resolve.__globals__.update(urllib=__import__("urllib"), atomic_output=atomic_output,
        sha256_file=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest())
    called = []
    def urlopen(url, *, timeout):
        called.append(timeout)
        assert 0 < timeout <= 30
        if mode == "timeout":
            raise TimeoutError("network timeout")
        return io.BytesIO(payload)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    kwargs = dict(fallback_url="https://example.invalid/model", work_root=tmp_path, allow_network=True,
        expected_sha256=hashlib.sha256(payload).hexdigest(), deadline=120.0)
    if mode == "checksum":
        kwargs["expected_sha256"] = "0" * 64
    if mode == "deadline":
        kwargs["deadline"] = 99.0
    if mode == "missing_digest":
        kwargs["expected_sha256"] = None
    if mode == "success":
        assert resolve("", ["best_convnext_tiny.pth"], [], **kwargs).read_bytes() == payload
        assert called == [20.0]
    else:
        with pytest.raises((RuntimeError, TimeoutError, ValueError)):
            resolve("", ["best_convnext_tiny.pth"], [], **kwargs)
        assert list(tmp_path.iterdir()) == []
        if mode in {"deadline", "missing_digest"}:
            assert not called


@pytest.mark.parametrize("path", [NB11, NB12])
def test_gpu_preflight_precedes_repository_and_parent_torch_import(path):
    source = "".join(notebook(path)["cells"][2]["source"])
    assert source.index("probe =") < source.index("REPO = resolve_notebook_repository")
    assert source.index('if not gpu["available"]') < source.index("ensure_notebook_dependencies(ALLOW_NETWORK")
    assert source.index("probe =") < source.index("\nimport torch\n")


@pytest.mark.parametrize("path", [NB11, NB12])
def test_shared_notebook_interrupt_terminates_training_child(path, monkeypatch):
    calls = []
    class Output:
        def __iter__(self):
            raise KeyboardInterrupt()
        def close(self):
            calls.append("close")
    process = SimpleNamespace(stdout=Output(), poll=lambda: None,
        terminate=lambda: calls.append("terminate"), wait=lambda **kw: calls.append("wait"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: process)
    with pytest.raises(KeyboardInterrupt):
        function("stream_notebook_training", path)(["python", "train.py"], {}, Path.cwd())
    assert calls == ["terminate", "wait", "close"]


def test_nb12_all_cells_lock_both_checkpoint_hashes_resume_and_preserve_baseline(tmp_path, monkeypatch):
    import src.data.ingestion as ingestion
    monkeypatch.chdir(tmp_path)
    for key in ("PYTHONUNBUFFERED", "NO_ALBUMENTATIONS_UPDATE"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    init = tmp_path / "init.pth"; init.write_bytes(b"init fixture")
    gate = tmp_path / "gate.pth"; gate.write_bytes(b"gate fixture")
    for key, value in {"LUNGRAY_REPO_SOURCE": str(ROOT), "LUNGRAY_OFFLINE": "1", "LUNGRAY_NUM_WORKERS": "0",
        "LUNGRAY_INIT_CHECKPOINT": str(init), "LUNGRAY_GATE_CHECKPOINT": str(gate)}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: json.dumps(dict(available=True, name="control-flow fixture", vram_gib=16)))
    nih = pd.DataFrame({"Patient ID": range(100), "filename": [f"n{i}.png" for i in range(100)], "split": ["train"] * 70 + ["val"] * 10 + ["test"] * 20})
    covid = pd.DataFrame({"patient_id": range(100), "filename": [f"c{i}.png" for i in range(100)], "split": nih["split"], "data_source": ["source"] * 100, "label": [i % 2 for i in range(100)]})
    nih.to_csv(tmp_path / "nih.csv", index=False)
    (tmp_path / "tb.csv").write_text("patient_id,split,label\nt1,train,0\n", encoding="utf-8")
    paths = dict(output_dir=str(tmp_path / "checkpoints"), results_dir=str(tmp_path / "results"), split_dir=str(tmp_path), nih_split_csv=str(tmp_path / "nih.csv"), tb_split_csv=str(tmp_path / "tb.csv"), covid_dir=str(tmp_path), missing=[])
    monkeypatch.setattr(ingestion, "resolve_dataset_paths", lambda: dict(paths))
    monkeypatch.setattr(ingestion, "load_covid_dataframe", lambda *a, **kw: covid.copy())
    baseline = tmp_path / "checkpoints/convnext_tiny/best_convnext_tiny.pth"
    baseline.parent.mkdir(parents=True); baseline.write_bytes(b"baseline must survive")
    cells = notebook(NB12)["cells"]
    check_fixture_disk_guard(cells, tmp_path, monkeypatch)
    namespace = {}
    for index in (1, 2):
        exec(compile("".join(cells[index]["source"]), f"nb12-cell{index}", "exec"), namespace)
    commands = []
    def child(command, env, cwd):
        commands.append(command)
        assert env["PYTHONUNBUFFERED"] == "1" and env["LUNGRAY_OFFLINE"] == "1"
        assert command[command.index("--run-tag") + 1] == "ag_convnext_tiny"
        result = tmp_path / "results/ag_convnext_tiny"; result.mkdir(parents=True, exist_ok=True)
        (result / "run_summary.json").write_text(json.dumps(dict(calibration_status="deferred_quota_no_validated_checkpoint", checkpoint_path=None, thresholds_path=None)), encoding="utf8")
    namespace["stream_notebook_training"] = child
    exec(compile("".join(cells[3]["source"]), "nb12-launch", "exec"), namespace)
    exec(compile("".join(cells[4]["source"]), "nb12-artifacts", "exec"), namespace)
    assert "--init-checkpoint" in commands[-1] and "--resume" not in commands[-1]
    last = tmp_path / "checkpoints/ag_convnext_tiny/last_model.pth"
    torch.save(dict(stage="trained", best_val_score=-1, backbone_name="convnext_tiny", img_size=512), last)
    bootstrap = compile("".join(cells[2]["source"]), "nb12-resume", "exec")
    exec(bootstrap, namespace)
    assert namespace["RESUMING"] is True
    namespace["stream_notebook_training"] = child
    exec(compile("".join(cells[3]["source"]), "nb12-resumed-launch", "exec"), namespace)
    assert "--resume" in commands[-1] and "--init-checkpoint" not in commands[-1]
    for checkpoint in (init, gate):
        original = checkpoint.read_bytes()
        checkpoint.write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="configuration/code/split"):
            exec(bootstrap, namespace)
        checkpoint.write_bytes(original)
    namespace["remaining_notebook_runtime"] = lambda *a: 0.0
    namespace["stream_notebook_training"] = lambda *a: pytest.fail("expired budget must not launch")
    exec(compile("".join(cells[3]["source"]), "nb12-expired", "exec"), namespace)
    summary = json.loads((tmp_path / "results/ag_convnext_tiny/run_summary.json").read_text())
    assert summary["calibration_status"] == "deferred_quota_before_launch"
    assert summary["checkpoint_path"] is summary["thresholds_path"] is None
    assert baseline.read_bytes() == b"baseline must survive"



def test_nb12_checkpoint_discovery_rejects_resolved_path_outside_scanned_root(tmp_path, monkeypatch):
    root = tmp_path / "input"; root.mkdir()
    apparent = root / "dense_unet_best.pth"; apparent.write_bytes(b"link fixture")
    outside = tmp_path / "outside.pth"; outside.write_bytes(b"outside")
    original = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **kw: outside if self == apparent else original(self, *a, **kw))
    with pytest.raises(RuntimeError, match="escapes search root"):
        function("resolve_checkpoint_artifact", NB12)("", [apparent.name], [root])


def test_nb12_checkpoint_download_deadline_interrupts_stream_and_removes_staging(tmp_path, monkeypatch):
    import hashlib
    import urllib.request
    from src.models.trainer import atomic_output
    resolve = function("resolve_checkpoint_artifact", NB12)
    clock = [100.0]
    class Response(io.BytesIO):
        def read1(self, size):
            clock[0] = 121.0
            return b"partial checkpoint"
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: Response())
    resolve.__globals__.update(urllib=__import__("urllib"), atomic_output=atomic_output,
        sha256_file=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    with pytest.raises(RuntimeError, match="Quota Guard"):
        resolve("", ["init.pth"], [], fallback_url="https://example.invalid/model", expected_sha256="0" * 64,
                work_root=tmp_path, allow_network=True, deadline=120.0)
    assert list(tmp_path.iterdir()) == []
