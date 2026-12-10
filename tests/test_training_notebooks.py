"""Notebook JSON/AST and offline/bootstrap/empty-quota integration contracts.

Control-flow doubles do not represent CUDA execution or medical measurements.
"""
import ast
import importlib
import io
import json
import os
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


def test_notebook11_launch_has_unbuffered_full_caps_and_preserves_offline_parameter():
    data = notebook(NB11)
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
