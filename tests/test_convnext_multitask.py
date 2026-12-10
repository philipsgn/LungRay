"""ConvNeXt spatial explainability and offline Kaggle training contracts."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

_kaggle_dir = Path(__file__).resolve().parent.parent / "kaggle"
if str(_kaggle_dir) not in sys.path:
    sys.path.insert(0, str(_kaggle_dir))

from src.models.multi_task_net import MultiTaskChestXrayNet
from src.explainability.grad_cam import GradCAMExplainer
from train_multitask_kaggle import build_optimizer, parse_args
from train_kaggle import validate_training_splits
from train_raddino_probing import RadDinoLinearProbe


@pytest.fixture(scope="module")
def convnext_model():
    torch.manual_seed(42)
    return MultiTaskChestXrayNet(backbone_name="convnext_tiny", pretrained=False).eval()


def test_convnext_initialization(convnext_model):
    assert convnext_model.feature_dim == 768
    assert convnext_model.head_a.in_features == 768


def test_convnext_forward_512(convnext_model):
    with torch.no_grad():
        result = convnext_model(torch.randn(2, 3, 512, 512))
    assert {name: tuple(value.shape) for name, value in result.items()} == {
        "head_a": (2, 14), "head_b": (2, 1), "head_c": (2, 1)}


def test_convnext_last_spatial_block_hook(convnext_model):
    layer = convnext_model.get_last_conv_layer()
    assert layer is convnext_model.backbone.stages[-1].blocks[-1]
    seen = []
    handle = layer.register_forward_hook(lambda module, inputs, output: seen.append(tuple(output.shape)))
    try:
        with torch.no_grad():
            convnext_model(torch.randn(1, 3, 512, 512))
    finally:
        handle.remove()
    assert seen == [(1, 768, 16, 16)]


def test_convnext_gradcam_plus_plus_512(convnext_model):
    explainer = GradCAMExplainer(convnext_model, method="gradcam++")
    try:
        heatmap = explainer.generate(torch.randn(1, 3, 512, 512), head_name="head_a", target_class_idx=3)
    finally:
        explainer.remove_hooks()
    assert heatmap.shape == (512, 512)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert not explainer.is_attached


def test_convnext_optimizer_keeps_groups_on_partial_override(convnext_model):
    args = parse_args([])
    assert args.backbone == "convnext_tiny" and args.batch_size == 32
    optimizer = build_optimizer(convnext_model, args)
    assert [group["lr"] for group in optimizer.param_groups] == [2e-5, 1e-4]
    assert all(group["weight_decay"] == 1e-2 for group in optimizer.param_groups)
    args.lr_heads = 3e-4
    optimizer = build_optimizer(convnext_model, args)
    assert [group["lr"] for group in optimizer.param_groups] == [2e-5, 3e-4]
    all_ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert len(all_ids) == len(set(all_ids)) == len(list(convnext_model.parameters()))


def test_split_preflight_rejects_patient_leak_and_missing_source():
    leaked = pd.DataFrame({"Patient ID": [1, 1, 2], "split": ["train", "val", "test"]})
    with pytest.raises(ValueError, match="leakage"):
        validate_training_splits(leaked, "NIH", ["Patient ID"])
    missing_source = pd.DataFrame({"patient_id": [1, 2, 3], "split": ["train", "val", "test"], "label": [0, 1, 0]})
    with pytest.raises(ValueError, match="data_source"):
        validate_training_splits(missing_source, "COVIDx", ["patient_id"])


def test_rad_dino_encoder_frozen_but_linear_heads_learn():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=768)
            self.projection = nn.Linear(3, 768)
            self.dropout = nn.Dropout(0.9)

        def forward(self, pixel_values):
            features = self.dropout(self.projection(pixel_values.mean((2, 3))))
            return SimpleNamespace(last_hidden_state=features[:, None, :])

    model = RadDinoLinearProbe(Encoder()).train()
    assert not model.backbone.training
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    before = {name: parameter.clone() for name, parameter in model.backbone.named_parameters()}
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-3)
    head_before = model.head_a.weight.detach().clone()
    outputs = model(torch.randn(2, 3, 32, 32))
    assert outputs["head_a"].shape == (2, 14)
    assert outputs["head_b"].shape == outputs["head_c"].shape == (2, 1)
    sum(value.square().mean() for value in outputs.values()).backward()
    optimizer.step()
    assert not torch.equal(head_before, model.head_a.weight)
    assert all(parameter.grad is None and torch.equal(parameter, before[name]) for name, parameter in model.backbone.named_parameters())


def test_convnext_offline_weights_load_without_pretrained_download(convnext_model, monkeypatch, tmp_path):
    import src.models.backbones as factory
    path = tmp_path / "convnext_tiny_local.pth"
    torch.save({"model": convnext_model.backbone.state_dict()}, path)
    monkeypatch.setattr(factory, "_find_local_weights", lambda name: str(path))
    create = factory.timm.create_model
    calls = []
    def create_offline(name, **kwargs):
        calls.append(kwargs["pretrained"])
        assert kwargs["pretrained"] is False
        return create(name, **kwargs)
    monkeypatch.setattr(factory.timm, "create_model", create_offline)
    backbone, dimension = factory.build_backbone("convnext_tiny", pretrained=True)
    assert dimension == 768 and backbone.pretrained_loaded
    assert calls == [False]
    assert torch.equal(backbone.stem[0].weight, convnext_model.backbone.stem[0].weight)


class _TinyMultiTaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone_name = "tiny_test"
        self.img_size = 32
        self.proj = nn.Linear(3, 8)
        self.head_a = nn.Linear(8, 14)
        self.head_b = nn.Linear(8, 1)
        self.head_c = nn.Linear(8, 1)

    def forward(self, images):
        feats = torch.relu(self.proj(images.mean(dim=(2, 3))))
        return {
            "head_a": self.head_a(feats),
            "head_b": self.head_b(feats),
            "head_c": self.head_c(feats),
        }

    @torch.no_grad()
    def predict(self, images):
        return {name: torch.sigmoid(val) for name, val in self(images).items()}


def _synthetic_train_loader():
    batch = {
        "images": torch.randn(3, 3, 16, 16),
        "task_ids": torch.tensor([0, 1, 2], dtype=torch.long),
        "labels": [
            torch.zeros(14, dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float32),
        ],
        "image_ids": ["nih_1.png", "tb_1.png", "cov_1.png"],
    }
    return [batch]


def test_trainer_min_delta_early_stopping(tmp_path, monkeypatch, capsys):
    from src.models.losses import MaskedMultiTaskLoss
    from src.models.trainer import MultiTaskTrainer

    torch.manual_seed(0)
    model = _TinyMultiTaskNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = MultiTaskTrainer(
        model=model,
        criterion=MaskedMultiTaskLoss(),
        optimizer=optimizer,
        device=torch.device("cpu"),
        mixed_precision=False,
        early_stopping_patience=2,
        early_stopping_min_delta=0.01,
        checkpoint_dir=str(tmp_path / "ckpt"),
        results_dir=str(tmp_path / "res"),
    )

    scores = iter([0.600, 0.605, 0.608, 0.700])

    def fake_validate(val_loader_a=None, val_loader_b=None, val_loader_c=None):
        score = next(scores)
        return {
            "val_auc_a": score,
            "val_auc_b": score,
            "val_auc_c": score,
            "val_combined_score": score,
        }

    monkeypatch.setattr(trainer, "validate_loaders", fake_validate)
    history_df = trainer.fit(_synthetic_train_loader(), epochs=6, save_name="best_test.pth")
    captured = capsys.readouterr().out

    assert list(history_df["epoch"]) == [1, 2, 3]
    assert list(history_df["patience_counter"]) == [0, 1, 2]
    assert "Early Stopping" in captured
    assert "VRAM=" in captured and "Patience=2/2" in captured

    best_ckpt = torch.load(tmp_path / "ckpt" / "best_test.pth", map_location="cpu", weights_only=False)
    last_ckpt = torch.load(tmp_path / "ckpt" / "last_model.pth", map_location="cpu", weights_only=False)
    assert best_ckpt["epoch"] == 3
    assert best_ckpt["best_val_score"] == pytest.approx(0.608)
    assert last_ckpt["epoch"] == 3
    csv_df = pd.read_csv(tmp_path / "res" / "training_history.csv")
    assert len(csv_df) == 3
    for col in ("epoch_time_s", "total_elapsed_min", "gpu_peak_mem_mb", "best_val_score", "patience_counter"):
        assert col in csv_df.columns


def test_trainer_quota_guard_stops_cleanly(tmp_path, monkeypatch, capsys):
    import src.models.trainer as trainer_mod
    from src.models.losses import MaskedMultiTaskLoss
    from src.models.trainer import MultiTaskTrainer

    clock = {"now": 1000.0}
    monkeypatch.setattr(trainer_mod.time, "monotonic", lambda: clock["now"])

    model = _TinyMultiTaskNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = MultiTaskTrainer(
        model=model,
        criterion=MaskedMultiTaskLoss(),
        optimizer=optimizer,
        device=torch.device("cpu"),
        mixed_precision=False,
        early_stopping_patience=5,
        max_runtime_minutes=1.0,
        checkpoint_dir=str(tmp_path / "ckpt"),
        results_dir=str(tmp_path / "res"),
    )

    def fake_validate(val_loader_a=None, val_loader_b=None, val_loader_c=None):
        clock["now"] += 65.0
        return {
            "val_auc_a": 0.72,
            "val_auc_b": 0.75,
            "val_auc_c": 0.74,
            "val_combined_score": 0.735,
        }

    monkeypatch.setattr(trainer, "validate_loaders", fake_validate)
    history_df = trainer.fit(_synthetic_train_loader(), epochs=5, save_name="best_quota.pth")
    captured = capsys.readouterr().out

    assert len(history_df) == 1
    assert "[Quota Guard]" in captured
    assert (tmp_path / "ckpt" / "best_quota.pth").is_file()
    assert (tmp_path / "ckpt" / "last_model.pth").is_file()
    assert (tmp_path / "res" / "training_history.csv").is_file()


def test_kaggle_training_cli_defaults_for_two_models():
    import train_raddino_probing

    convnext_args = parse_args([])
    assert convnext_args.backbone == "convnext_tiny"
    assert convnext_args.patience == 4
    assert convnext_args.min_delta == pytest.approx(0.001)
    assert convnext_args.max_runtime_minutes == pytest.approx(300.0)
    assert convnext_args.resume is False

    raddino_args = train_raddino_probing.parse_args([])
    assert raddino_args.epochs == 10
    assert raddino_args.batch_size == 32
    assert raddino_args.patience == 3
    assert raddino_args.min_delta == pytest.approx(0.001)
    assert raddino_args.max_runtime_minutes == pytest.approx(180.0)
    assert raddino_args.resume is None

    overridden = train_raddino_probing.parse_args([
        "--patience", "5", "--min-delta", "0.002", "--max-runtime-minutes", "120", "--resume", "last_model.pth"
    ])
    assert overridden.patience == 5
    assert overridden.min_delta == pytest.approx(0.002)
    assert overridden.max_runtime_minutes == pytest.approx(120.0)
    assert overridden.resume == "last_model.pth"

# Independent review regressions for commit 1a65e91.
def _trainer_for_audit(tmp_path, **kwargs):
    from src.models.trainer import MultiTaskTrainer
    from src.models.losses import MaskedMultiTaskLoss
    model = _TinyMultiTaskNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    return MultiTaskTrainer(model, MaskedMultiTaskLoss(), optimizer, scheduler,
        device=torch.device("cpu"), mixed_precision=False,
        checkpoint_dir=str(tmp_path / "ckpt"), results_dir=str(tmp_path / "res"), **kwargs)


def _audit_val(score):
    return {"val_auc_a": score, "val_auc_b": score, "val_auc_c": score, "val_combined_score": score}


def test_resume_trained_validates_pending_epoch_without_retraining(tmp_path, monkeypatch):
    first = _trainer_for_audit(tmp_path)
    def interrupted(*args):
        raise RuntimeError("validation worker interrupted")
    monkeypatch.setattr(first, "validate_loaders", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        first.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth")
    last = tmp_path / "ckpt/last_model.pth"
    saved = torch.load(last, weights_only=False)
    assert saved["stage"] == "trained" and saved["epoch"] == 1
    assert saved["train_metrics"]["train_loss"] > 0
    weights = {k: v.clone() for k, v in saved["model_state_dict"].items()}
    resumed = _trainer_for_audit(tmp_path)
    monkeypatch.setattr(resumed, "train_epoch", lambda *args: pytest.fail("must validate the pending epoch first"))
    monkeypatch.setattr(resumed, "validate_loaders", lambda *args: _audit_val(0.72))
    history = resumed.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth", resume_from=str(last))
    assert list(history.epoch) == [1]
    assert history.lr.iloc[0] == pytest.approx(0.1)
    validated = torch.load(last, weights_only=False)
    assert validated["stage"] == "validated"
    assert validated["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(0.05)
    assert all(torch.equal(v, resumed.model.state_dict()[k]) for k, v in weights.items())
    assert (tmp_path / "ckpt/best.pth").exists()


def test_resume_validated_matches_uninterrupted_lr_and_weights(tmp_path, monkeypatch):
    torch.manual_seed(23)
    full = _trainer_for_audit(tmp_path / "full")
    initial = {k: v.clone() for k, v in full.model.state_dict().items()}
    data = _synthetic_train_loader()
    monkeypatch.setattr(full, "validate_loaders", lambda *args: _audit_val(0.75))
    full_history = full.fit(data, epochs=3, save_name="best.pth")
    split = _trainer_for_audit(tmp_path / "split")
    split.model.load_state_dict(initial)
    monkeypatch.setattr(split, "validate_loaders", lambda *args: _audit_val(0.75))
    split.fit(data, epochs=1, save_name="best.pth")
    resumed = _trainer_for_audit(tmp_path / "split")
    monkeypatch.setattr(resumed, "validate_loaders", lambda *args: _audit_val(0.75))
    actual = resumed.fit(data, epochs=3, save_name="best.pth", resume_from=str(tmp_path / "split/ckpt/last_model.pth"))
    assert list(actual.epoch) == [1, 2, 3]
    assert list(actual.lr) == list(full_history.lr)
    assert resumed.lr_scheduler.state_dict() == full.lr_scheduler.state_dict()
    for key, value in full.model.state_dict().items():
        assert torch.equal(value, resumed.model.state_dict()[key])


def test_quota_after_train_defers_validation_and_preserves_trained_weights(tmp_path, monkeypatch):
    import src.models.trainer as module
    clock = {"now": 0.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    trainer = _trainer_for_audit(tmp_path, max_runtime_minutes=1)
    original = trainer.train_epoch
    def slow_training(*args):
        result = original(*args)
        clock["now"] = 61
        return result
    monkeypatch.setattr(trainer, "train_epoch", slow_training)
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: pytest.fail("quota must defer validation"))
    history = trainer.fit(_synthetic_train_loader(), epochs=5, save_name="best.pth")
    assert history.empty and trainer.stop_reason == "quota"
    saved = torch.load(tmp_path / "ckpt/last_model.pth", weights_only=False)
    assert saved["stage"] == "trained"
    assert not (tmp_path / "ckpt/best.pth").exists()


def test_quota_before_first_epoch_is_clean_and_does_not_claim_a_best(tmp_path, monkeypatch):
    import src.models.trainer as module
    clock = {"now": 0.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    trainer = _trainer_for_audit(tmp_path, max_runtime_minutes=1)
    clock["now"] = 61
    monkeypatch.setattr(trainer, "train_epoch", lambda *args: pytest.fail("no budget"))
    assert trainer.fit([], epochs=2).empty
    assert trainer.stop_reason == "quota"
    assert not (tmp_path / "ckpt/last_model.pth").exists()


def test_quota_mid_epoch_keeps_prior_durable_checkpoint(tmp_path, monkeypatch):
    import src.models.trainer as module
    clock = {"now": 0.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    trainer = _trainer_for_audit(tmp_path, max_runtime_minutes=1)
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: _audit_val(0.7))
    trainer.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth")
    path = tmp_path / "ckpt/last_model.pth"
    before = path.read_bytes()
    resumed = _trainer_for_audit(tmp_path, max_runtime_minutes=1)
    original = resumed.train_step
    def slow_batch(batch):
        result = original(batch)
        clock["now"] = 61
        return result
    monkeypatch.setattr(resumed, "train_step", slow_batch)
    history = resumed.fit(_synthetic_train_loader() * 2, epochs=3, save_name="best.pth", resume_from=str(path))
    assert list(history.epoch) == [1]
    assert resumed.stop_reason == "quota" and path.read_bytes() == before


def test_atomic_failure_does_not_damage_prior_checkpoint_or_leave_tmp(tmp_path, monkeypatch):
    import src.models.trainer as module
    trainer = _trainer_for_audit(tmp_path)
    path = tmp_path / "ckpt/probe.pth"
    trainer._save_checkpoint(str(path), 0, None, "trained")
    before = path.read_bytes()
    def failed_save(payload, target):
        Path(target).write_bytes(b"incomplete")
        raise OSError("disk quota")
    monkeypatch.setattr(module.torch, "save", failed_save)
    with pytest.raises(OSError, match="disk quota"):
        trainer._save_checkpoint(str(path), 1, None, "trained")
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))


def test_fresh_run_refuses_overwrite_and_missing_resume_fails(tmp_path):
    trainer = _trainer_for_audit(tmp_path)
    path = tmp_path / "ckpt/best.pth"
    path.write_bytes(b"existing best")
    with pytest.raises(FileExistsError):
        trainer.fit([], save_name="best.pth")
    assert path.read_bytes() == b"existing best"
    with pytest.raises(FileNotFoundError):
        trainer.fit([], resume_from=str(tmp_path / "missing.pth"))
    with pytest.raises(ValueError, match="distinct"):
        trainer.fit([], save_name="last_model.pth")


def test_resumed_patience_does_not_train_again(tmp_path, monkeypatch):
    trainer = _trainer_for_audit(tmp_path, early_stopping_patience=1)
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: _audit_val(0.7))
    trainer.fit(_synthetic_train_loader(), epochs=3, save_name="best.pth")
    resumed = _trainer_for_audit(tmp_path, early_stopping_patience=1)
    monkeypatch.setattr(resumed, "train_epoch", lambda *args: pytest.fail("patience exhausted"))
    history = resumed.fit([], epochs=5, save_name="best.pth", resume_from=str(tmp_path / "ckpt/last_model.pth"))
    assert len(history) == 2 and resumed.stop_reason == "early_stopping"


def test_nonfinite_loss_and_validation_cannot_publish_best(tmp_path, monkeypatch):
    trainer = _trainer_for_audit(tmp_path)
    with torch.no_grad():
        trainer.model.head_a.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        trainer.train_step(_synthetic_train_loader()[0])
    trainer = _trainer_for_audit(tmp_path / "val")
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: _audit_val(float("nan")))
    with pytest.raises(ValueError, match="Non-finite"):
        trainer.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth")
    assert not (tmp_path / "val/ckpt/best.pth").exists()
    assert torch.load(tmp_path / "val/ckpt/last_model.pth", weights_only=False)["stage"] == "trained"


def test_no_validation_does_not_invent_chance_auc(tmp_path):
    trainer = _trainer_for_audit(tmp_path)
    with pytest.raises(ValueError, match="AUROC unavailable"):
        trainer.validate_loaders()


def test_worker_initializer_is_spawn_picklable():
    import pickle
    from train_kaggle import _dataloader_worker_init
    assert pickle.loads(pickle.dumps(_dataloader_worker_init)) is _dataloader_worker_init


def test_calibration_checks_deadline_before_inference(tmp_path):
    from src.models.trainer import RuntimeBudgetExceeded
    from train_multitask_kaggle import collect_probabilities
    def deadline():
        raise RuntimeBudgetExceeded("expired")
    class NeverInfer:
        def eval(self): pass
        def predict(self, *args): pytest.fail("must check quota before inference")
    with pytest.raises(RuntimeBudgetExceeded):
        collect_probabilities(NeverInfer(), _synthetic_train_loader(), "head_a", torch.device("cpu"), runtime_check=deadline)


def test_cli_quota_before_validation_skips_calibration_without_best(tmp_path, monkeypatch):
    import train_multitask_kaggle as cli
    from src.models.trainer import MultiTaskTrainer
    args = cli.parse_args(["--from-scratch", "--epochs", "1", "--batch-size", "3"])
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "resolve_dataset_paths", lambda: dict(output_dir=tmp_path / "ckpt", results_dir=tmp_path / "res"))
    monkeypatch.setattr(cli.train_kaggle, "build_dataloaders", lambda *a, **kw: dict(train_loader=[], val_loader_a=[], val_loader_b=[], val_loader_c=[]))
    monkeypatch.setattr(cli, "MultiTaskChestXrayNet", lambda **kwargs: _TinyMultiTaskNet())
    def quota(self, **kwargs):
        self.stop_reason = "quota"
        return pd.DataFrame()
    monkeypatch.setattr(MultiTaskTrainer, "fit", quota)
    monkeypatch.setattr(cli, "calibrate_thresholds", lambda *a, **kw: pytest.fail("quota must skip calibration"))
    cli.main()
    import json
    summary = json.loads((tmp_path / "res/convnext_tiny/run_summary.json").read_text())
    assert summary["checkpoint_path"] is summary["thresholds_path"] is None
    assert summary["calibration_status"] == "deferred_quota_no_validated_checkpoint"

def test_offline_model_state_wrapper_is_supported_without_network(convnext_model, monkeypatch, tmp_path):
    import src.models.backbones as factory
    path = tmp_path / "convnext_tiny_trihead.pth"
    torch.save({"model_state_dict": convnext_model.state_dict()}, path)
    monkeypatch.setattr(factory, "_find_local_weights", lambda _: str(path))
    original = factory.timm.create_model
    def offline(name, **kwargs):
        assert not kwargs["pretrained"]
        return original(name, **kwargs)
    monkeypatch.setattr(factory.timm, "create_model", offline)
    loaded, _ = factory.build_backbone("convnext_tiny", pretrained=True)
    assert loaded.pretrained_loaded
    assert torch.equal(loaded.stem[0].weight, convnext_model.backbone.stem[0].weight)


def test_offline_missing_weights_never_attempts_download(monkeypatch):
    import src.models.backbones as factory
    monkeypatch.setenv("LUNGRAY_OFFLINE", "1")
    monkeypatch.setattr(factory, "_find_local_weights", lambda _: None)
    def create(name, **kwargs):
        assert kwargs["pretrained"] is False
        return nn.Linear(1, 1)
    monkeypatch.setattr(factory.timm, "create_model", create)
    # The factory may return an explicitly marked uninitialized model; the CLI rejects it.
    def safe_create(name, **kwargs):
        result = create(name, **kwargs)
        result.num_features = 768
        return result
    monkeypatch.setattr(factory.timm, "create_model", safe_create)
    model, _ = factory.build_backbone("convnext_tiny", pretrained=True)
    assert model.pretrained_loaded is False


def test_rad_dino_missing_dependency_is_actionable(monkeypatch):
    import builtins
    import train_raddino_probing as probe
    original = builtins.__import__
    def without_transformers(name, *args, **kwargs):
        if name == "transformers":
            raise ImportError("missing package")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", without_transformers)
    with pytest.raises(RuntimeError, match="dependencies"):
        probe.load_encoder()


def test_rad_dino_offline_snapshot_never_downloads(tmp_path, monkeypatch):
    import train_raddino_probing as probe
    calls = []
    class Loader:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append((source, kwargs))
            assert kwargs["local_files_only"] is True
            return object()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoImageProcessor=Loader, AutoModel=Loader))
    processor, encoder, source = probe.load_encoder(model_dir=tmp_path)
    assert processor is not None and encoder is not None and source == str(tmp_path)
    assert len(calls) == 2


def test_process_locks_reject_concurrent_writer_and_allow_later_resume(tmp_path):
    from src.models.trainer import artifact_lock
    path = str(tmp_path / ".training.lock")
    with artifact_lock(path):
        with pytest.raises(RuntimeError, match="already in use"):
            with artifact_lock(path):
                pass
    with artifact_lock(path):
        pass


def test_best_before_last_crash_is_recovered_by_pending_validation(tmp_path, monkeypatch):
    trainer = _trainer_for_audit(tmp_path)
    scores = iter([0.6, 0.8])
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: _audit_val(next(scores)))
    original = trainer._save_checkpoint
    def interrupted(path, epoch, metrics, stage):
        if Path(path).name == "last_model.pth" and stage == "validated" and epoch == 2:
            raise OSError("interrupted after best commit")
        return original(path, epoch, metrics, stage)
    monkeypatch.setattr(trainer, "_save_checkpoint", interrupted)
    with pytest.raises(OSError, match="after best"):
        trainer.fit(_synthetic_train_loader(), epochs=2, save_name="best.pth")
    resumed = _trainer_for_audit(tmp_path)
    monkeypatch.setattr(resumed, "train_epoch", lambda *args: pytest.fail("pending validation must replay without training"))
    monkeypatch.setattr(resumed, "validate_loaders", lambda *args: _audit_val(0.8))
    history = resumed.fit([], epochs=2, save_name="best.pth", resume_from=str(tmp_path / "ckpt/last_model.pth"))
    assert list(history.epoch) == [1, 2]
    assert resumed.best_val_score == 0.8
    assert torch.load(tmp_path / "ckpt/last_model.pth", weights_only=False)["stage"] == "validated"


def test_real_loader_cpu_mini_run_and_fixed_validation_cohort(tmp_path, monkeypatch):
    import cv2
    import train_kaggle
    from src.utils.threshold_tuning import NIH_PATHOLOGY_NAMES
    monkeypatch.setenv("LUNGRAY_NUM_WORKERS", "0")
    image = np.full((24, 24, 3), 120, dtype=np.uint8)
    paths = {"split_dir": str(tmp_path)}
    all_labels = "|".join(NIH_PATHOLOGY_NAMES)
    for dataset, count, train_end, val_end in [("nih", 100, 70, 80), ("covid", 100, 70, 80), ("tb", 30, 21, 24)]:
        root = tmp_path / dataset; root.mkdir()
        rows = []
        for idx in range(count):
            name = f"{dataset}_{idx}.png"
            assert cv2.imwrite(str(root / name), image)
            rows.append({"filename": name, "patient_id": f"{dataset}_{idx}", "split": "train" if idx < train_end else "val" if idx < val_end else "test",
                         "data_source": "source_1" if idx % 4 < 2 else "source_2",
                         "Finding Labels": all_labels if idx % 2 else "No Finding", "label": idx % 2})
        csv = tmp_path / ("patient_splits.csv" if dataset == "nih" else f"{dataset}_splits.csv")
        pd.DataFrame(rows).to_csv(csv, index=False)
        paths[f"{dataset}_dir"] = str(root)
        paths[f"{dataset}_split_csv"] = str(csv)
        paths[f"{dataset}_pre_resized"] = False
    loaders = train_kaggle.build_dataloaders(paths, 3, False)
    first_ids = [name for batch in loaders["val_loader_a"] for name in batch["image_ids"]]
    second_ids = [name for batch in loaders["val_loader_a"] for name in batch["image_ids"]]
    assert first_ids == second_ids and len(first_ids) == 10
    trainer = _trainer_for_audit(tmp_path / "run", max_batches_per_epoch=1)
    history = trainer.fit(loaders["train_loader"], loaders["val_loader_a"], loaders["val_loader_b"], loaders["val_loader_c"], epochs=1)
    assert len(history) == 1 and np.isfinite(history["train_loss"].iloc[0])
    assert np.isfinite(history[["val_auc_a", "val_auc_b", "val_auc_c"]].to_numpy()).all()


def test_rad_dino_cli_quota_without_best_writes_deferred_summary(tmp_path, monkeypatch):
    import json
    import train_raddino_probing as probe
    from src.models.trainer import MultiTaskTrainer
    monkeypatch.setattr(probe, "load_encoder", lambda *args: (SimpleNamespace(to_dict=lambda: {"size": 518}), object(), "offline-fixture"))
    monkeypatch.setattr(probe, "RadDinoLinearProbe", lambda encoder: _TinyMultiTaskNet())
    monkeypatch.setattr(probe, "resolve_dataset_paths", lambda: dict(output_dir=tmp_path / "ckpt", results_dir=tmp_path / "res"))
    monkeypatch.setattr(probe.train_kaggle, "build_dataloaders", lambda *a, **kw: dict(train_loader=[], val_loader_a=[], val_loader_b=[], val_loader_c=[]))
    def quota(self, *args, **kwargs):
        self.stop_reason = "quota"
        return pd.DataFrame()
    monkeypatch.setattr(MultiTaskTrainer, "fit", quota)
    monkeypatch.setattr(probe, "export_validation_metrics", lambda *a, **kw: pytest.fail("no post-quota inference"))
    monkeypatch.setattr(probe, "calibrate_thresholds", lambda *a, **kw: pytest.fail("no post-quota calibration"))
    probe.main(["--epochs", "1", "--batch-size", "3"])
    summary = json.loads((tmp_path / "res/raddino_probing/raddino_run_summary.json").read_text())
    assert summary["calibration_status"] == "deferred_quota"
    assert summary["checkpoint_path"] is summary["thresholds_path"] is None


def test_nonfinite_runtime_options_fail_before_dataset_discovery(monkeypatch):
    import train_multitask_kaggle as cli
    parse = cli.parse_args
    for flags in (["--min-delta", "nan"], ["--max-runtime-minutes", "inf"], ["--max-runtime-minutes", "-1"]):
        args = parse(flags)
        monkeypatch.setattr(cli, "parse_args", lambda: args)
        monkeypatch.setattr(cli, "resolve_dataset_paths", lambda: pytest.fail("invalid configuration must fail before dataset scan"))
        with pytest.raises(ValueError):
            cli.main()


def test_cli_calibration_expiry_never_replaces_existing_thresholds(tmp_path, monkeypatch):
    import json
    import train_multitask_kaggle as cli
    from src.models.trainer import MultiTaskTrainer, RuntimeBudgetExceeded
    destination = tmp_path / "thresholds.json"
    destination.write_text('{"prior": true}', encoding="utf-8")
    args = cli.parse_args(["--from-scratch", "--epochs", "1", "--batch-size", "3", "--thresholds-out", str(destination)])
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "resolve_dataset_paths", lambda: dict(output_dir=tmp_path / "ckpt", results_dir=tmp_path / "res"))
    monkeypatch.setattr(cli.train_kaggle, "build_dataloaders", lambda *a, **kw: dict(train_loader=[], val_loader_a=[], val_loader_b=[], val_loader_c=[]))
    monkeypatch.setattr(cli.train_kaggle, "plot_and_save_curves", lambda *args: None)
    monkeypatch.setattr(cli, "MultiTaskChestXrayNet", lambda **kwargs: _TinyMultiTaskNet())
    def fitted(self, **kwargs):
        self.best_val_score = 0.75
        self._save_checkpoint(str(Path(self.checkpoint_dir) / kwargs["save_name"]), 1, _audit_val(0.75), "validated")
        return pd.DataFrame()
    monkeypatch.setattr(MultiTaskTrainer, "fit", fitted)
    def expired(*args, **kwargs):
        raise RuntimeBudgetExceeded("expired in calibration")
    monkeypatch.setattr(cli, "calibrate_thresholds", expired)
    cli.main()
    summary = json.loads((tmp_path / "res/convnext_tiny/run_summary.json").read_text())
    assert summary["calibration_status"] == "deferred_quota"
    assert summary["thresholds_path"] is None
    assert destination.read_text() == '{"prior": true}'


def test_resume_rejects_unrelated_best_with_same_numeric_score(tmp_path, monkeypatch):
    trainer = _trainer_for_audit(tmp_path)
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: _audit_val(0.7))
    trainer.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth")
    best = tmp_path / "ckpt/best.pth"
    payload = torch.load(best, weights_only=False)
    payload["run_id"] = "different-run"
    torch.save(payload, best)
    resumed = _trainer_for_audit(tmp_path)
    with pytest.raises(ValueError, match="different runs"):
        resumed.fit([], epochs=2, save_name="best.pth", resume_from=str(tmp_path / "ckpt/last_model.pth"))


def test_resume_cannot_silently_change_cosine_horizon(tmp_path, monkeypatch):
    trainer = _trainer_for_audit(tmp_path)
    trainer.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(trainer.optimizer, T_max=3)
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: _audit_val(0.7))
    trainer.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth")
    resumed = _trainer_for_audit(tmp_path)
    resumed.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(resumed.optimizer, T_max=5)
    with pytest.raises(ValueError, match="horizon"):
        resumed.fit([], epochs=5, save_name="best.pth", resume_from=str(tmp_path / "ckpt/last_model.pth"))


@pytest.mark.parametrize("content", ["\n", "epoch,train_loss\n"])
def test_empty_history_without_checkpoint_can_retry_after_early_quota(tmp_path, monkeypatch, content):
    trainer = _trainer_for_audit(tmp_path)
    history_path = tmp_path / "res/training_history.csv"
    history_path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(trainer, "validate_loaders", lambda *args: _audit_val(0.7))
    result = trainer.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth")
    assert len(result) == 1 and result.epoch.iloc[0] == 1


def test_nonempty_history_without_checkpoint_remains_protected(tmp_path):
    trainer = _trainer_for_audit(tmp_path)
    history_path = tmp_path / "res/training_history.csv"
    history_path.write_text("epoch,train_loss\n1,0.5\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Validated history"):
        trainer.fit([], epochs=1)


def test_convnext_multiscale_gradcam_plus_plus_512(convnext_model):
    from src.explainability.grad_cam import MultiScaleGradCAMPlusPlus

    with MultiScaleGradCAMPlusPlus(convnext_model) as explainer:
        assert len(explainer.target_layers) == 2
        assert explainer.target_layers[0] is convnext_model.backbone.stages[-2].blocks[-1]
        assert explainer.target_layers[1] is convnext_model.backbone.stages[-1].blocks[-1]
        heatmap = explainer.generate(torch.randn(1, 3, 512, 512), head_name="head_a", target_class_idx=1)
    assert heatmap.shape == (512, 512)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0


def test_calibrate_and_eval_convnext_helpers(tmp_path, monkeypatch):
    import calibrate_and_eval_convnext as eval_cli

    args = eval_cli.parse_args([])
    assert args.batch_size == 32 and args.allow_missing is False

    src_ckpt = tmp_path / "best_convnext_tiny.pth"
    tiny_state = {"head_a.weight": torch.ones(14, 768), "head_b.weight": torch.zeros(1, 768)}
    torch.save(
        {
            "epoch": 3,
            "stage": "validated",
            "backbone_name": "convnext_tiny",
            "img_size": 512,
            "best_val_score": 0.925,
            "val_metrics": {"val_auc_a": 0.823},
            "optimizer_state_dict": {"large": torch.zeros(1000)},
            "model_state_dict": tiny_state,
        },
        src_ckpt,
    )
    class TinyStrictFixture(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.head_a = torch.nn.Linear(768, 14, bias=False)
            self.head_b = torch.nn.Linear(768, 1, bias=False)
    monkeypatch.setattr(eval_cli, "MultiTaskChestXrayNet", TinyStrictFixture)
    meta = eval_cli.export_inference_checkpoint(src_ckpt, tmp_path / "best_inf.pth")
    exported = torch.load(meta["inference_checkpoint_path"], map_location="cpu", weights_only=False)
    assert "optimizer_state_dict" not in exported
    assert torch.equal(exported["model_state_dict"]["head_a.weight"], tiny_state["head_a.weight"])

    metrics = eval_cli.compute_binary_classification_metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]), threshold=0.5
    )
    assert metrics["auroc"] == pytest.approx(1.0)
    assert metrics["sensitivity"] == pytest.approx(1.0)
    assert metrics["specificity"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_frozen_anatomical_gate_masks_in_pixel_space_before_normalization():
    import train_multitask_kaggle as cli
    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
    from src.models.dense_unet import DenseUNet

    gate_model = DenseUNet(pretrained=False).eval()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    pixels = torch.full((1, 3, 128, 128), 0.8, dtype=torch.float32)
    normalized = (pixels - mean) / std

    # Normal bilateral lung mask covering ~39% (>18% white-out threshold)
    bilateral_mask = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    bilateral_mask[:, :, 40:210, 30:110] = 1.0
    bilateral_mask[:, :, 40:210, 146:226] = 1.0
    gate_model.predict_mask_batch = lambda x, threshold=0.5, as_tensor=True: bilateral_mask

    preprocessor = cli.FrozenAnatomicalGatePreprocessor(gate_model, gate_input_size=256)
    assert all(not p.requires_grad for p in gate_model.parameters())
    assert not gate_model.training

    gated = preprocessor(normalized)
    assert gated.shape == normalized.shape
    assert torch.isfinite(gated).all()
    expected_corner = (0.10 * 0.8 - mean.view(3)) / std.view(3)
    assert torch.allclose(gated[0, :, 0, 0], expected_corner, atol=1e-4)

    # White-out fail-safe (<18% coverage) must leave tensor unattenuated
    tiny_mask = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    tiny_mask[:, :, 110:140, 110:140] = 1.0
    gate_model.predict_mask_batch = lambda x, threshold=0.5, as_tensor=True: tiny_mask
    bypassed = preprocessor(normalized)
    assert torch.allclose(bypassed, normalized, atol=1e-5)


def test_ag_convnext_cli_options_warm_start_and_run_tag(tmp_path, monkeypatch):
    import json
    import train_multitask_kaggle as cli
    from src.models.dense_unet import DenseUNet
    from src.models.trainer import MultiTaskTrainer

    init_path = tmp_path / "best_convnext_tiny.pth"
    gate_path = tmp_path / "dense_unet_best.pth"
    tiny_net = _TinyMultiTaskNet()
    torch.save({"model_state_dict": tiny_net.state_dict(), "backbone_name": "convnext_tiny"}, init_path)
    gate_net = DenseUNet(pretrained=False)
    torch.save({"model_state_dict": gate_net.state_dict()}, gate_path)

    # Mutual exclusion with --resume fails before dataset discovery
    parse = cli.parse_args
    bad_args = parse(["--resume", "--init-checkpoint", str(init_path)])
    monkeypatch.setattr(cli, "parse_args", lambda: bad_args)
    monkeypatch.setattr(cli, "resolve_dataset_paths", lambda: pytest.fail("must validate before dataset scan"))
    with pytest.raises(ValueError, match="cannot be combined"):
        cli.main()

    good_args = parse([
        "--run-tag", "ag_convnext_tiny",
        "--init-checkpoint", str(init_path),
        "--anatomical-gate-checkpoint", str(gate_path),
        "--epochs", "1",
        "--batch-size", "3",
        "--thresholds-out", str(tmp_path / "thresholds_ag.json"),
    ])
    captured = {}

    class TinyWarmStartNet(_TinyMultiTaskNet):
        def __init__(self, **kwargs):
            captured["pretrained_flag"] = kwargs.get("pretrained")
            super().__init__()

        def load_state_dict(self, *args, **kwargs):
            assert kwargs["strict"] is True
            captured["strict_loaded"] = True
            return super().load_state_dict(*args, **kwargs)

        def to(self, *args, **kwargs):
            assert captured.get("strict_loaded"), "Warm-start must load before device movement"
            captured["device_ready"] = True
            return super().to(*args, **kwargs)

    original_optimizer = cli.build_optimizer

    def ordered_optimizer(model, args):
        assert captured.get("device_ready"), "Move classifier before constructing optimizer"
        return original_optimizer(model, args)

    monkeypatch.setattr(cli, "parse_args", lambda: good_args)
    monkeypatch.setattr(cli, "resolve_dataset_paths", lambda: dict(output_dir=tmp_path / "ckpt", results_dir=tmp_path / "res"))
    monkeypatch.setattr(cli.train_kaggle, "build_dataloaders", lambda *a, **kw: dict(train_loader=[], val_loader_a=[], val_loader_b=[], val_loader_c=[]))
    monkeypatch.setattr(cli.train_kaggle, "plot_and_save_curves", lambda *args: None)
    monkeypatch.setattr(cli, "MultiTaskChestXrayNet", TinyWarmStartNet)
    monkeypatch.setattr(cli, "build_optimizer", ordered_optimizer)

    def fake_fit(self, **kwargs):
        captured["trainer_preprocessor"] = self.input_preprocessor
        self.best_val_score = 0.85
        self._save_checkpoint(str(Path(self.checkpoint_dir) / kwargs["save_name"]), 1, _audit_val(0.85), "validated")
        return pd.DataFrame([{"epoch": 1, "train_loss": 0.1, "val_combined_score": 0.85}])

    def fake_cal(model, loaders, device, max_batches=None, runtime_check=None, input_preprocessor=None):
        captured["cal_preprocessor"] = input_preprocessor
        return {"head_a_nih_14": {}, "head_b_tb": {"threshold": 0.5}, "head_c_covid": {"threshold": 0.5}}

    monkeypatch.setattr(MultiTaskTrainer, "fit", fake_fit)
    monkeypatch.setattr(cli, "calibrate_thresholds", fake_cal)
    cli.main()

    assert captured["pretrained_flag"] is False
    assert isinstance(captured["trainer_preprocessor"], cli.FrozenAnatomicalGatePreprocessor)
    assert captured["cal_preprocessor"] is captured["trainer_preprocessor"]
    summary = json.loads((tmp_path / "res/ag_convnext_tiny/run_summary.json").read_text())
    assert summary["run_tag"] == "ag_convnext_tiny"
    assert summary["init_checkpoint"] == str(init_path.resolve())
    assert summary["anatomical_gate_checkpoint"] == str(gate_path.resolve())
    saved_thresh = json.loads((tmp_path / "thresholds_ag.json").read_text())
    assert saved_thresh["run_tag"] == "ag_convnext_tiny"
    assert len(saved_thresh["checkpoint_sha256"]) == 64
    assert saved_thresh["input_pipeline_identity"]["gate_sha256"] == cli._sha256_file(gate_path)
    assert summary["input_pipeline_identity"] == saved_thresh["input_pipeline_identity"]


@pytest.mark.parametrize("key,value", [("head_norm", "none"), ("img_size", 256), ("backbone_name", "resnet50")])
def test_ag_warm_start_checks_parameter_free_metadata_on_cpu(tmp_path, monkeypatch, key, value):
    import train_multitask_kaggle as cli
    model = _TinyMultiTaskNet()
    model.head_norm_name = "layernorm"
    metadata = {"head_norm": "layernorm", "img_size": model.img_size, "backbone_name": "convnext_tiny"}
    metadata[key] = value
    path = tmp_path / "init.pth"
    torch.save({"model_state_dict": model.state_dict(), **metadata}, path)
    original = torch.load
    def cpu_load(*args, **kwargs):
        assert kwargs["map_location"] == "cpu"
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", cpu_load)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError, match="mismatch"):
        cli.load_initial_weights(model, str(path), "convnext_tiny")
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_ag_warm_start_requires_strict_state_dictionary(tmp_path):
    import train_multitask_kaggle as cli
    model = _TinyMultiTaskNet()
    path = tmp_path / "partial.pth"
    torch.save({"model_state_dict": {"proj.weight": model.proj.weight}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        cli.load_initial_weights(model, str(path), "convnext_tiny")


@pytest.mark.parametrize("identity", [None, {"gate_sha256": "changed"}])
@pytest.mark.parametrize("stage", ["trained", "validated"])
def test_ag_resume_rejects_changed_or_removed_gate_before_loading_weights(tmp_path, monkeypatch, identity, stage):
    first = _trainer_for_audit(tmp_path, input_pipeline_identity={"gate_sha256": "original"})
    last = tmp_path / "ckpt/last_model.pth"
    first._save_checkpoint(str(last), 1, None, stage)
    resumed = _trainer_for_audit(tmp_path, input_pipeline_identity=identity)
    monkeypatch.setattr(resumed.model, "load_state_dict", lambda *a, **kw: pytest.fail("identity must be checked before weights"))
    with pytest.raises(ValueError, match="input pipeline identity mismatch"):
        resumed.fit([], epochs=2, resume_from=str(last))


def test_ag_matching_gate_resume_preserves_cosine_horizon_and_lr(tmp_path, monkeypatch):
    identity = {"version": 1, "gate_sha256": "original"}
    first = _trainer_for_audit(tmp_path, input_pipeline_identity=identity)
    first.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(first.optimizer, T_max=2)
    monkeypatch.setattr(first, "validate_loaders", lambda *a: _audit_val(.7))
    first.fit(_synthetic_train_loader(), epochs=1, save_name="best.pth")
    expected_lr = first.optimizer.param_groups[0]["lr"]
    last = str(tmp_path / "ckpt/last_model.pth")
    resumed = _trainer_for_audit(tmp_path, input_pipeline_identity=identity)
    resumed.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(resumed.optimizer, T_max=3)
    with pytest.raises(ValueError, match="horizon changed"):
        resumed.fit([], epochs=2, save_name="best.pth", resume_from=last)
    resumed.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(resumed.optimizer, T_max=2)
    seen = []
    original = resumed.train_step
    def step(batch):
        seen.append(resumed.optimizer.param_groups[0]["lr"])
        return original(batch)
    monkeypatch.setattr(resumed, "train_step", step)
    monkeypatch.setattr(resumed, "validate_loaders", lambda *a: _audit_val(.8))
    resumed.fit(_synthetic_train_loader(), epochs=2, save_name="best.pth", resume_from=last)
    assert seen == [expected_lr]
    saved = torch.load(last, map_location="cpu", weights_only=False)
    assert saved["input_pipeline_identity"] == identity
    assert saved["lr_scheduler_state_dict"]["last_epoch"] == 2


def test_ag_gate_stays_frozen_through_108_training_samples_validation_and_calibration(tmp_path):
    import train_multitask_kaggle as cli
    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(3)
            self.calls = 0
        def predict_mask_batch(self, images, **kwargs):
            assert not self.training and not self.bn.training
            assert not torch.is_grad_enabled()
            self.bn(images)
            self.calls += 1
            mask = torch.zeros_like(images[:, :1])
            mask[:, :, 2:14, 2:6] = 1
            mask[:, :, 2:14, 10:14] = 1
            return mask
    torch.manual_seed(17)
    gate = Gate()
    before_gate = {k: v.clone() for k, v in gate.state_dict().items()}
    preprocessor = cli.FrozenAnatomicalGatePreprocessor(gate, gate_input_size=16)
    trainer = _trainer_for_audit(tmp_path, input_preprocessor=preprocessor)
    before_model = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    batch = _synthetic_train_loader()[0]
    batch["images"] = (torch.rand_like(batch["images"]) - mean) / std
    for _ in range(36):
        gate.train()  # Even an accidental caller mode change is corrected.
        loss, _ = trainer.train_step(batch)
        assert np.isfinite(loss)
    loaders = {}
    for head, classes in (("a", 14), ("b", 1), ("c", 1)):
        loaders[f"val_loader_{head}"] = [{"images": batch["images"][:2], "labels": torch.stack([torch.zeros(classes), torch.ones(classes)])}]
    gate.train()
    metrics = trainer.validate_loaders(**loaders)
    gate.train()
    thresholds = cli.calibrate_thresholds(trainer.model, loaders, torch.device("cpu"), input_preprocessor=preprocessor)
    assert gate.calls == 42
    assert np.isfinite(metrics["val_combined_score"])
    assert all(k in thresholds for k in ("head_a_nih_14", "head_b_tb", "head_c_covid"))
    assert all(torch.equal(before_gate[k], v) for k, v in gate.state_dict().items())
    assert all(not p.requires_grad and p.grad is None for p in gate.parameters())
    assert any(not torch.equal(before_model[k], v) for k, v in trainer.model.state_dict().items())


def test_ag_expired_quota_does_not_invoke_gate_for_validation(tmp_path):
    from src.models.trainer import RuntimeBudgetExceeded
    calls = []
    trainer = _trainer_for_audit(tmp_path, max_runtime_minutes=1, input_preprocessor=lambda images: calls.append(True) or images)
    trainer.runtime_started -= 61
    with pytest.raises(RuntimeBudgetExceeded):
        trainer.validate_loaders(val_loader_a=[{"images": torch.ones(2, 3, 16, 16), "labels": torch.zeros(2, 14)}])
    assert not calls
