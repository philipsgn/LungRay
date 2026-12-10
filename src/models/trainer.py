"""
LungRay Multi-Task Training & Evaluation Engine (src/models/trainer.py)
======================================================================
Coordinates multi-task model optimization with:
- PyTorch Mixed Precision (AMP FP16)
- Gradient isolation per head via MaskedMultiTaskLoss
- Per-head validation (Macro AUROC for NIH 14 diseases, AUROC for TB, Macro OvR AUROC for COVID-19)
- Multi-task weighted validation checkpointing:
    S_val = 0.40 * AUC_A + 0.30 * AUC_B + 0.30 * AUC_C
- Early Stopping and Cosine Annealing LR scheduling
"""
import os
import math
import shutil
import tempfile
import uuid
from contextlib import contextmanager, ExitStack
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score

from src.models.multi_task_net import MultiTaskChestXrayNet
from src.models.losses import MaskedMultiTaskLoss


def multitask_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function capable of packing samples of heterogeneous tasks into a unified batch.
    """
    images = torch.stack([item["image"] for item in batch], dim=0)
    task_ids = torch.stack([item["task_id"] for item in batch], dim=0)
    labels = [item["labels"] for item in batch]
    image_ids = [item.get("image_id", "") for item in batch]

    return {
        "images": images,
        "task_ids": task_ids,
        "labels": labels,
        "image_ids": image_ids,
    }


class RuntimeBudgetExceeded(RuntimeError):
    """A cooperative deadline was reached between GPU batches."""


@contextmanager
def atomic_output(path):
    """Unique sibling temporary file; failed writes preserve the previous artifact."""
    fd, temporary = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


@contextmanager
def artifact_lock(path):
    """Process-owned advisory lock; the OS releases it after a killed kernel.

    The tiny lock file intentionally remains to avoid unlink/recreate inode races.
    """
    with open(path, "a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if os.fstat(handle.fileno()).st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Training output is already in use: {path}") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"Training output is already in use: {path}") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


class MultiTaskTrainer:
    """
    Production-grade Multi-Task Trainer for LungRay 3-Head CADx platform.
    """

    def __init__(
        self,
        model: MultiTaskChestXrayNet,
        criterion: MaskedMultiTaskLoss,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[Any] = None,
        device: Optional[torch.device] = None,
        mixed_precision: bool = True,
        early_stopping_patience: int = 5,
        early_stopping_min_delta: float = 0.0,
        max_runtime_minutes: Optional[float] = None,
        checkpoint_dir: str = "checkpoints",
        results_dir: str = "results",
        metric_weights: Optional[Dict[str, float]] = None,
        max_batches_per_epoch: Optional[int] = None,
        max_val_batches_per_head: Optional[int] = None,
        log_interval: int = 50,
        input_preprocessor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        input_pipeline_identity: Optional[Dict[str, Any]] = None,
    ):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)

        # Optimizer: Default to AdamW
        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,
            weight_decay=1e-5
        )
        self.lr_scheduler = lr_scheduler

        self.mixed_precision = mixed_precision and (self.device.type == "cuda")
        # Modern PyTorch 2.x AMP API with backwards compatibility
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.mixed_precision)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.mixed_precision)

        if early_stopping_patience < 1 or not math.isfinite(early_stopping_min_delta) or early_stopping_min_delta < 0:
            raise ValueError("patience must be positive and min-delta finite/nonnegative")
        if max_runtime_minutes is not None and (not math.isfinite(max_runtime_minutes) or max_runtime_minutes < 0):
            raise ValueError("max_runtime_minutes must be finite/nonnegative")
        self.runtime_started = time.monotonic()
        self.stop_reason = None
        self.run_id = uuid.uuid4().hex
        self.early_stopping_reference = -1.0
        self.pending_train_metrics = None
        self.early_stopping_patience = max(1, int(early_stopping_patience))
        self.early_stopping_min_delta = max(0.0, float(early_stopping_min_delta))
        self.max_runtime_minutes = (
            float(max_runtime_minutes)
            if max_runtime_minutes is not None and float(max_runtime_minutes) > 0
            else None
        )
        self.checkpoint_dir = checkpoint_dir
        self.results_dir = results_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        self.metric_weights = metric_weights or {
            "auc_a": 0.40,
            "auc_b": 0.30,
            "auc_c": 0.30,
        }
        self.max_batches_per_epoch = max_batches_per_epoch
        self.max_val_batches_per_head = max_val_batches_per_head
        self.log_interval = max(1, log_interval)
        self.input_preprocessor = input_preprocessor
        self.input_pipeline_identity = input_pipeline_identity

        self.best_val_score = -1.0
        self.patience_counter = 0
        self.history: List[Dict[str, Any]] = []

    def _prepare_images(self, images: torch.Tensor) -> torch.Tensor:
        self.check_runtime()
        images = images.to(self.device)
        if self.input_preprocessor is not None:
            with torch.no_grad():
                images = self.input_preprocessor(images)
        return images

    def train_step(self, batch: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """
        Executes a single forward-backward optimization step.
        """
        self.model.train()
        # Frozen-backbone fine-tuning stages must also freeze BatchNorm
        # running statistics; requires_grad=False alone does not do that.
        backbone = getattr(self.model, "backbone", None)
        if backbone is not None and not any(
            parameter.requires_grad for parameter in backbone.parameters()
        ):
            backbone.eval()
        images = self._prepare_images(batch["images"])
        task_ids = batch["task_ids"].to(self.device)
        targets = batch["labels"]

        self.optimizer.zero_grad()

        if self.mixed_precision:
            autocast_ctx = (
                torch.amp.autocast("cuda")
                if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
                else torch.cuda.amp.autocast()
            )
            with autocast_ctx:
                logits = self.model(images)
                loss, metrics = self.criterion(logits, targets, task_ids)

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; optimizer update aborted")
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            logits = self.model(images)
            loss, metrics = self.criterion(logits, targets, task_ids)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; optimizer update aborted")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float("inf"), error_if_nonfinite=True)
            self.optimizer.step()

        return float(loss.detach().item()), metrics

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Runs one complete training epoch over train_loader.
        """
        self.model.train()
        total_loss = 0.0
        head_losses = {"loss_a": 0.0, "loss_b": 0.0, "loss_c": 0.0}
        counts = {"loss_a": 0, "loss_b": 0, "loss_c": 0}
        num_batches = len(train_loader)
        max_batches = num_batches
        if self.max_batches_per_epoch is not None:
            max_batches = min(num_batches, max(1, self.max_batches_per_epoch))

        if max_batches < num_batches:
            print(
                f"[*] Epoch {epoch}: speed mode {max_batches:,d}/{num_batches:,d} batches "
                f"(set max_batches_per_epoch=None for a full epoch).",
                flush=True,
            )

        start_time = time.monotonic()
        running_loss = 0.0
        processed = 0
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= max_batches:
                break
            self.check_runtime()
            loss_val, metrics = self.train_step(batch)
            total_loss += loss_val
            running_loss += loss_val
            processed += 1

            for k in head_losses:
                if metrics.get(k, 0.0) > 0.0:
                    head_losses[k] += metrics[k]
                    counts[k] += 1

            if processed == 1 or processed % self.log_interval == 0 or processed == max_batches:
                elapsed = time.monotonic() - start_time
                avg_running = running_loss / processed
                eta = elapsed / processed * (max_batches - processed)
                print(
                    f"  [Epoch {epoch:02d}] batch {processed:,d}/{max_batches:,d} | "
                    f"loss={avg_running:.4f} (A={head_losses['loss_a']/max(1, counts['loss_a']):.4f}, "
                    f"B={head_losses['loss_b']/max(1, counts['loss_b']):.4f}, C={head_losses['loss_c']/max(1, counts['loss_c']):.4f}) | "
                    f"LR={[g['lr'] for g in self.optimizer.param_groups]} | "
                    f"VRAM={self._peak_memory_mb():.1f}MB | elapsed={elapsed / 60:.1f}m | "
                    f"eta={eta / 60:.1f}m",
                    flush=True,
                )

        elapsed = time.monotonic() - start_time
        if not processed:
            raise ValueError("Training loader produced no batches")
        avg_loss = total_loss / processed
        summary = {
            "train_loss": avg_loss,
            "train_loss_a": head_losses["loss_a"] / max(1, counts["loss_a"]),
            "train_loss_b": head_losses["loss_b"] / max(1, counts["loss_b"]),
            "train_loss_c": head_losses["loss_c"] / max(1, counts["loss_c"]),
            "train_time_sec": elapsed,
        }
        return summary

    def _val_autocast(self):
        """Returns the AMP context used during validation/inference."""
        if not self.mixed_precision:
            return torch.autocast(device_type=self.device.type, enabled=False)
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast(device_type=self.device.type)
        return torch.cuda.amp.autocast()

    @torch.no_grad()
    def validate_loaders(
        self,
        val_loader_a: Optional[DataLoader] = None,
        val_loader_b: Optional[DataLoader] = None,
        val_loader_c: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """
        Validates model performance on separate task validation DataLoaders.
        Computes AUROC metrics independently for each head:
        - Head A: Macro AUROC across 14 NIH pathologies.
        - Head B: Binary AUROC for TB.
        - Head C: Macro OvR AUROC for COVID-19 4-class.
        """
        self.model.eval()
        metrics: Dict[str, float] = {
            "val_auc_a": float("nan"),
            "val_auc_b": float("nan"),
            "val_auc_c": float("nan"),
            "val_combined_score": 0.50,
        }

        # 1. Evaluate Head A
        if val_loader_a is not None and len(val_loader_a) > 0:
            val_total_a = len(val_loader_a)
            if self.max_val_batches_per_head is not None:
                val_total_a = min(val_total_a, max(1, self.max_val_batches_per_head))
            print(
                f"[*] Validating Head A (NIH): {val_total_a:,d}/{len(val_loader_a):,d} batches...",
                flush=True,
            )
            val_start = time.time()
            all_preds_a, all_targets_a = [], []
            for batch_idx, batch in enumerate(val_loader_a):
                if batch_idx >= val_total_a:
                    break
                if isinstance(batch, dict):
                    images = self._prepare_images(batch["images"])
                else:
                    images = self._prepare_images(batch[0])
                targets = batch["labels"] if isinstance(batch, dict) else batch[1]
                self.check_runtime()
                with self._val_autocast():
                    preds = self.model.predict(images)["head_a"].cpu().numpy()
                all_preds_a.append(preds)
                if isinstance(targets, list):
                    all_targets_a.append(torch.stack(targets).cpu().numpy())
                else:
                    all_targets_a.append(targets.cpu().numpy())
                if (batch_idx + 1) % 20 == 0 or batch_idx + 1 == val_total_a:
                    print(
                        f"  [Val A] batch {batch_idx + 1:,d}/{val_total_a:,d} "
                        f"({time.time() - val_start:.1f}s)",
                        flush=True,
                    )

            if all_preds_a:
                y_pred = np.concatenate(all_preds_a, axis=0)
                y_true = np.concatenate(all_targets_a, axis=0)
                aucs = []
                for c in range(y_true.shape[1]):
                    # Compute AUROC if both positive and negative samples exist
                    if len(np.unique(y_true[:, c])) > 1:
                        aucs.append(roc_auc_score(y_true[:, c], y_pred[:, c]))
                metrics["val_auc_a"] = float(np.mean(aucs)) if aucs else float("nan")

        # 2. Evaluate Head B
        if val_loader_b is not None and len(val_loader_b) > 0:
            val_total_b = len(val_loader_b)
            if self.max_val_batches_per_head is not None:
                val_total_b = min(val_total_b, max(1, self.max_val_batches_per_head))
            print(
                f"[*] Validating Head B (TB): {val_total_b:,d}/{len(val_loader_b):,d} batches...",
                flush=True,
            )
            val_start = time.time()
            all_preds_b, all_targets_b = [], []
            for batch_idx, batch in enumerate(val_loader_b):
                if batch_idx >= val_total_b:
                    break
                if isinstance(batch, dict):
                    images = self._prepare_images(batch["images"])
                else:
                    images = self._prepare_images(batch[0])
                targets = batch["labels"] if isinstance(batch, dict) else batch[1]
                self.check_runtime()
                with self._val_autocast():
                    preds = self.model.predict(images)["head_b"].cpu().numpy().reshape(-1)
                all_preds_b.append(preds)
                if isinstance(targets, list):
                    all_targets_b.append(torch.stack(targets).cpu().numpy().reshape(-1))
                else:
                    all_targets_b.append(targets.cpu().numpy().reshape(-1))
                if (batch_idx + 1) % 20 == 0 or batch_idx + 1 == val_total_b:
                    print(
                        f"  [Val B] batch {batch_idx + 1:,d}/{val_total_b:,d} "
                        f"({time.time() - val_start:.1f}s)",
                        flush=True,
                    )

            if all_preds_b:
                y_pred = np.concatenate(all_preds_b, axis=0)
                y_true = np.concatenate(all_targets_b, axis=0)
                if len(np.unique(y_true)) > 1:
                    metrics["val_auc_b"] = float(roc_auc_score(y_true, y_pred))

        # 3. Evaluate Head C (binary screening or multi-class benchmark)
        if val_loader_c is not None and len(val_loader_c) > 0:
            val_total_c = len(val_loader_c)
            if self.max_val_batches_per_head is not None:
                val_total_c = min(val_total_c, max(1, self.max_val_batches_per_head))
            print(
                f"[*] Validating Head C (COVIDx): {val_total_c:,d}/{len(val_loader_c):,d} batches...",
                flush=True,
            )
            val_start = time.time()
            all_preds_c, all_targets_c = [], []
            for batch_idx, batch in enumerate(val_loader_c):
                if batch_idx >= val_total_c:
                    break
                if isinstance(batch, dict):
                    images = self._prepare_images(batch["images"])
                else:
                    images = self._prepare_images(batch[0])
                targets = batch["labels"] if isinstance(batch, dict) else batch[1]
                self.check_runtime()
                with self._val_autocast():
                    preds = self.model.predict(images)["head_c"].cpu().numpy()
                all_preds_c.append(preds)
                if isinstance(targets, list):
                    all_targets_c.append(torch.stack(targets).cpu().numpy().reshape(-1))
                else:
                    all_targets_c.append(targets.cpu().numpy().reshape(-1))
                if (batch_idx + 1) % 20 == 0 or batch_idx + 1 == val_total_c:
                    print(
                        f"  [Val C] batch {batch_idx + 1:,d}/{val_total_c:,d} "
                        f"({time.time() - val_start:.1f}s)",
                        flush=True,
                    )

            if all_preds_c:
                y_pred = np.concatenate(all_preds_c, axis=0)
                y_true = np.concatenate(all_targets_c, axis=0).ravel()
                if y_pred.ndim > 1 and y_pred.shape[1] == 1:
                    y_pred = y_pred.ravel()
                if len(np.unique(y_true)) > 1:
                    try:
                        if y_pred.ndim == 1 or y_pred.shape[1] == 1:
                            metrics["val_auc_c"] = float(roc_auc_score(y_true, y_pred.ravel()))
                        else:
                            metrics["val_auc_c"] = float(
                                roc_auc_score(y_true, y_pred, multi_class="ovr", average="macro")
                            )
                    except Exception:
                        metrics["val_auc_c"] = float("nan")

        # Calculate weighted combined validation score
        w_a = self.metric_weights.get("auc_a", 0.40)
        w_b = self.metric_weights.get("auc_b", 0.30)
        w_c = self.metric_weights.get("auc_c", 0.30)
        if not all(math.isfinite(metrics[key]) for key in ("val_auc_a", "val_auc_b", "val_auc_c")):
            raise ValueError("Validation AUROC unavailable: each head needs eligible positive/negative labels")
        score = (
            w_a * metrics["val_auc_a"] +
            w_b * metrics["val_auc_b"] +
            w_c * metrics["val_auc_c"]
        )
        metrics["val_combined_score"] = float(score)
        return metrics

    def _save_checkpoint(
        self,
        path: str,
        epoch: int,
        val_metrics: Optional[Dict[str, float]],
        stage: str,
    ) -> None:
        """Atomically saves a resumable checkpoint (survives Kaggle interruptions)."""
        payload = {
            "epoch": epoch,
            "run_id": self.run_id,
            "backbone_name": getattr(self.model, "backbone_name", None),
            "img_size": getattr(self.model, "img_size", None),
            "head_norm": getattr(self.model, "head_norm_name", None),
            "input_pipeline_identity": self.input_pipeline_identity,
            "stage": stage,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.mixed_precision else None,
            "lr_scheduler_state_dict": (
                self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None
            ),
            "best_val_score": self.best_val_score,
            "patience_counter": self.patience_counter,
            "val_metrics": val_metrics,
            "history": self.history,
            "early_stopping_reference": self.early_stopping_reference,
            "train_metrics": self.pending_train_metrics,
            "stop_reason": self.stop_reason,
            "selection_policy": {"min_delta": self.early_stopping_min_delta, "metric_weights": self.metric_weights},
        }
        with atomic_output(path) as temporary:
            torch.save(payload, temporary)

    def _write_history_csv(self, history_path: str) -> pd.DataFrame:
        """Atomically persists training_history.csv for crash-safe Kaggle telemetry."""
        history_df = pd.DataFrame(self.history)
        with atomic_output(history_path) as temporary:
            history_df.to_csv(temporary, index=False)
        return history_df

    def runtime_exhausted(self):
        return self.max_runtime_minutes is not None and (time.monotonic() - self.runtime_started) >= self.max_runtime_minutes * 60

    def check_runtime(self):
        if self.runtime_exhausted():
            raise RuntimeBudgetExceeded("[Quota Guard] Wall-clock budget exhausted")

    def _peak_memory_mb(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
        return 0.0

    def fit(self, train_loader, val_loader_a=None, val_loader_b=None, val_loader_c=None,
            epochs=25, save_name="best_model.pth", resume_from=None):
        """Resume pending validation before training again; checkpoint only complete epochs.

        Deadline interruption during training retains the prior durable checkpoint;
        that unfinished epoch must be replayed. A trained checkpoint resumes only
        validation. A validated checkpoint continues at the next epoch.
        """
        best_path = os.path.join(self.checkpoint_dir, save_name)
        last_path = os.path.join(self.checkpoint_dir, "last_model.pth")
        history_path = os.path.join(self.results_dir, "training_history.csv")
        if os.path.abspath(best_path) == os.path.abspath(last_path):
            raise ValueError("Best checkpoint and last_model.pth must have distinct names")
        lock_paths = sorted({os.path.join(os.path.abspath(directory), ".training.lock") for directory in (self.checkpoint_dir, self.results_dir)})
        with ExitStack() as stack:
            for path in lock_paths:
                stack.enter_context(artifact_lock(path))
            return self._fit_locked(train_loader, val_loader_a, val_loader_b, val_loader_c,
                                    epochs, best_path, last_path, history_path, resume_from)

    def _fit_locked(self, train_loader, val_loader_a, val_loader_b, val_loader_c,
                    epochs, best_path, last_path, history_path, resume_from):
        start_epoch, pending = 1, False
        if resume_from:
            if not os.path.isfile(resume_from):
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_from}")
            checkpoint = torch.load(resume_from, map_location="cpu", weights_only=False)
            if checkpoint.get("stage") not in {"trained", "validated"}:
                raise ValueError("Resume requires a trained/validated checkpoint")
            if checkpoint.get("input_pipeline_identity") != self.input_pipeline_identity:
                raise ValueError("Resume input pipeline identity mismatch; restore the original anatomical checkpoint/configuration")
            if checkpoint.get("backbone_name") not in {None, getattr(self.model, "backbone_name", None)}:
                raise ValueError("Resume backbone mismatch")
            for key, actual in (("img_size", getattr(self.model, "img_size", None)), ("head_norm", getattr(self.model, "head_norm_name", None))):
                if key in checkpoint and checkpoint[key] != actual:
                    raise ValueError(f"Resume {key} mismatch")
            saved_policy = checkpoint.get("selection_policy")
            expected_policy = {"min_delta": self.early_stopping_min_delta, "metric_weights": self.metric_weights}
            if saved_policy is not None and saved_policy != expected_policy:
                raise ValueError("Resume selection policy mismatch")
            self.run_id = checkpoint.get("run_id", self.run_id)
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            saved_scheduler = checkpoint.get("lr_scheduler_state_dict")
            if self.lr_scheduler is not None:
                if not saved_scheduler:
                    raise ValueError("Resume checkpoint has no scheduler state")
                if "T_max" in saved_scheduler and saved_scheduler["T_max"] != getattr(self.lr_scheduler, "T_max", None):
                    raise ValueError("Resume cosine schedule horizon changed; keep the original --epochs")
                self.lr_scheduler.load_state_dict(saved_scheduler)
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if self.mixed_precision and checkpoint.get("scaler_state_dict"):
                self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
            self.best_val_score = float(checkpoint.get("best_val_score", -1))
            if not math.isfinite(self.best_val_score):
                raise ValueError("Non-finite best score in resume checkpoint")
            self.early_stopping_reference = float(checkpoint.get("early_stopping_reference", self.best_val_score))
            self.patience_counter = int(checkpoint.get("patience_counter", 0))
            self.history = checkpoint.get("history", []) or []
            self.pending_train_metrics = checkpoint.get("train_metrics")
            pending = checkpoint["stage"] == "trained"
            start_epoch = int(checkpoint["epoch"]) + (0 if pending else 1)
            if self.best_val_score >= 0:
                source_best = os.path.join(os.path.dirname(resume_from), os.path.basename(best_path))
                if not os.path.isfile(source_best):
                    raise FileNotFoundError("Resume requires the matching best checkpoint beside last_model.pth")
                selected = torch.load(source_best, map_location="cpu", weights_only=False)
                if selected.get("input_pipeline_identity") != self.input_pipeline_identity:
                    raise ValueError("Best checkpoint input pipeline identity mismatch")
                if checkpoint.get("run_id") and selected.get("run_id") != self.run_id:
                    raise ValueError("Best and last checkpoints belong to different runs")
                selected_score = float(selected.get("best_val_score", -1))
                if not math.isclose(selected_score, self.best_val_score, abs_tol=1e-10):
                    # Crash after best replace but before last replace: replay validation
                    # on the trained weights, keeping the already committed selection.
                    if not (pending and selected.get("epoch") == checkpoint["epoch"] and selected_score > self.best_val_score):
                        raise ValueError("Best and last checkpoint scores disagree; restore a consistent pair")
                    self.best_val_score = selected_score
                if os.path.abspath(source_best) != os.path.abspath(best_path):
                    if os.path.exists(best_path):
                        raise FileExistsError(f"Refusing to replace unrelated best checkpoint: {best_path}")
                    with atomic_output(best_path) as temporary:
                        shutil.copyfile(source_best, temporary)
            # Optimization happened before a 'trained' save; scheduler has not stepped yet.
            if pending:
                self.optimizer._opt_called = True
            print(f"[Resume] {resume_from} | epoch={start_epoch} | pending_validation={pending} | best={self.best_val_score:.4f}", flush=True)
        elif any(os.path.exists(path) for path in (best_path, last_path)):
            raise FileExistsError("Existing run artifacts found; use --resume or a new output directory")
        elif os.path.isfile(history_path):
            # A quota stop before the first complete epoch may leave only an empty CSV.
            try:
                previous_history = pd.read_csv(history_path)
            except pd.errors.EmptyDataError:
                previous_history = pd.DataFrame()
            if not previous_history.empty:
                raise FileExistsError("Validated history exists without checkpoints; restore the run artifacts")

        self._write_history_csv(history_path)

        if not pending and self.patience_counter >= self.early_stopping_patience:
            self.stop_reason = "early_stopping"
            print("[Early Stopping] Resume checkpoint already exhausted patience; no additional training.", flush=True)
            return self._write_history_csv(history_path)

        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.monotonic()
            train_metrics = self.pending_train_metrics if pending else None
            try:
                self.check_runtime()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(self.device)
                if not pending:
                    train_metrics = self.train_epoch(train_loader, epoch)
                    self.pending_train_metrics = train_metrics
                    self._save_checkpoint(last_path, epoch, None, "trained")
                    print(f"[Epoch {epoch:02d}] Last checkpoint saved (trained; validation pending).", flush=True)
                self.check_runtime()
                val_metrics = self.validate_loaders(val_loader_a, val_loader_b, val_loader_c)
            except RuntimeBudgetExceeded:
                self.stop_reason = "quota"
                print(f"[Quota Guard] Budget reached in epoch {epoch}; keeping completed checkpoint; calibration deferred.", flush=True)
                break
            current = float(val_metrics["val_combined_score"])
            if not math.isfinite(current):
                raise ValueError("Non-finite validation score; best checkpoint preserved")
            previous_best = self.best_val_score
            selected = current > previous_best
            meaningful = self.early_stopping_reference < 0 or current > self.early_stopping_reference + self.early_stopping_min_delta
            if selected:
                self.best_val_score = current
            if meaningful:
                self.early_stopping_reference = current
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            # Record the LR that produced these weights, then persist the next-epoch scheduler state.
            lrs = {str(g.get("name", f"group_{i}")): float(g["lr"]) for i, g in enumerate(self.optimizer.param_groups)}
            record = {"epoch": epoch, **(train_metrics or {k: float("nan") for k in ("train_loss", "train_loss_a", "train_loss_b", "train_loss_c")}), **val_metrics,
                      "best_val_score": self.best_val_score, "patience_counter": self.patience_counter,
                      "epoch_time_s": round(time.monotonic() - epoch_start, 2),
                      "total_elapsed_min": round((time.monotonic() - self.runtime_started) / 60, 2),
                      "gpu_peak_mem_mb": round(self._peak_memory_mb(), 1), "lr": next(iter(lrs.values()))}
            record.update({f"lr_{name}": value for name, value in lrs.items()})
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.history.append(record)
            self.pending_train_metrics = None
            if selected:
                self._save_checkpoint(best_path, epoch, val_metrics, "validated")
            self._save_checkpoint(last_path, epoch, val_metrics, "validated")
            self._write_history_csv(history_path)
            print(f"[Epoch {epoch:02d}/{epochs:02d}] Loss={record.get('train_loss', float('nan')):.4f} "
                  f"(A={record.get('train_loss_a', float('nan')):.4f}, B={record.get('train_loss_b', float('nan')):.4f}, C={record.get('train_loss_c', float('nan')):.4f}) | "
                  f"S_val={current:.4f} (AUC_A={val_metrics['val_auc_a']:.4f}, AUC_B={val_metrics['val_auc_b']:.4f}, AUC_C={val_metrics['val_auc_c']:.4f}) | "
                  f"Best={self.best_val_score:.4f} delta={current-previous_best:+.4f} | Patience={self.patience_counter}/{self.early_stopping_patience} | "
                  f"LR={lrs} | VRAM={record['gpu_peak_mem_mb']:.1f}MB | Time={record['epoch_time_s']:.1f}s | selected={selected}", flush=True)
            pending = False
            if self.patience_counter >= self.early_stopping_patience:
                self.stop_reason = "early_stopping"
                print(f"[Early Stopping] Triggered at epoch {epoch}, min_delta={self.early_stopping_min_delta:.4f}.", flush=True)
                break
            if self.runtime_exhausted():
                self.stop_reason = "quota"
                print(f"[Quota Guard] Budget reached after epoch {epoch}; calibration deferred.", flush=True)
                break
        return self._write_history_csv(history_path)
