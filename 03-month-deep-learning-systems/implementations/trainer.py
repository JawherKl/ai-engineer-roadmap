"""A compact device-aware trainer with validation, clipping and early stopping."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .common import resolve_device


class Trainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: nn.Module, device: str | torch.device | None = None,
                 grad_clip_norm: float | None = None):
        self.device = resolve_device(str(device) if device is not None else None)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.grad_clip_norm = grad_clip_norm
        if grad_clip_norm is not None and grad_clip_norm <= 0:
            raise ValueError("grad_clip_norm must be positive")
        self.history: list[dict[str, float]] = []

    def _run_epoch(self, loader, training: bool) -> dict[str, float]:
        self.model.train(training)
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch in loader:
                if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                    raise ValueError("Each DataLoader batch must contain (inputs, targets)")
                inputs, targets = batch[0].to(self.device), batch[1].to(self.device)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(inputs)
                loss = self.loss_fn(logits, targets)
                if training:
                    loss.backward()
                    if self.grad_clip_norm is not None:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.optimizer.step()
                batch_size = int(targets.shape[0])
                total_loss += float(loss.detach().item()) * batch_size
                if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[-1] == 1):
                    predicted = logits.detach().reshape(-1) >= 0.0
                    truth = targets.detach().reshape(-1) >= 0.5
                else:
                    predicted = logits.detach().argmax(dim=-1).reshape(-1)
                    truth = targets.detach().reshape(-1)
                total_correct += int((predicted == truth).sum().item())
                total_examples += batch_size
        if total_examples == 0:
            raise ValueError("DataLoader produced no batches")
        return {"loss": total_loss / total_examples, "accuracy": total_correct / total_examples}

    def fit(self, train_loader, val_loader, epochs: int = 20,
            patience: int | None = None, checkpoint_path: str | Path | None = None) -> list[dict[str, float]]:
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if patience is not None and patience < 1:
            raise ValueError("patience must be >= 1")
        best_loss = float("inf")
        best_state: dict[str, Any] | None = None
        best_epoch = 0
        stale_epochs = 0
        self.history = []
        for epoch in range(1, epochs + 1):
            train_stats = self._run_epoch(train_loader, training=True)
            val_stats = self._run_epoch(val_loader, training=False)
            row = {
                "epoch": float(epoch),
                "train_loss": train_stats["loss"],
                "train_accuracy": train_stats["accuracy"],
                "val_loss": val_stats["loss"],
                "val_accuracy": val_stats["accuracy"],
            }
            self.history.append(row)
            if val_stats["loss"] < best_loss - 1e-8:
                best_loss = val_stats["loss"]
                best_state = deepcopy(self.model.state_dict())
                best_epoch = epoch
                stale_epochs = 0
                if checkpoint_path is not None:
                    path = Path(checkpoint_path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"epoch": epoch, "val_loss": best_loss,
                                "model_state_dict": best_state}, path)
            else:
                stale_epochs += 1
            if patience is not None and stale_epochs >= patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_loss
        return self.history


def plot_history(history: list[dict[str, float]], output_path: str | Path, title: str = "Training history") -> None:
    """Save a loss plot; matplotlib is imported lazily for lightweight inference."""
    if not history:
        raise ValueError("history is empty")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["train_loss"] for row in history], label="train")
    if "val_loss" in history[0]:
        ax.plot(epochs, [row["val_loss"] for row in history], label="validation")
    ax.set(xlabel="Epoch", ylabel="Loss", title=title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)
