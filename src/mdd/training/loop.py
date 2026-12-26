"""The training loop: mixed precision, gradient accumulation, warm-up, checkpoints."""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mdd.errors import MDDError

logger = logging.getLogger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class TrainingError(MDDError):
    """Training cannot continue, for example because the loss became NaN."""


@dataclass
class TrainState:
    epoch: int = 0  # epochs completed
    step: int = 0  # optimiser steps taken
    best_val_auc: float = -1.0
    best_epoch: int = -1
    epochs_without_improvement: int = 0


def warmup_cosine(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    """Learning-rate multiplier: linear warm-up, then cosine decay towards zero."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return factor


def _autocast(device: torch.device, enabled: bool) -> torch.autocast:
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    mixed_precision: bool,
    accumulation: int,
    state: TrainState,
    log_every: int = 50,
    on_log: Callable[[dict[str, float], int], None] | None = None,
) -> dict[str, float]:
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss, seen, started = 0.0, 0, time.perf_counter()
    optimiser.zero_grad(set_to_none=True)
    batches = len(loader)
    for i, (images, labels, _) in enumerate(loader):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device, mixed_precision):
            loss = loss_fn(model(images).squeeze(1).float(), labels)
        if not torch.isfinite(loss):
            raise TrainingError(f"loss became {loss.item()} at epoch {state.epoch}, batch {i}")
        scaler.scale(loss / accumulation).backward()

        if (i + 1) % accumulation == 0 or i + 1 == batches:
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)
            scheduler.step()
            state.step += 1
            if on_log and state.step % log_every == 0:
                on_log(
                    {"train/loss": loss.item(), "train/lr": scheduler.get_last_lr()[0]},
                    state.step,
                )
        total_loss += loss.item() * len(labels)
        seen += len(labels)

    seconds = time.perf_counter() - started
    return {
        "train/epoch_loss": total_loss / max(1, seen),
        "train/images_per_second": seen / seconds,
    }


def predict(
    model: nn.Module, loader: DataLoader[Any], device: torch.device, mixed_precision: bool
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Probability of 'fake' for every sample, in dataset order."""
    model.eval()
    scores = np.full(len(loader.dataset), np.nan)
    with torch.no_grad():
        for images, _, indices in loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            with _autocast(device, mixed_precision):
                logits = model(images).squeeze(1).float()
            scores[indices.numpy()] = torch.sigmoid(logits).cpu().numpy()
    if np.isnan(scores).any():
        raise TrainingError("some samples received no score")
    return scores


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    state: TrainState,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "state": asdict(state),
        },
        temporary,
    )
    temporary.replace(path)


def load_checkpoint(path: Path, model: nn.Module, device: torch.device) -> dict[str, Any]:
    """Load model weights; returns the whole checkpoint for resuming."""
    checkpoint: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return checkpoint
