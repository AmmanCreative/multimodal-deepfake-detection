"""One training run, from index to saved checkpoints, in its own folder."""

import json
import logging
import platform
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch

from mdd.data.materialise import INDEX_SCHEMA
from mdd.data.pipeline import StageError, StagePaths
from mdd.data.settings import DataSettings
from mdd.evaluation.metrics import auc
from mdd.models.image import build_image_model, count_parameters, to_device
from mdd.training.config import TrainConfig
from mdd.training.data import ImageDataset, make_loader, subsample
from mdd.training.loop import (
    TrainState,
    load_checkpoint,
    predict,
    save_checkpoint,
    train_one_epoch,
    warmup_cosine,
)
from mdd.training.tracking import Tracker
from mdd.utils.env import git_state
from mdd.utils.io import read_parquet_rows, write_json
from mdd.utils.seeding import seed_everything

logger = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_index(paths: StagePaths) -> dict[str, list[dict[str, Any]]]:
    if not paths.index.exists():
        raise StageError(f"No image index at {paths.index}; run 'mdd materialise' first")
    rows = read_parquet_rows(paths.index, INDEX_SCHEMA)
    return {split: [r for r in rows if r["split"] == split] for split in ("train", "val", "test")}


def remove_families(rows: list[dict[str, Any]], families: tuple[str, ...]) -> list[dict[str, Any]]:
    """Drop fakes from the given generator families; real images are kept."""
    return [r for r in rows if r["generator_family"] not in families]


def check_families(index: dict[str, list[dict[str, Any]]], families: tuple[str, ...]) -> None:
    known = {r["generator_family"] for rows in index.values() for r in rows if r["label"] == "fake"}
    unknown = sorted(set(families) - known)
    if unknown:
        raise StageError(f"Unknown generator families {unknown}; choose from {sorted(known)}")


def select_rows(
    paths: StagePaths, config: TrainConfig, seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Index rows per split, cut to the configured limits for quick runs.

    Held-out families are removed from train and val only, so test still holds
    them and measures performance on generators never seen during training.
    """
    index = load_index(paths)
    holdout = config.data.holdout_families
    check_families(index, holdout)
    return {
        "train": subsample(
            remove_families(index["train"], holdout), config.data.max_train_samples, seed
        ),
        "val": subsample(
            remove_families(index["val"], holdout), config.data.max_eval_samples, seed
        ),
        "test": subsample(index["test"], config.data.max_eval_samples, seed),
    }


def device_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        info["gpu"] = properties.name
        info["gpu_memory_gib"] = round(properties.total_memory / 1024**3, 2)
    return info


def new_run_dir(runs_dir: Path, name: str) -> Path:
    run_dir = runs_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def train_run(
    config: TrainConfig,
    data_settings: DataSettings,
    paths: StagePaths,
    runs_dir: Path,
    seed: int,
    project_root: Path,
    resume: Path | None = None,
) -> Path:
    """Train, keeping the checkpoint with the best validation AUC. Returns the run folder."""
    seed_everything(seed)
    preprocess = config.effective_preprocess(data_settings.preprocess)
    rows = select_rows(paths, config, seed)
    if resume is not None:
        run_dir = resume
        saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if saved["train"] != config.model_dump(mode="json"):
            raise StageError("The training config differs from the run being resumed")
    else:
        git = git_state(project_root)
        if git["dirty"]:
            logger.warning("uncommitted changes: this run cannot be tied to one exact commit")
        run_dir = new_run_dir(runs_dir, config.name)
        write_json(
            {
                "train": config.model_dump(mode="json"),
                "preprocess": preprocess.model_dump(mode="json"),
                "seed": seed,
            },
            run_dir / "config.json",
        )
        write_json(
            {
                "git": git,
                "environment": device_info(),
                "data": {
                    "index_sha256": file_sha256(paths.index),
                    "splits_sha256": file_sha256(paths.splits),
                    "aligned_fakes": any(r["prior_quality"] is not None for r in rows["train"]),
                    "samples": {split: len(r) for split, r in rows.items()},
                },
                "started_at": datetime.now().isoformat(timespec="seconds"),
            },
            run_dir / "metadata.json",
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = config.optimisation.mixed_precision and device.type == "cuda"
    if device.type == "cpu":
        logger.warning("No CUDA GPU found; training on the CPU will be very slow")

    train_set = ImageDataset(rows["train"], paths.data_root, preprocess, seed, True)
    val_set = ImageDataset(rows["val"], paths.data_root, preprocess, seed, False)
    batch, workers = config.data.batch_size, config.data.num_workers
    train_loader = make_loader(train_set, batch, workers, shuffle_seed=seed)
    val_loader = make_loader(val_set, batch, workers, shuffle_seed=None)
    if len(train_loader) == 0:
        raise StageError("Training set is smaller than one batch; lower batch_size")

    model = to_device(build_image_model(config.model.architecture, config.model.pretrained), device)
    opt = config.optimisation
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=opt.learning_rate, weight_decay=opt.weight_decay
    )
    steps_per_epoch = -(-len(train_loader) // opt.gradient_accumulation)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, warmup_cosine(steps_per_epoch * opt.epochs, opt.warmup_steps)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=mixed_precision)
    state = TrainState()

    last = run_dir / "checkpoints" / "last.pt"
    if resume is not None:
        checkpoint = load_checkpoint(last, model, device)
        optimiser.load_state_dict(checkpoint["optimiser"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        state = TrainState(**checkpoint["state"])
        logger.info("resumed after epoch %d", state.epoch)

    tracker = Tracker(
        run_dir,
        config.tracking.wandb_project,
        run_dir.name,
        {
            **config.model_dump(mode="json"),
            "seed": seed,
            "preprocess": preprocess.model_dump(mode="json"),
        },
        config.tracking.wandb_mode,
    )
    tracker.summary({"parameters": count_parameters(model)})
    logger.info(
        "training %s on %s: %d train, %d val samples",
        config.model.architecture,
        device,
        len(train_set),
        len(val_set),
    )

    try:
        while state.epoch < opt.epochs and state.epochs_without_improvement < opt.patience:
            train_set.set_epoch(state.epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            epoch_metrics = train_one_epoch(
                model,
                train_loader,
                optimiser,
                scheduler,
                scaler,
                device,
                mixed_precision,
                opt.gradient_accumulation,
                state,
                on_log=tracker.log,
            )
            val_scores = predict(model, val_loader, device, mixed_precision)
            val_labels = [int(r["label"] == "fake") for r in rows["val"]]
            val_auc = auc(val_labels, val_scores)
            state.epoch += 1
            improved = val_auc > state.best_val_auc
            if improved:
                state.best_val_auc, state.best_epoch = val_auc, state.epoch
                state.epochs_without_improvement = 0
            else:
                state.epochs_without_improvement += 1

            if device.type == "cuda":
                epoch_metrics["gpu/peak_memory_gib"] = torch.cuda.max_memory_allocated() / 1024**3
            tracker.log({**epoch_metrics, "val/auc": val_auc, "epoch": state.epoch}, state.step)
            save_checkpoint(last, model, optimiser, scheduler, scaler, state)
            if improved:
                save_checkpoint(
                    run_dir / "checkpoints" / "best.pt", model, optimiser, scheduler, scaler, state
                )
            logger.info(
                "epoch %d: loss %.4f, val AUC %.4f%s",
                state.epoch,
                epoch_metrics["train/epoch_loss"],
                val_auc,
                " (best)" if improved else "",
            )
        tracker.summary({"best_val_auc": state.best_val_auc, "best_epoch": state.best_epoch})
        write_json(asdict(state), run_dir / "train_state.json")
    finally:
        tracker.finish()
    return run_dir
