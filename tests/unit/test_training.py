"""Training tests on tiny images, on the CPU. Skipped where PyTorch is not installed."""

from collections.abc import Callable
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from mdd.data.pipeline import (  # noqa: E402
    StageError,
    StagePaths,
    run_dedup,
    run_materialise,
    run_split,
)
from mdd.data.settings import DataSettings  # noqa: E402
from mdd.evaluation.evaluate import evaluate_run  # noqa: E402
from mdd.models.image import build_image_model  # noqa: E402
from mdd.training.config import PreprocessOverrides, TrainConfig  # noqa: E402
from mdd.training.data import ImageDataset  # noqa: E402
from mdd.training.loop import warmup_cosine  # noqa: E402
from mdd.training.run import load_index, train_run  # noqa: E402
from mdd.utils.io import read_parquet_rows  # noqa: E402
from tests.unit.data.test_pipeline import build, many  # noqa: E402

SETTINGS = DataSettings.model_validate(
    {"split": {"val_fraction": 0.3}, "preprocess": {"crop_size": 32}}
)
CONFIG = TrainConfig.model_validate(
    {
        "name": "test_run",
        "dataset": "tiny_genimage",
        "model": {"architecture": "resnet18", "pretrained": False},
        "data": {"batch_size": 8, "num_workers": 0},
        "optimisation": {"epochs": 2, "warmup_steps": 2, "mixed_precision": False},
        "evaluation": {"bootstrap_resamples": 20},
        "tracking": {"wandb_mode": "disabled"},
    }
)


@pytest.fixture
def prepared(make_tiny_genimage: Callable[..., Path]) -> StagePaths:
    paths = build(
        make_tiny_genimage,
        [*many(0, 24, 0, 0, "JPEG"), *many(100, 12, 1, 1), *many(200, 12, 1, 2)],
        [*many(300, 8, 0, 0, "JPEG"), *many(400, 8, 1, 1)],
    )
    run_dedup(paths, SETTINGS, workers=1)
    run_split(paths, SETTINGS, seed=0)
    run_materialise(paths, SETTINGS, seed=0, workers=1)
    return paths


def test_model_outputs_one_logit() -> None:
    model = build_image_model("resnet18", pretrained=False)
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 1)


def test_warmup_then_decay() -> None:
    factor = warmup_cosine(total_steps=100, warmup_steps=10)
    assert factor(0) == pytest.approx(0.1)
    assert factor(9) == pytest.approx(1.0)
    assert factor(55) == pytest.approx(0.5, abs=0.01)
    assert factor(100) == pytest.approx(0.0, abs=1e-6)


def test_materialise_aligns_fakes_only(prepared: StagePaths) -> None:
    rows = read_parquet_rows(prepared.index)
    fakes = [r for r in rows if r["label"] == "fake"]
    reals = [r for r in rows if r["label"] == "real"]
    assert all(r["path"].endswith(".jpg") and r["prior_quality"] for r in fakes)
    assert all(r["prior_quality"] is None for r in reals)
    assert {r["split"] for r in rows} == {"train", "val", "test"}


def test_training_augmentation_changes_by_epoch_but_repeats(prepared: StagePaths) -> None:
    rows = load_index(prepared)["train"]
    dataset = ImageDataset(rows, prepared.data_root, SETTINGS.preprocess, seed=0, train=True)
    first, label, index = dataset[0]
    assert first.shape == (3, 32, 32) and label.item() in (0.0, 1.0) and index == 0
    assert torch.equal(dataset[0][0], first)
    dataset.set_epoch(1)
    assert not torch.equal(dataset[0][0], first)


def test_train_evaluate_and_resume(prepared: StagePaths, tmp_path: Path) -> None:
    run_dir = train_run(CONFIG, SETTINGS, prepared, tmp_path / "runs", 0, tmp_path)
    assert (run_dir / "checkpoints" / "best.pt").exists()
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) == 2

    results = evaluate_run(run_dir, prepared)
    assert results["samples"]["test"] == 16
    assert 0 <= results["test"]["auc"]["value"] <= 1
    assert set(results["per_generator"]) == {"ADM"}
    assert len(read_parquet_rows(run_dir / "predictions.parquet")) == 16 + results["samples"]["val"]
    assert "| auc |" in (run_dir / "results.md").read_text()

    # Resuming a finished run trains nothing more and keeps the same state.
    assert train_run(CONFIG, SETTINGS, prepared, tmp_path / "runs", 0, tmp_path, resume=run_dir)
    changed = CONFIG.model_copy(update={"name": "other"})
    with pytest.raises(StageError, match="differs"):
        train_run(changed, SETTINGS, prepared, tmp_path / "runs", 0, tmp_path, resume=run_dir)


def test_preprocessing_override_is_used_and_recorded(prepared: StagePaths, tmp_path: Path) -> None:
    import json

    resized = CONFIG.model_copy(
        update={
            "preprocess": PreprocessOverrides(resize_shorter_side=48),
            "optimisation": CONFIG.optimisation.model_copy(update={"epochs": 1}),
        }
    )
    run_dir = train_run(resized, SETTINGS, prepared, tmp_path / "runs", 0, tmp_path)
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["preprocess"]["resize_shorter_side"] == 48
    assert saved["preprocess"]["crop_size"] == 32  # everything else from the data settings
    assert evaluate_run(run_dir, prepared)["preprocess"]["resize_shorter_side"] == 48


def test_alignment_cannot_be_overridden_per_run() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PreprocessOverrides.model_validate({"align_fake_compression": False})


def test_online_tracking_needs_a_key(
    prepared: StagePaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mdd.errors import ConfigError

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    online = CONFIG.model_copy(
        update={"tracking": CONFIG.tracking.model_copy(update={"wandb_mode": "online"})}
    )
    with pytest.raises(ConfigError, match="WANDB_API_KEY"):
        train_run(online, SETTINGS, prepared, tmp_path / "runs", 0, tmp_path)
