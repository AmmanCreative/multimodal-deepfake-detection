"""Training settings, read from a YAML file in configs/train/."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mdd.data.settings import PreprocessSettings
from mdd.errors import ConfigError


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSettings(_Section):
    architecture: Literal["resnet18", "resnet50"] = "resnet50"
    pretrained: bool = True


class DataLoaderSettings(_Section):
    batch_size: int = Field(default=32, ge=1)
    num_workers: int = Field(default=4, ge=0)
    max_train_samples: int | None = Field(default=None, ge=2)
    max_eval_samples: int | None = Field(default=None, ge=2)
    # Generator families removed from train and val (test keeps them), to measure
    # how well the detector handles generators it has never seen.
    holdout_families: tuple[str, ...] = ()


class OptimisationSettings(_Section):
    epochs: int = Field(default=5, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    weight_decay: float = Field(default=0.05, ge=0)
    warmup_steps: int = Field(default=200, ge=0)
    gradient_accumulation: int = Field(default=1, ge=1)
    mixed_precision: bool = True
    patience: int = Field(default=2, ge=1)


class EvaluationSettings(_Section):
    bootstrap_resamples: int = Field(default=1000, ge=10)


class TrackingSettings(_Section):
    wandb_project: str = "multimodal-deepfake-detection"
    wandb_mode: Literal["online", "offline", "disabled"] = "online"


class PreprocessOverrides(_Section):
    """Preprocessing changes for one run, applied on top of configs/data.yaml.

    Fake-compression alignment cannot be overridden here: it is fixed when the
    images are materialised, so changing it needs 'mdd materialise' again.
    """

    resize_shorter_side: int | None = Field(default=None, ge=32)
    crop_size: int | None = Field(default=None, ge=32)
    jpeg_quality_min: int | None = Field(default=None, ge=1, le=100)
    jpeg_quality_max: int | None = Field(default=None, ge=1, le=100)


class TrainConfig(_Section):
    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    dataset: str
    model: ModelSettings = ModelSettings()
    data: DataLoaderSettings = DataLoaderSettings()
    optimisation: OptimisationSettings = OptimisationSettings()
    evaluation: EvaluationSettings = EvaluationSettings()
    tracking: TrackingSettings = TrackingSettings()
    preprocess: PreprocessOverrides = PreprocessOverrides()

    def effective_preprocess(self, base: PreprocessSettings) -> PreprocessSettings:
        """The data settings with this run's overrides applied, validated again."""
        changes = self.preprocess.model_dump(exclude_none=True)
        return PreprocessSettings.model_validate({**base.model_dump(), **changes})


def load_train_config(path: Path) -> TrainConfig:
    try:
        return TrainConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read training config {path}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigError(f"Invalid training config {path}:\n{exc}") from exc
