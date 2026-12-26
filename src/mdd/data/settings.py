"""Settings for the data stages, read from configs/data.yaml."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mdd.errors import ConfigError
from mdd.utils.config import PROJECT_ROOT

DEFAULT_DATA_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ValidationSettings(_Section):
    min_samples_per_generator: int = Field(default=100, ge=1)
    max_class_ratio: float = Field(default=1.5, ge=1)
    shortcut_min_share: float = Field(default=0.005, ge=0, le=1)
    shortcut_purity: float = Field(default=0.99, gt=0.5, le=1)


class DedupSettings(_Section):
    phash_max_distance: int = Field(default=4, ge=0, le=32)
    warn_group_size: int = Field(default=50, ge=2)


class SplitSettings(_Section):
    val_fraction: float = Field(default=0.15, gt=0, lt=1)
    test_source_splits: tuple[str, ...] = ("validation", "test")


class PreprocessSettings(_Section):
    crop_size: int = Field(default=224, ge=32)
    # Give every fake one JPEG pass at a quality drawn from the real images'
    # measured qualities, so both labels have been compressed before our step.
    align_fake_compression: bool = True
    # Resize so the shorter side has this many pixels before cropping, so every
    # crop shows a similar share of its image. None keeps native resolution.
    resize_shorter_side: int | None = Field(default=None, ge=32)
    jpeg_quality_min: int = Field(default=65, ge=1, le=100)
    jpeg_quality_max: int = Field(default=95, ge=1, le=100)

    @model_validator(mode="after")
    def _ordered(self) -> "PreprocessSettings":
        if self.jpeg_quality_min > self.jpeg_quality_max:
            raise ValueError("jpeg_quality_min must not exceed jpeg_quality_max")
        if self.resize_shorter_side is not None and self.resize_shorter_side < self.crop_size:
            raise ValueError("resize_shorter_side must be at least crop_size")
        return self


class AuditSettings(_Section):
    processed_samples_per_split: int = Field(default=2000, ge=10)
    # Extra audit variants: aligned preprocessing with these resize values.
    resize_candidates: tuple[int, ...] = ()


class DataSettings(_Section):
    validation: ValidationSettings = ValidationSettings()
    dedup: DedupSettings = DedupSettings()
    split: SplitSettings = SplitSettings()
    preprocess: PreprocessSettings = PreprocessSettings()
    audit: AuditSettings = AuditSettings()


def load_data_settings(path: Path = DEFAULT_DATA_CONFIG) -> DataSettings:
    try:
        return DataSettings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read data settings {path}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigError(f"Invalid data settings {path}:\n{exc}") from exc
