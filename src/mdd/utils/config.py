"""Load and validate YAML configuration."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mdd.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"
DATA_DIR_ENV = "MDD_DATA_DIR"


class _Section(BaseModel):
    """Reject unknown keys and prevent changes after loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Section):
    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")
    models_dir: Path = Path("models")


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_file: bool = True


class AppConfig(_Section):
    project_name: str = Field(min_length=1)
    # numpy only accepts seeds in the unsigned 32-bit range.
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    paths: PathsConfig = PathsConfig()
    logging: LoggingConfig = LoggingConfig()


def load_config(path: Path = DEFAULT_CONFIG, root: Path = PROJECT_ROOT) -> AppConfig:
    """Read a YAML file and return a validated config with absolute paths.

    Raises:
        ConfigError: if the file is missing, is not valid YAML, or fails validation.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read config file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc

    try:
        config = AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid config in {path}:\n{exc}") from exc

    # Joining with an absolute path returns that absolute path unchanged.
    data_dir = Path(os.environ.get(DATA_DIR_ENV) or config.paths.data_dir).expanduser()
    paths = PathsConfig(
        data_dir=root / data_dir,
        runs_dir=root / config.paths.runs_dir.expanduser(),
        models_dir=root / config.paths.models_dir.expanduser(),
    )
    return config.model_copy(update={"paths": paths})
