"""Map generator names to families, so tests can hold out whole families."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from mdd.errors import ConfigError
from mdd.utils.config import PROJECT_ROOT

DEFAULT_CATALOGUE = PROJECT_ROOT / "configs" / "generators.yaml"
UNKNOWN_FAMILY = "unknown"


class GeneratorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    family: str
    architecture: str


def normalise(name: str) -> str:
    """'Stable-Diffusion 1.4' and 'stable_diffusion14' both become 'stablediffusion14'."""
    return re.sub(r"[\s._-]+", "", name).lower()


class GeneratorCatalogue:
    def __init__(self, generators: dict[str, GeneratorInfo]) -> None:
        self._by_key = {normalise(name): info for name, info in generators.items()}

    def family_of(self, name: str) -> str:
        info = self._by_key.get(normalise(name))
        return info.family if info else UNKNOWN_FAMILY


def load_catalogue(path: Path = DEFAULT_CATALOGUE) -> GeneratorCatalogue:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        entries = {
            name: GeneratorInfo.model_validate(info) for name, info in raw["generators"].items()
        }
    except (OSError, yaml.YAMLError, KeyError, TypeError, AttributeError) as exc:
        raise ConfigError(f"Cannot read generator catalogue {path}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigError(f"Invalid generator catalogue {path}:\n{exc}") from exc
    return GeneratorCatalogue(entries)
