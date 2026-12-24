"""Datasets the project may use, and the terms each one comes with."""

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from mdd.data.schema import Modality
from mdd.errors import ConfigError, MDDError
from mdd.utils.config import PROJECT_ROOT

DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "datasets" / "registry.yaml"


class AccessStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    REQUESTED = "requested"
    AVAILABLE = "available"
    REFUSED = "refused"


class AccessError(MDDError):
    """The dataset is unknown or not available for use."""


class DatasetEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    modality: Modality
    source_url: str
    upstream: str | None = None
    licence: str
    commercial_use: Literal["yes", "no", "unknown"]
    redistribution: str
    access_method: Literal["open", "form", "aws"]
    status: AccessStatus
    role: str
    notes: str | None = None


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    datasets: list[DatasetEntry]

    @field_validator("datasets")
    @classmethod
    def _unique_ids(cls, datasets: list[DatasetEntry]) -> list[DatasetEntry]:
        ids = [entry.id for entry in datasets]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise ValueError(f"repeated dataset ids: {repeated}")
        return datasets

    def get(self, dataset_id: str) -> DatasetEntry:
        for entry in self.datasets:
            if entry.id == dataset_id:
                return entry
        raise AccessError(f"{dataset_id!r} is not in the dataset registry")

    def require_available(self, dataset_id: str) -> DatasetEntry:
        """Return the entry, or stop if its terms have not been accepted."""
        entry = self.get(dataset_id)
        if entry.status is not AccessStatus.AVAILABLE:
            raise AccessError(
                f"{dataset_id!r} has status {entry.status.value!r}. Set it to 'available' "
                "in the registry only after access is granted and its terms are accepted."
            )
        return entry


def load_registry(path: Path = DEFAULT_REGISTRY) -> Registry:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Registry.model_validate(raw)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read dataset registry {path}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigError(f"Invalid dataset registry {path}:\n{exc}") from exc
