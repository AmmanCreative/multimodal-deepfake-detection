from pathlib import Path

import pytest

from mdd.data.registry import AccessError, load_registry
from mdd.errors import ConfigError


def test_shipped_registry_is_valid() -> None:
    registry = load_registry()
    assert registry.require_available("tiny_genimage").commercial_use == "no"


def test_dataset_without_access_is_refused() -> None:
    with pytest.raises(AccessError, match="requested"):
        load_registry().require_available("faceforensics_pp")


def test_unknown_dataset_is_refused() -> None:
    with pytest.raises(AccessError, match="not in the dataset registry"):
        load_registry().get("made_up")


def test_repeated_ids_are_rejected(tmp_path: Path) -> None:
    entry = """
  - id: demo
    name: Demo
    modality: image
    source_url: https://example.org
    licence: CC0
    commercial_use: "yes"
    redistribution: allowed
    access_method: open
    status: available
    role: test"""
    path = tmp_path / "registry.yaml"
    path.write_text("datasets:" + entry + entry, encoding="utf-8")
    with pytest.raises(ConfigError, match="repeated"):
        load_registry(path)
