from pathlib import Path

import pytest

from mdd.data.generators import UNKNOWN_FAMILY, load_catalogue, normalise
from mdd.errors import ConfigError


@pytest.mark.parametrize("name", ["SD14", "sd_14", "Sd-1.4"])
def test_name_variants_match(name: str) -> None:
    assert load_catalogue().family_of(name) == "latent_diffusion"


def test_unknown_generator() -> None:
    assert load_catalogue().family_of("NewModel9000") == UNKNOWN_FAMILY


def test_normalise() -> None:
    assert normalise("Stable-Diffusion 1.4") == "stablediffusion14"


def test_malformed_catalogue(tmp_path: Path) -> None:
    path = tmp_path / "generators.yaml"
    path.write_text("generators: [1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_catalogue(path)
