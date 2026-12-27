import io

import numpy as np
import pytest
from PIL import Image

from mdd.preprocessing.perturb import TEST_LEVELS, Level, apply_level, random_degradation
from tests.conftest import encode_image


def decode(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.copy()


SOURCE = encode_image("PNG", (200, 100), seed=4)


@pytest.mark.parametrize("level", TEST_LEVELS, ids=lambda level: level.name)
def test_every_level_returns_a_readable_image(level: Level) -> None:
    out = decode(apply_level(level, seed=0)(SOURCE, "s1"))
    assert out.mode == "RGB"
    if level.kind in {"resize", "social"}:
        assert out.width < 200
    else:
        assert out.size == (200, 100)


def test_blur_and_noise_change_the_image_as_expected() -> None:
    original = np.asarray(decode(SOURCE), dtype=float)
    blurred = np.asarray(decode(apply_level(Level("blur", 3), 0)(SOURCE, "s")), dtype=float)
    noisy = np.asarray(decode(apply_level(Level("noise", 20), 0)(SOURCE, "s")), dtype=float)
    assert np.abs(np.diff(blurred, axis=1)).mean() < np.abs(np.diff(original, axis=1)).mean()
    assert 10 < np.abs(noisy - original).mean() < 20


def test_perturbations_repeat_per_sample() -> None:
    noise = apply_level(Level("noise", 10), seed=0)
    assert noise(SOURCE, "a") == noise(SOURCE, "a") != noise(SOURCE, "b")
    augment = random_degradation(seed=0)
    assert augment(SOURCE, "a") == augment(SOURCE, "a")
