import io

import numpy as np
import pytest
from PIL import Image

from mdd.data.settings import PreprocessSettings
from mdd.preprocessing.image import (
    preprocess,
    resize_shorter,
    sample_rng,
    square_crop,
    to_rgb,
)
from tests.conftest import encode_image, make_image

SETTINGS = PreprocessSettings(crop_size=64, jpeg_quality_min=70, jpeg_quality_max=80)


@pytest.mark.parametrize(
    ("fmt", "size", "mode"),
    [
        ("JPEG", (120, 90), "RGB"),
        ("PNG", (80, 80), "RGBA"),
        ("JPEG", (100, 70), "L"),
        ("PNG", (40, 40), "RGB"),
        ("PNG", (90, 90), "P"),
    ],
    ids=["real-like", "rgba", "grey", "too-small", "palette"],
)
def test_every_input_becomes_the_same_kind_of_file(
    fmt: str, size: tuple[int, int], mode: str
) -> None:
    result = preprocess(encode_image(fmt, size, mode=mode), SETTINGS, sample_rng(0, "x"), True)
    with Image.open(io.BytesIO(result.jpeg_bytes)) as decoded:
        assert (decoded.format, decoded.mode, decoded.size) == ("JPEG", "RGB", (64, 64))
    assert result.image.size == (64, 64)
    assert 70 <= result.quality <= 80


def test_transparent_pixels_become_grey() -> None:
    image = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    assert to_rgb(image).getpixel((0, 0)) == (128, 128, 128)


def test_large_images_are_cropped_not_resized() -> None:
    image = make_image((200, 100), seed=3)
    crop = square_crop(image, 64, rng=None)
    assert np.array_equal(np.asarray(crop), np.asarray(image)[18:82, 68:132])


def test_resize_gives_every_image_the_same_shorter_side() -> None:
    settings = PreprocessSettings(crop_size=64, resize_shorter_side=100)
    for size in [(400, 300), (1024, 1024), (50, 50)]:
        result = preprocess(encode_image("PNG", size), settings, sample_rng(0, "x"), False)
        assert result.image.size == (64, 64)
    assert resize_shorter(make_image((400, 300)), 100).size == (133, 100)


def test_resize_must_not_be_smaller_than_the_crop() -> None:
    with pytest.raises(ValueError, match="at least crop_size"):
        PreprocessSettings(crop_size=224, resize_shorter_side=200)


def test_same_sample_always_gets_the_same_result() -> None:
    data = encode_image("PNG", (100, 100), seed=1)
    first = preprocess(data, SETTINGS, sample_rng(7, "id"), train=True)
    again = preprocess(data, SETTINGS, sample_rng(7, "id"), train=True)
    assert first.jpeg_bytes == again.jpeg_bytes
