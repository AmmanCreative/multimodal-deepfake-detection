import io

import numpy as np
import pytest
from PIL import Image, ImageCms, ImageFilter

from mdd.preprocessing.views import make_views, sharpness, standardise, to_srgb
from tests.conftest import encode_image, make_image


@pytest.mark.parametrize("size", [(100, 60), (400, 300), (1200, 1600)])
def test_any_size_gives_six_views(size: tuple[int, int]) -> None:
    image = standardise(encode_image("PNG", size), 0, "x")
    assert min(image.size) <= 512
    assert make_views(image).shape == (6, 224, 224, 3)


def test_same_content_gives_same_views() -> None:
    data = encode_image("JPEG", (300, 300))
    assert np.array_equal(
        make_views(standardise(data, 0, "x")), make_views(standardise(data, 0, "x"))
    )


def test_blur_lowers_sharpness() -> None:
    noise = np.random.default_rng(0).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    image = Image.fromarray(noise)
    assert sharpness(image.filter(ImageFilter.GaussianBlur(3))) < sharpness(image) / 10


def test_colour_profiles_good_and_broken() -> None:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    for icc in (profile, b"broken"):
        buffer = io.BytesIO()
        make_image((50, 50)).save(buffer, format="PNG", icc_profile=icc)
        with Image.open(buffer) as image:
            assert to_srgb(image).mode == "RGB"
