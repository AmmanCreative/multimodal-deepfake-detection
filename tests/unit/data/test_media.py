import pytest

from mdd.data import media
from tests.conftest import encode_image


@pytest.mark.parametrize("quality", [30, 50, 75, 90, 95])
def test_jpeg_quality_estimate_is_close_to_the_setting(quality: int) -> None:
    info = media.inspect_image(encode_image("JPEG", size=(64, 64), quality=quality))
    assert info.ok and info.format == "JPEG"
    assert info.jpeg_quality == pytest.approx(quality, abs=1.5)


def test_png_is_read_without_jpeg_quality() -> None:
    info = media.inspect_image(encode_image("PNG", size=(40, 30)))
    assert (info.ok, info.format, info.width, info.height) == (True, "PNG", 40, 30)
    assert info.color_mode == "RGB" and info.jpeg_quality is None


@pytest.mark.parametrize(
    "data",
    [b"", b"not an image", encode_image("JPEG", size=(64, 64))[:300]],
    ids=["empty", "garbage", "truncated"],
)
def test_broken_files_are_reported_not_raised(data: bytes) -> None:
    info = media.inspect_image(data)
    assert not info.ok
    assert info.error


def test_oversized_images_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media, "MAX_PIXELS", 100)
    info = media.inspect_image(encode_image("PNG", size=(20, 20)))
    assert not info.ok and "too large" in (info.error or "")
