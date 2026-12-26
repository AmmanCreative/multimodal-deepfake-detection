"""One preprocessing path for every image, real or fake.

Tiny GenImage's real images are non-square JPEGs and its fakes are square PNGs,
so a detector could learn file properties instead of generation traces. Every
image therefore goes through the same steps:

1. Apply any EXIF rotation, then convert to RGB. Transparency is flattened
   onto mid-grey, and greyscale is copied into three channels.
2. Optionally resize so the shorter side has a fixed length
   (``resize_shorter_side``), then crop a fixed square. Without resizing, a crop
   keeps each image's native zoom level, which differs by generator; with it,
   every crop shows a similar share of its image, at the cost of the
   resampling blurring fine traces. Images smaller than the crop are enlarged.
3. Re-encode as JPEG at a random quality, the same range for both labels.

Real images were already JPEG-compressed once, so they end up compressed twice
and fakes once. ``align_compression`` removes that difference by giving each
fake one earlier JPEG pass, at full resolution, at a quality drawn from the real
images. That is a fixed property of each sample, the same in every split and
epoch, so it defines a corrected version of the benchmark rather than an
augmentation, and the model never sees the label.
"""

import hashlib
import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from mdd.data.settings import PreprocessSettings

_FILL = (128, 128, 128)


@dataclass(frozen=True)
class Processed:
    image: Image.Image
    jpeg_bytes: bytes
    quality: int


def sample_rng(seed: int, sample_id: str) -> np.random.Generator:
    """A generator unique to one sample, so evaluation crops and qualities are fixed."""
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def to_rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode == "RGB":
        return image
    if image.mode in {"RGBA", "LA", "PA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*_FILL, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def resize_shorter(image: Image.Image, length: int) -> Image.Image:
    """Scale so the shorter side is ``length`` pixels, keeping the aspect ratio.

    Lanczos filtering avoids aliasing when shrinking; enlarging uses the same filter.
    """
    width, height = image.size
    scale = length / min(width, height)
    if scale == 1:
        return image
    new_size = (max(length, round(width * scale)), max(length, round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def square_crop(image: Image.Image, size: int, rng: np.random.Generator | None) -> Image.Image:
    """Crop a size x size square: random position with ``rng``, centred without."""
    width, height = image.size
    if min(width, height) < size:
        scale = size / min(width, height)
        new_size = (max(size, round(width * scale)), max(size, round(height * scale)))
        image = image.resize(new_size, Image.Resampling.BICUBIC)
        width, height = image.size
    if rng is None:
        left, top = (width - size) // 2, (height - size) // 2
    else:
        left = int(rng.integers(0, width - size + 1))
        top = int(rng.integers(0, height - size + 1))
    return image.crop((left, top, left + size, top + size))


def jpeg_roundtrip(image: Image.Image, quality: int) -> tuple[Image.Image, bytes]:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    data = buffer.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        decoded.load()
        return decoded.copy(), data


class PriorQualitySampler:
    """Draws JPEG qualities from the real images' measured distribution."""

    def __init__(self, qualities: Sequence[float]) -> None:
        if not qualities:
            raise ValueError("need at least one measured real JPEG quality")
        self._qualities = sorted(min(100, max(1, round(q))) for q in qualities)

    def quality_for(self, seed: int, sample_id: str) -> int:
        """The same sample always gets the same quality."""
        rng = sample_rng(seed, f"prior:{sample_id}")
        return int(self._qualities[int(rng.integers(len(self._qualities)))])


def align_compression(data: bytes, quality: int) -> bytes:
    """One full-resolution JPEG pass, as a camera or photo site would apply."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = to_rgb(image)
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def preprocess(
    data: bytes, settings: PreprocessSettings, rng: np.random.Generator, train: bool
) -> Processed:
    """Apply the shared pipeline. ``train`` picks a random crop instead of the centre."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = to_rgb(image)
    if settings.resize_shorter_side is not None:
        rgb = resize_shorter(rgb, settings.resize_shorter_side)
    cropped = square_crop(rgb, settings.crop_size, rng if train else None)
    quality = int(rng.integers(settings.jpeg_quality_min, settings.jpeg_quality_max + 1))
    decoded, jpeg = jpeg_roundtrip(cropped, quality)
    return Processed(image=decoded, jpeg_bytes=jpeg, quality=quality)
