"""Deliberate damage to images: the kinds of change real images go through.

Used two ways:

- **Robustness tests:** each test image gets one fixed perturbation at one
  strength, before the normal preprocessing, to see how far scores fall.
- **Training augmentation:** a random mix of the same kinds of damage, so the
  model also learns from degraded images.

Gaussian noise is a test-only perturbation. It is never used in augmentation,
so the tests include one kind of damage the augmented model has not seen.
"""

import io
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from mdd.preprocessing.image import sample_rng, to_rgb

Perturb = Callable[[bytes, str], bytes]


def _decode(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        return to_rgb(image).copy()


def _png(image: Image.Image) -> bytes:
    """Lossless, so only the intended damage is added."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def downscale(image: Image.Image, factor: float) -> Image.Image:
    width, height = image.size
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    return image.resize(size, Image.Resampling.LANCZOS)


def blur(image: Image.Image, sigma: float) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=sigma))


def noise(image: Image.Image, std: float, rng: np.random.Generator) -> Image.Image:
    pixels = np.asarray(image, dtype=np.float32)
    noisy = pixels + rng.normal(0, std, pixels.shape)
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))


@dataclass(frozen=True)
class Level:
    """One perturbation at one strength, e.g. ('blur', 2.0)."""

    kind: str
    strength: float

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.strength:g}"


# The robustness test suite. JPEG strength is quality, resize is the scale
# factor, blur is the Gaussian sigma in pixels, noise is the std on 0-255.
TEST_LEVELS = (
    *(Level("jpeg", q) for q in (90, 70, 50, 30)),
    *(Level("resize", f) for f in (0.75, 0.5, 0.25)),
    *(Level("blur", s) for s in (1.0, 2.0, 3.0)),
    *(Level("noise", s) for s in (5.0, 10.0, 20.0)),
    Level("social", 1.0),  # downscale x0.5, then JPEG quality 60
)


def apply_level(level: Level, seed: int) -> Perturb:
    """A fixed perturbation; noise is still seeded per sample, so it repeats."""

    def perturb(data: bytes, sample_id: str) -> bytes:
        image = _decode(data)
        if level.kind == "jpeg":
            return jpeg(image, int(level.strength))
        if level.kind == "resize":
            return _png(downscale(image, level.strength))
        if level.kind == "blur":
            return _png(blur(image, level.strength))
        if level.kind == "noise":
            rng = sample_rng(seed, f"noise:{sample_id}")
            return _png(noise(image, level.strength, rng))
        if level.kind == "social":
            return jpeg(downscale(image, 0.5), 60)
        raise ValueError(f"unknown perturbation {level.kind!r}")

    return perturb


def random_degradation(seed: int) -> Perturb:
    """Training augmentation: each kind of damage applied with probability 0.5.

    Fixed per sample through its own seeded generator, so the augmented
    features are the same every time they are extracted.
    """

    def perturb(data: bytes, sample_id: str) -> bytes:
        rng = sample_rng(seed, f"augment:{sample_id}")
        image = _decode(data)
        if rng.random() < 0.5:
            image = downscale(image, float(rng.uniform(0.25, 1.0)))
        if rng.random() < 0.5:
            image = blur(image, float(rng.uniform(0.5, 3.0)))
        if rng.random() < 0.5:
            return jpeg(image, int(rng.integers(30, 96)))
        return _png(image)

    return perturb
