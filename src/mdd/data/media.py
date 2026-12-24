"""Read basic properties of media files without trusting them."""

import io
from dataclasses import dataclass

from PIL import Image

# Larger images are refused, as a guard against decompression bombs.
MAX_PIXELS = 50_000_000

# Standard JPEG luminance table (ITU-T T.81, Annex K). Encoders based on the
# reference libjpeg scale this table by a factor derived from the quality setting.
_STANDARD_LUMINANCE_TOTAL = sum(
    [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
     14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
     18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
)  # fmt: skip


@dataclass(frozen=True)
class ImageInfo:
    ok: bool
    error: str | None = None
    format: str | None = None
    width: int | None = None
    height: int | None = None
    color_mode: str | None = None
    jpeg_quality: float | None = None


def estimate_jpeg_quality(luminance_table: list[int]) -> float:
    """Estimate the libjpeg quality setting (1-100) from a luminance table.

    This reverses libjpeg's scaling. Comparing table totals keeps it independent
    of coefficient order. It is an estimate: encoders with custom tables
    produce numbers that are only roughly comparable.
    """
    scale = 100 * sum(luminance_table) / _STANDARD_LUMINANCE_TOTAL
    quality = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return round(min(max(quality, 1.0), 100.0), 1)


def inspect_image(data: bytes) -> ImageInfo:
    """Fully decode an image and report its properties, or why it failed."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()  # checks structure without decoding pixels
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if width * height > MAX_PIXELS:
                return ImageInfo(ok=False, error=f"too large: {width}x{height}")
            image.load()  # decodes every pixel, which catches truncated files
            quality = None
            tables = getattr(image, "quantization", None)
            if image.format == "JPEG" and tables:
                quality = estimate_jpeg_quality(list(tables[0]))
            return ImageInfo(
                ok=True,
                format=image.format,
                width=width,
                height=height,
                color_mode=image.mode,
                jpeg_quality=quality,
            )
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        # Pillow raises these for unreadable, truncated or malformed files.
        return ImageInfo(ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
