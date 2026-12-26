"""Perceptual hashes: fingerprints that stay similar when an image is re-saved.

Two copies of a photo, one re-compressed or resized, have different SHA-256
hashes but nearly identical perceptual hashes. That is what lets us find
near-duplicates that would otherwise leak between splits.
"""

import io

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

_SIDE = 32  # image is reduced to 32x32 grey pixels
_KEEP = 8  # the 8x8 lowest frequencies give a 64-bit hash
_MAX_PIXELS = 50_000_000


def _dct_matrix(n: int) -> NDArray[np.float64]:
    """Orthonormal DCT-II matrix, so the 2-D transform is D @ X @ D.T."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    matrix: NDArray[np.float64] = np.sqrt(2 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    matrix[0] /= np.sqrt(2)
    return matrix


_DCT = _dct_matrix(_SIDE)


def phash(image: Image.Image) -> int:
    """64-bit perceptual hash (the standard 'pHash' method)."""
    grey = ImageOps.exif_transpose(image).convert("L")
    small = grey.resize((_SIDE, _SIDE), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.float64)
    low = (_DCT @ pixels @ _DCT.T)[:_KEEP, :_KEEP]
    bits = (low > np.median(low)).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def phash_bytes(data: bytes) -> int | None:
    """Hash encoded image bytes, or return None if they cannot be decoded."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > _MAX_PIXELS:
                return None
            return phash(image)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def near_duplicate_pairs(
    hashes: NDArray[np.uint64], max_distance: int, chunk_rows: int = 256
) -> list[tuple[int, int]]:
    """All index pairs (i < j) whose hashes differ in at most ``max_distance`` bits.

    Compares every pair, in chunks to bound memory. For 35,000 images that is
    about 600 million comparisons, which takes seconds with NumPy.
    """
    pairs: list[tuple[int, int]] = []
    count = len(hashes)
    for start in range(0, count, chunk_rows):
        block = hashes[start : start + chunk_rows]
        distances = np.bitwise_count(block[:, None] ^ hashes[None, :])
        rows, cols = np.nonzero(distances <= max_distance)
        rows = rows + start
        keep = cols > rows
        pairs.extend(zip(rows[keep].tolist(), cols[keep].tolist(), strict=True))
    return pairs
