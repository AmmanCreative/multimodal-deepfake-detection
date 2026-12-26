import io

import numpy as np
from PIL import Image

from mdd.data.hashing import hamming, near_duplicate_pairs, phash, phash_bytes
from tests.conftest import encode_image, make_image


def recompress(data: bytes, quality: int) -> bytes:
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(data)) as image:
        image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def test_recompressed_and_resized_copies_stay_close() -> None:
    original = encode_image("PNG", size=(256, 256), seed=10)
    base = phash_bytes(original)
    recompressed = phash_bytes(recompress(original, 60))
    with Image.open(io.BytesIO(original)) as image:
        resized = phash(image.resize((128, 128)))
    assert base is not None and recompressed is not None
    assert hamming(base, recompressed) <= 4
    assert hamming(base, resized) <= 4


def test_different_images_are_far_apart() -> None:
    first, second = phash(make_image((128, 128), 1)), phash(make_image((128, 128), 2))
    assert hamming(first, second) > 10


def test_undecodable_bytes_give_no_hash() -> None:
    assert phash_bytes(b"broken") is None


def test_pair_search_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    hashes = rng.integers(0, 2**63, 300, dtype=np.uint64)
    hashes[10] = hashes[3] ^ np.uint64(0b111)  # 3 bits apart
    hashes[200] = hashes[3]  # identical
    found = near_duplicate_pairs(hashes, max_distance=3, chunk_rows=64)
    expected = [
        (i, j)
        for i in range(300)
        for j in range(i + 1, 300)
        if hamming(int(hashes[i]), int(hashes[j])) <= 3
    ]
    assert sorted(found) == expected
    assert (3, 10) in found and (3, 200) in found
