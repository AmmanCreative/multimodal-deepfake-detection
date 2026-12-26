"""Builders for small, fake datasets used across tests. No real media is stored."""

import io
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image


@pytest.fixture(autouse=True)
def _reset_project_logger() -> Iterator[None]:
    """CLI tests attach handlers to pytest's temporary streams; remove them afterwards."""
    yield
    logger = logging.getLogger("mdd")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


GENERATOR_NAMES = ["Real", "ADM", "BigGAN", "SD14", "Midjourney"]
REVISION = "0123456789abcdef0123456789abcdef01234567"


def make_image(size: tuple[int, int] = (32, 24), seed: int = 0, mode: str = "RGB") -> Image.Image:
    """A smooth random pattern. Different seeds give perceptually different images."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, (6, 6, 3), dtype=np.uint8)
    image = Image.fromarray(coarse).resize(size, Image.Resampling.BICUBIC)
    return image.convert(mode)


def encode_image(
    fmt: str = "PNG",
    size: tuple[int, int] = (32, 24),
    seed: int = 0,
    mode: str = "RGB",
    **options: int,
) -> bytes:
    buffer = io.BytesIO()
    make_image(size, seed, mode).save(buffer, format=fmt, **options)
    return buffer.getvalue()


Row = tuple[bytes, int, int, str]  # image bytes, label code, generator code, original name


def write_shard(path: Path, rows: list[Row], generator_names: list[str]) -> None:
    features = {
        "image": {"_type": "Image"},
        "label": {"names": ["real", "fake"], "_type": "ClassLabel"},
        "generator": {"names": generator_names, "_type": "ClassLabel"},
    }
    schema = pa.schema(
        [
            ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            ("label", pa.int64()),
            ("generator", pa.int64()),
        ],
        metadata={"huggingface": json.dumps({"info": {"features": features}})},
    )
    table = pa.Table.from_pylist(
        [
            {"image": {"bytes": data, "path": name}, "label": label, "generator": generator}
            for data, label, generator, name in rows
        ],
        schema=schema,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def make_tiny_genimage(tmp_path: Path) -> Callable[..., Path]:
    """Create data/raw/tiny_genimage with one train and one validation shard."""

    def build(
        train: list[Row] | None = None,
        validation: list[Row] | None = None,
        revision: str | None = REVISION,
        generator_names: list[str] = GENERATOR_NAMES,
    ) -> Path:
        raw = tmp_path / "data" / "raw"
        dataset = raw / "tiny_genimage"
        default_train: list[Row] = [
            (encode_image("JPEG", seed=1, quality=90), 0, 0, "n01440764_1.JPEG"),
            (encode_image("PNG", seed=2), 1, 1, "adm_1.PNG"),
            (encode_image("PNG", size=(16, 16), seed=3), 1, 2, "biggan_1.png"),
        ]
        default_validation: list[Row] = [
            (encode_image("JPEG", seed=4, quality=75), 0, 0, "n01440764_2.JPEG"),
            (encode_image("PNG", seed=5), 1, 4, "mj_1.png"),
        ]
        write_shard(
            dataset / "data" / "train-00000-of-00001.parquet",
            default_train if train is None else train,
            generator_names,
        )
        write_shard(
            dataset / "data" / "validation-00000-of-00001.parquet",
            default_validation if validation is None else validation,
            generator_names,
        )
        if revision is not None:
            (raw / "tiny_genimage.revision").write_text(revision + "\n", encoding="utf-8")
        return dataset

    return build
