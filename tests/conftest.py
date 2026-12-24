"""Builders for small, fake datasets used across tests. No real media is stored."""

import io
import json
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

GENERATOR_NAMES = ["Real", "ADM", "BigGAN", "SD14", "Midjourney"]
REVISION = "0123456789abcdef0123456789abcdef01234567"


def encode_image(fmt: str = "PNG", size: tuple[int, int] = (32, 24), **options: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color=(120, 40, 200)).save(buffer, format=fmt, **options)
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
            (encode_image("JPEG", quality=90), 0, 0, "n01440764_1.JPEG"),
            (encode_image("PNG"), 1, 1, "adm_1.PNG"),
            (encode_image("PNG", size=(16, 16)), 1, 2, "biggan_1.png"),
        ]
        default_validation: list[Row] = [
            (encode_image("JPEG", quality=75), 0, 0, "n01440764_2.JPEG"),
            (encode_image("PNG"), 1, 4, "mj_1.png"),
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
