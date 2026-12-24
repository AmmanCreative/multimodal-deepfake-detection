from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mdd.data.schema import MediaRecord, read_manifest, write_manifest


def record(**changes: Any) -> MediaRecord:
    fields: dict[str, Any] = {
        "sample_id": "demo/0",
        "dataset": "demo",
        "dataset_revision": "v1",
        "source_split": "train",
        "modality": "image",
        "storage_path": "raw/demo/train.parquet",
        "storage_row": 0,
        "label": "fake",
        "manipulation": "fully_synthetic",
        "generator": "ADM",
        "generator_family": "pixel_diffusion",
        "sha256": "a" * 64,
        "file_size_bytes": 10,
        "decode_ok": True,
        "format": "PNG",
        "width": 8,
        "height": 8,
    }
    fields.update(changes)
    return MediaRecord.model_validate(fields)


def test_valid_record() -> None:
    assert record().label == "fake"


@pytest.mark.parametrize(
    "changes",
    [
        {"label": "real"},  # real but has a generator
        {"generator": "none", "generator_family": "none"},  # fake without a generator
        {"manipulation": "none"},
        {"decode_ok": False},  # failure without a reason
        {"decode_error": "broken"},  # reason without a failure
        {"width": None},
        {"jpeg_quality": 90.0},  # quality on a PNG
        {"sample_rate": 16000},  # audio field on an image
        {"sha256": "XYZ"},
        {"unexpected": 1},
    ],
)
def test_inconsistent_records_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        record(**changes)


def test_manifest_round_trip_keeps_types_and_nulls(tmp_path: Path) -> None:
    path = tmp_path / "manifest.parquet"
    rows = [
        record(),
        record(
            sample_id="demo/1",
            decode_ok=False,
            decode_error="broken",
            format=None,
            width=None,
            height=None,
        ),
    ]
    assert write_manifest(rows, path) == 2
    table = read_manifest(path)
    assert table.column("width").to_pylist() == [8, None]
    assert not path.with_suffix(".tmp").exists()


def test_duplicate_sample_ids_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unique"):
        write_manifest([record(), record()], tmp_path / "manifest.parquet")
