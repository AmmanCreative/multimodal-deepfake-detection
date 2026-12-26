"""Read media bytes back from where the manifest says they are stored."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

_BATCH_ROWS = 256


def iter_parquet_images(path: Path, rows: set[int] | None = None) -> Iterator[tuple[int, bytes]]:
    """Yield (row number, image bytes) from a Hugging Face image shard.

    With ``rows`` given, only those rows are returned. Reading stays in small
    batches so memory use does not grow with the shard size.
    """
    row_index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=_BATCH_ROWS, columns=["image"]):
        for value in batch.column("image").to_pylist():
            if rows is None or row_index in rows:
                yield row_index, value["bytes"]
            row_index += 1


def group_by_storage(records: Iterable[dict[str, Any]]) -> dict[str, dict[int, str]]:
    """Map each stored file to {row: sample_id}, so each file is opened once."""
    grouped: dict[str, dict[int, str]] = defaultdict(dict)
    for record in records:
        if record["storage_row"] is None:
            raise ValueError(f"{record['sample_id']} has no storage_row; not a Parquet sample")
        grouped[record["storage_path"]][record["storage_row"]] = record["sample_id"]
    return dict(grouped)


def read_samples(records: Iterable[dict[str, Any]], data_root: Path) -> Iterator[tuple[str, bytes]]:
    """Yield (sample_id, bytes) for the given manifest records."""
    for storage_path, wanted in sorted(group_by_storage(records).items()):
        for row, data in iter_parquet_images(data_root / storage_path, set(wanted)):
            yield wanted[row], data
