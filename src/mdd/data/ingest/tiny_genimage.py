"""Ingest Tiny GenImage, stored as Hugging Face Parquet shards.

Each shard row holds the encoded image plus integer ``label`` and ``generator``
codes. The code-to-name mapping is read from the shard's own Hugging Face
metadata rather than hard-coded, because code numbers differ between versions.
"""

import hashlib
import json
import logging
import multiprocessing
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from pydantic import ValidationError

from mdd.data.generators import GeneratorCatalogue
from mdd.data.ingest.report import IngestResult, Rejection
from mdd.data.media import inspect_image
from mdd.data.schema import NO_GENERATOR, Label, Manipulation, MediaRecord, Modality
from mdd.errors import MDDError

DATASET_ID = "tiny_genimage"
SPLITS = ("train", "validation")
REVISION_FILE = f"{DATASET_ID}.revision"
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_BATCH_ROWS = 256

logger = logging.getLogger(__name__)


class IngestError(MDDError):
    """The downloaded files are missing or not in the expected layout."""


@dataclass(frozen=True)
class ShardTask:
    path: Path
    relative_path: str
    split: str
    revision: str
    label_names: tuple[str, ...]
    generator_names: tuple[str, ...]
    families: dict[str, str]
    limit: int | None


def read_revision(raw_root: Path) -> str:
    """Read the pinned dataset commit saved next to the download."""
    path = raw_root / REVISION_FILE
    try:
        revision = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise IngestError(
            f"Missing {path}. Save the Hugging Face commit you downloaded, for example:\n"
            '  uvx --from huggingface_hub python -c "from huggingface_hub import HfApi; '
            f"print(HfApi().dataset_info('TheKernel01/Tiny-GenImage').sha)\" > {path}"
        ) from exc
    if not _REVISION.match(revision):
        raise IngestError(f"{path} should hold a 40-character commit hash, not {revision!r}")
    return revision


def class_names(schema_metadata: dict[bytes, bytes] | None, column: str) -> tuple[str, ...]:
    """Read ClassLabel names for a column from Hugging Face Parquet metadata."""
    try:
        info = json.loads((schema_metadata or {})[b"huggingface"])
        names = info["info"]["features"][column]["names"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise IngestError(f"No class names for column {column!r} in the Parquet metadata") from exc
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise IngestError(f"Class names for {column!r} are not a list of strings")
    return tuple(names)


def find_shards(dataset_dir: Path) -> dict[str, list[Path]]:
    shards = {split: sorted(dataset_dir.glob(f"data/{split}-*.parquet")) for split in SPLITS}
    missing = [split for split, paths in shards.items() if not paths]
    if missing:
        raise IngestError(f"No Parquet shards for {missing} under {dataset_dir / 'data'}")
    return shards


def _label_from_name(name: str) -> Label:
    try:
        return Label(name.strip().lower())
    except ValueError as exc:
        raise IngestError(f"Label class {name!r} is neither 'real' nor 'fake'") from exc


def _build_record(task: ShardTask, row_index: int, row: dict[str, Any]) -> MediaRecord:
    label = _label_from_name(task.label_names[row["label"]])
    generator_name = task.generator_names[row["generator"]]
    is_real_generator = generator_name.strip().lower() == "real"
    if (label is Label.REAL) != is_real_generator:
        raise ValueError(f"label {label.value!r} conflicts with generator {generator_name!r}")

    image = row["image"]
    data: bytes = image["bytes"]
    info = inspect_image(data)
    generator = NO_GENERATOR if is_real_generator else generator_name
    return MediaRecord(
        sample_id=f"{DATASET_ID}/{Path(task.relative_path).stem}/{row_index}",
        dataset=DATASET_ID,
        dataset_revision=task.revision,
        source_split=task.split,
        modality=Modality.IMAGE,
        original_name=image.get("path"),
        storage_path=task.relative_path,
        storage_row=row_index,
        label=label,
        manipulation=Manipulation.NONE if label is Label.REAL else Manipulation.FULLY_SYNTHETIC,
        generator=generator,
        generator_family=NO_GENERATOR if label is Label.REAL else task.families[generator_name],
        sha256=hashlib.sha256(data).hexdigest(),
        file_size_bytes=len(data),
        decode_ok=info.ok,
        decode_error=info.error,
        format=info.format,
        width=info.width,
        height=info.height,
        color_mode=info.color_mode,
        jpeg_quality=info.jpeg_quality,
    )


def process_shard(task: ShardTask) -> tuple[list[MediaRecord], list[Rejection], int]:
    """Read one shard in batches. Bad rows are rejected, not fatal."""
    records: list[MediaRecord] = []
    rejections: list[Rejection] = []
    row_index = 0
    shard = pq.ParquetFile(task.path)
    for batch in shard.iter_batches(
        batch_size=_BATCH_ROWS, columns=["image", "label", "generator"]
    ):
        for row in batch.to_pylist():
            if task.limit is not None and row_index >= task.limit:
                return records, rejections, row_index
            try:
                records.append(_build_record(task, row_index, row))
            except (ValidationError, ValueError, IndexError, KeyError, TypeError) as exc:
                reason = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
                rejections.append(Rejection(f"{task.relative_path}#{row_index}", reason))
            row_index += 1
    return records, rejections, row_index


def ingest(
    dataset_dir: Path,
    data_root: Path,
    catalogue: GeneratorCatalogue,
    workers: int = 1,
    limit_per_shard: int | None = None,
) -> IngestResult:
    """Build manifest records for every row of every shard.

    ``dataset_dir`` holds the downloaded repository. ``data_root`` is the folder
    that stored paths are relative to, so the data folder can be moved.
    """
    revision = read_revision(dataset_dir.parent)
    shards = find_shards(dataset_dir)

    first = pq.read_schema(shards["train"][0])
    label_names = class_names(first.metadata, "label")
    generator_names = class_names(first.metadata, "generator")
    families = {name: catalogue.family_of(name) for name in generator_names}
    unknown = [n for n, f in families.items() if f == "unknown" and n.lower() != "real"]
    if unknown:
        logger.warning("generators missing from configs/generators.yaml: %s", unknown)

    tasks = []
    for split, paths in shards.items():
        for path in paths:
            if pq.read_schema(path).metadata != first.metadata:
                raise IngestError(f"{path.name} has different class names from the other shards")
            tasks.append(
                ShardTask(
                    path=path,
                    relative_path=path.relative_to(data_root).as_posix(),
                    split=split,
                    revision=revision,
                    label_names=label_names,
                    generator_names=generator_names,
                    families=families,
                    limit=limit_per_shard,
                )
            )

    records: list[MediaRecord] = []
    rejections: list[Rejection] = []
    rows_read = 0
    if workers > 1:
        # "spawn" starts clean worker processes, avoiding problems with copied state.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            outputs = pool.map(process_shard, tasks)
            for task, (shard_records, shard_rejections, shard_rows) in zip(
                tasks, outputs, strict=True
            ):
                logger.info("read %s (%d rows)", task.path.name, shard_rows)
                records += shard_records
                rejections += shard_rejections
                rows_read += shard_rows
    else:
        for task in tasks:
            shard_records, shard_rejections, shard_rows = process_shard(task)
            logger.info("read %s (%d rows)", task.path.name, shard_rows)
            records += shard_records
            rejections += shard_rejections
            rows_read += shard_rows

    used = Counter(r.generator for r in records)
    empty = [name for name in generator_names if name.lower() != "real" and used[name] == 0]
    return IngestResult(
        dataset=DATASET_ID,
        revision=revision,
        records=records,
        rejections=rejections,
        rows_read=rows_read,
        empty_generators=empty,
    )
