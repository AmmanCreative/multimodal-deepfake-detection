"""Write each split's images to individual files for fast random access.

Training reads samples in random order, which is slow from Parquet shards. This
stage writes every non-excluded sample once, as its own file, applying the
fixed fake-compression alignment when it is enabled. Evaluation of the
unaligned originals reads the shards directly instead.
"""

import logging
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

from mdd.data.splits import EXCLUDED, TRAIN
from mdd.data.storage import group_by_storage, iter_parquet_images
from mdd.preprocessing.image import PriorQualitySampler, align_compression

logger = logging.getLogger(__name__)

INDEX_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("label", pa.string(), nullable=False),
        pa.field("generator", pa.string(), nullable=False),
        pa.field("generator_family", pa.string(), nullable=False),
        pa.field("path", pa.string(), nullable=False),
        pa.field("prior_quality", pa.int16(), nullable=True),
    ]
)


def file_name(sample_id: str, extension: str) -> str:
    return sample_id.replace("/", "__") + extension


def real_train_qualities(
    records: Sequence[dict[str, Any]], split_of: dict[str, str]
) -> list[float]:
    """Measured JPEG qualities of real images in the training split only."""
    return [
        r["jpeg_quality"]
        for r in records
        if r["label"] == "real"
        and r["jpeg_quality"] is not None
        and split_of.get(r["sample_id"]) == TRAIN
    ]


@dataclass(frozen=True)
class _Task:
    shard: Path
    wanted: dict[int, str]
    qualities: dict[str, int | None]
    output_dir: Path


def _write_shard(task: _Task) -> dict[str, str]:
    """Write one shard's wanted rows; returns {sample_id: file name}."""
    written: dict[str, str] = {}
    for row, data in iter_parquet_images(task.shard, set(task.wanted)):
        sample_id = task.wanted[row]
        quality = task.qualities[sample_id]
        if quality is not None:
            data, extension = align_compression(data, quality), ".jpg"
        else:
            extension = ".jpg" if data[:3] == b"\xff\xd8\xff" else ".png"
        path = task.output_dir / file_name(sample_id, extension)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        written[sample_id] = path.name
    return written


def materialise(
    records: list[dict[str, Any]],
    split_of: dict[str, str],
    data_root: Path,
    output_dir: Path,
    align: bool,
    seed: int,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Write the image files and return the index rows describing them."""
    used = [r for r in records if split_of[r["sample_id"]] != EXCLUDED]
    sampler = PriorQualitySampler(real_train_qualities(records, split_of)) if align else None
    qualities: dict[str, int | None] = {
        r["sample_id"]: (
            sampler.quality_for(seed, r["sample_id"])
            if sampler is not None and r["label"] == "fake"
            else None
        )
        for r in used
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        _Task(
            shard=data_root / storage_path,
            wanted=wanted,
            qualities={sid: qualities[sid] for sid in wanted.values()},
            output_dir=output_dir,
        )
        for storage_path, wanted in sorted(group_by_storage(used).items())
    ]
    names: dict[str, str] = {}
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for task, written in zip(tasks, pool.map(_write_shard, tasks), strict=True):
                logger.info("wrote %d files from %s", len(written), task.shard.name)
                names.update(written)
    else:
        for task in tasks:
            written = _write_shard(task)
            logger.info("wrote %d files from %s", len(written), task.shard.name)
            names.update(written)

    rows = []
    for record in sorted(used, key=lambda r: r["sample_id"]):
        sid = record["sample_id"]
        if sid not in names:
            raise FileNotFoundError(f"no file was written for {sid}")
        rows.append(
            {
                "sample_id": sid,
                "split": split_of[sid],
                "label": record["label"],
                "generator": record["generator"],
                "generator_family": record["generator_family"],
                "path": (output_dir / names[sid]).relative_to(data_root).as_posix(),
                "prior_quality": qualities[sid],
            }
        )
    return rows
