"""Group exact and near-duplicate samples, so a group never spans two splits."""

import logging
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from mdd.data.hashing import near_duplicate_pairs, phash_bytes
from mdd.data.storage import group_by_storage, iter_parquet_images

logger = logging.getLogger(__name__)

HASH_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("phash", pa.uint64(), nullable=True),
    ]
)
GROUP_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("dup_group", pa.string(), nullable=False),
        pa.field("group_size", pa.int32(), nullable=False),
        pa.field("exact_copies", pa.int32(), nullable=False),
    ]
)
MAX_EXAMPLES = 10


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[max(root_a, root_b)] = min(root_a, root_b)


def _hash_file(task: tuple[Path, dict[int, str]]) -> list[tuple[str, int | None]]:
    path, wanted = task
    return [
        (wanted[row], phash_bytes(data)) for row, data in iter_parquet_images(path, set(wanted))
    ]


def compute_hashes(
    records: list[dict[str, Any]], data_root: Path, workers: int = 1
) -> dict[str, int | None]:
    """Perceptual hash for every record; None where the image cannot be decoded."""
    tasks = [(data_root / path, rows) for path, rows in sorted(group_by_storage(records).items())]
    results: dict[str, int | None] = {}
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for task, hashes in zip(tasks, pool.map(_hash_file, tasks), strict=True):
                logger.info("hashed %s", task[0].name)
                results.update(hashes)
    else:
        for task in tasks:
            results.update(_hash_file(task))
            logger.info("hashed %s", task[0].name)
    return results


@dataclass
class DedupResult:
    groups: list[dict[str, Any]]
    summary: dict[str, Any]


def find_duplicates(
    records: list[dict[str, Any]],
    hashes: dict[str, int | None],
    max_distance: int,
    warn_group_size: int,
) -> DedupResult:
    """Join samples that are byte-identical or perceptually near-identical."""
    records = sorted(records, key=lambda r: r["sample_id"])
    index = {r["sample_id"]: i for i, r in enumerate(records)}
    union = _UnionFind(len(records))

    by_sha: dict[str, list[int]] = defaultdict(list)
    for i, record in enumerate(records):
        by_sha[record["sha256"]].append(i)
    for members in by_sha.values():
        for other in members[1:]:
            union.union(members[0], other)

    hashed = [(index[sid], h) for sid, h in hashes.items() if h is not None and sid in index]
    positions = [position for position, _ in hashed]
    values = np.array([h for _, h in hashed], dtype=np.uint64)
    near_pairs = near_duplicate_pairs(values, max_distance)
    for a, b in near_pairs:
        union.union(positions[a], positions[b])

    members_of: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        members_of[union.find(i)].append(i)

    rows = []
    for root, members in members_of.items():
        group_id = records[root]["sample_id"]  # root is the smallest index in the group
        for i in members:
            rows.append(
                {
                    "sample_id": records[i]["sample_id"],
                    "dup_group": group_id,
                    "group_size": len(members),
                    "exact_copies": len(by_sha[records[i]["sha256"]]) - 1,
                }
            )
    rows.sort(key=lambda r: r["sample_id"])

    multi = [m for m in members_of.values() if len(m) > 1]

    def describe(members: list[int]) -> dict[str, Any]:
        group = [records[i] for i in members]
        return {
            "size": len(group),
            "labels": dict(Counter(r["label"] for r in group)),
            "generators": dict(Counter(r["generator"] for r in group)),
            "source_splits": dict(Counter(r["source_split"] for r in group)),
            "members": [r["sample_id"] for r in group[:MAX_EXAMPLES]],
        }

    cross_label = [m for m in multi if len({records[i]["label"] for i in m}) > 1]
    cross_split = [m for m in multi if len({records[i]["source_split"] for i in m}) > 1]
    largest = sorted(multi, key=len, reverse=True)
    if largest and len(largest[0]) >= warn_group_size:
        logger.warning(
            "largest duplicate group has %d samples; check phash_max_distance", len(largest[0])
        )

    summary = {
        "samples": len(records),
        "unhashable": sum(h is None for h in hashes.values()),
        "phash_max_distance": max_distance,
        "exact_duplicate_sets": sum(len(m) > 1 for m in by_sha.values()),
        "samples_with_exact_copy": sum(len(m) for m in by_sha.values() if len(m) > 1),
        "near_duplicate_pairs": len(near_pairs),
        "duplicate_groups": len(multi),
        "samples_in_groups": sum(len(m) for m in multi),
        "group_size_counts": {str(k): v for k, v in sorted(Counter(map(len, multi)).items())},
        "groups_spanning_labels": len(cross_label),
        "groups_spanning_source_splits": len(cross_split),
        "examples_spanning_labels": [describe(m) for m in cross_label[:MAX_EXAMPLES]],
        "examples_spanning_source_splits": [describe(m) for m in cross_split[:MAX_EXAMPLES]],
        "largest_groups": [describe(m) for m in largest[:MAX_EXAMPLES]],
    }
    return DedupResult(groups=rows, summary=summary)
