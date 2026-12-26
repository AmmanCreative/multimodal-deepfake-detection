"""The data stages after ingestion: validate, deduplicate, split and audit.

Each stage reads the previous stage's files and writes its own, so DVC can
rerun only what changed. Paths for a dataset are fixed by ``StagePaths``.
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mdd.data.dedup import GROUP_SCHEMA, HASH_SCHEMA, compute_hashes, find_duplicates
from mdd.data.schema import read_manifest
from mdd.data.settings import DataSettings
from mdd.data.splits import (
    SPLIT_SCHEMA,
    TEST,
    TRAIN,
    VAL,
    assign_splits,
    check_no_leakage,
    summarise_splits,
)
from mdd.data.storage import read_samples
from mdd.data.validate import to_markdown, validate_manifest
from mdd.errors import MDDError
from mdd.evaluation.shortcuts import PROCESSED_FEATURES, RAW_FEATURES, raw_features, run_audit
from mdd.preprocessing.image import preprocess, sample_rng
from mdd.utils.io import read_parquet_rows, write_json, write_parquet, write_text

logger = logging.getLogger(__name__)


class StageError(MDDError):
    """A stage found a problem that must be fixed before the next stage."""


@dataclass(frozen=True)
class StagePaths:
    data_root: Path
    dataset: str

    def _file(self, folder: str, suffix: str) -> Path:
        return self.data_root / "processed" / folder / f"{self.dataset}{suffix}"

    @property
    def manifest(self) -> Path:
        return self._file("manifests", ".parquet")

    @property
    def validation(self) -> Path:
        return self._file("validation", ".json")

    @property
    def hashes(self) -> Path:
        return self._file("dedup", ".hashes.parquet")

    @property
    def groups(self) -> Path:
        return self._file("dedup", ".groups.parquet")

    @property
    def dedup_report(self) -> Path:
        return self._file("dedup", ".report.json")

    @property
    def splits(self) -> Path:
        return self._file("splits", ".parquet")

    @property
    def split_report(self) -> Path:
        return self._file("splits", ".report.json")

    @property
    def audit(self) -> Path:
        return self._file("audit", ".shortcuts.json")


def _records(paths: StagePaths) -> list[dict[str, Any]]:
    if not paths.manifest.exists():
        raise StageError(f"No manifest at {paths.manifest}; run 'mdd ingest' first")
    rows: list[dict[str, Any]] = read_manifest(paths.manifest).to_pylist()
    return rows


def run_validation(paths: StagePaths, settings: DataSettings) -> dict[str, Any]:
    report = validate_manifest(_records(paths), settings.validation)
    write_json(report, paths.validation)
    write_text(to_markdown(report, paths.dataset), paths.validation.with_suffix(".md"))
    return report


def run_dedup(paths: StagePaths, settings: DataSettings, workers: int) -> dict[str, Any]:
    records = _records(paths)
    hashes = compute_hashes(records, paths.data_root, workers)
    write_parquet(
        [{"sample_id": sid, "phash": h} for sid, h in sorted(hashes.items())],
        HASH_SCHEMA,
        paths.hashes,
    )
    result = find_duplicates(
        records, hashes, settings.dedup.phash_max_distance, settings.dedup.warn_group_size
    )
    write_parquet(result.groups, GROUP_SCHEMA, paths.groups)
    write_json(result.summary, paths.dedup_report)
    return result.summary


def run_split(paths: StagePaths, settings: DataSettings, seed: int) -> dict[str, Any]:
    records = _records(paths)
    if not paths.groups.exists():
        raise StageError(f"No duplicate groups at {paths.groups}; run 'mdd dedup' first")
    groups = {r["sample_id"]: r["dup_group"] for r in read_parquet_rows(paths.groups, GROUP_SCHEMA)}
    missing = [r["sample_id"] for r in records if r["sample_id"] not in groups]
    if missing:
        raise StageError(f"{len(missing)} samples have no duplicate group; rerun 'mdd dedup'")

    assignments = assign_splits(records, groups, settings.split, seed)
    problems = check_no_leakage(assignments, records)
    summary = {"seed": seed, **summarise_splits(assignments, records), "problems": problems}
    write_json(summary, paths.split_report)
    if problems:
        raise StageError("Leakage check failed: " + "; ".join(problems))
    write_parquet(assignments, SPLIT_SCHEMA, paths.splits)
    return summary


def _labels(rows: list[dict[str, Any]]) -> np.ndarray[Any, np.dtype[np.int_]]:
    return np.array([int(r["label"] == "fake") for r in rows], dtype=np.int_)


def _processed_features(
    rows: list[dict[str, Any]], paths: StagePaths, settings: DataSettings, seed: int
) -> np.ndarray[Any, np.dtype[np.float64]]:
    by_id: dict[str, list[float]] = {}
    for count, (sample_id, data) in enumerate(read_samples(rows, paths.data_root), start=1):
        processed = preprocess(data, settings.preprocess, sample_rng(seed, sample_id), train=False)
        by_id[sample_id] = [math.log(len(processed.jpeg_bytes)), float(processed.quality)]
        if count % 500 == 0:
            logger.info("preprocessed %d of %d", count, len(rows))
    return np.array([by_id[r["sample_id"]] for r in rows], dtype=np.float64)


def run_shortcut_audit(paths: StagePaths, settings: DataSettings, seed: int) -> dict[str, Any]:
    """Score file-property classifiers before and after the shared preprocessing."""
    records = {r["sample_id"]: r for r in _records(paths)}
    if not paths.splits.exists():
        raise StageError(f"No splits at {paths.splits}; run 'mdd split' first")
    split_of = {r["sample_id"]: r["split"] for r in read_parquet_rows(paths.splits, SPLIT_SCHEMA)}
    by_split = {
        name: sorted(
            (records[sid] for sid, split in split_of.items() if split == name),
            key=lambda r: r["sample_id"],
        )
        for name in (TRAIN, VAL, TEST)
    }

    def matrix(rows: list[dict[str, Any]]) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.array([raw_features(r) for r in rows], dtype=np.float64)

    raw = run_audit(
        (matrix(by_split[TRAIN]), _labels(by_split[TRAIN])),
        {name: (matrix(by_split[name]), _labels(by_split[name])) for name in (VAL, TEST)},
        RAW_FEATURES,
        seed,
    )

    rng = np.random.default_rng(seed)
    limit = settings.audit.processed_samples_per_split

    def sample(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(rows) <= limit:
            return rows
        chosen = sorted(rng.choice(len(rows), size=limit, replace=False).tolist())
        return [rows[i] for i in chosen]

    train_rows, test_rows = sample(by_split[TRAIN]), sample(by_split[TEST])
    processed = run_audit(
        (_processed_features(train_rows, paths, settings, seed), _labels(train_rows)),
        {TEST: (_processed_features(test_rows, paths, settings, seed), _labels(test_rows))},
        PROCESSED_FEATURES,
        seed,
    )
    report = {
        "seed": seed,
        "note": (
            "Classifiers see file properties only, never pixels. AUC near 0.5 means no "
            "shortcut; near 1.0 means the label can be read from the file alone."
        ),
        "raw_files": raw,
        "after_preprocessing": processed,
        "preprocess": settings.preprocess.model_dump(),
    }
    write_json(report, paths.audit)
    return report
