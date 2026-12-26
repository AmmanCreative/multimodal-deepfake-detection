"""End-to-end tests on small datasets with planted problems."""

import io
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from mdd.data.generators import load_catalogue
from mdd.data.ingest.tiny_genimage import ingest
from mdd.data.pipeline import (
    StageError,
    StagePaths,
    run_dedup,
    run_shortcut_audit,
    run_split,
    run_validation,
)
from mdd.data.schema import write_manifest
from mdd.data.settings import DataSettings
from mdd.utils.io import read_parquet_rows
from tests.conftest import Row, encode_image

SETTINGS = DataSettings.model_validate(
    {
        "split": {"val_fraction": 0.3},
        "audit": {"processed_samples_per_split": 10, "resize_candidates": [256]},
    }
)


def jpeg_copy(data: bytes, quality: int = 70) -> bytes:
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(data)) as image:
        image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def build(make: Callable[..., Path], train: list[Row], validation: list[Row]) -> StagePaths:
    dataset = make(train=train, validation=validation)
    data_root = dataset.parents[1]
    result = ingest(dataset, data_root, load_catalogue())
    paths = StagePaths(data_root, "tiny_genimage")
    write_manifest(result.records, paths.manifest)
    return paths


def many(start: int, count: int, label: int, generator: int, fmt: str = "PNG") -> list[Row]:
    return [
        (encode_image(fmt, size=(64, 64), seed=start + i), label, generator, f"{start + i}")
        for i in range(count)
    ]


@pytest.fixture
def leaky(make_tiny_genimage: Callable[..., Path]) -> StagePaths:
    """A dataset with every kind of duplicate the splitter must handle."""
    shared = encode_image("PNG", size=(64, 64), seed=900)
    test_image = encode_image("PNG", size=(64, 64), seed=901)
    train = [
        *many(0, 20, 0, 0, "JPEG"),
        *many(100, 20, 1, 1),
        (shared, 1, 2, "copy_a"),  # exact copy, same split
        (shared, 1, 2, "copy_b"),
        (jpeg_copy(test_image), 1, 2, "near_copy_of_test"),  # must not reach train
        (encode_image("PNG", size=(64, 64), seed=902), 1, 2, "fake_twin"),
        (jpeg_copy(encode_image("PNG", size=(64, 64), seed=902)), 0, 0, "real_twin"),
        (b"broken", 1, 1, "broken"),
    ]
    validation = [*many(200, 5, 0, 0, "JPEG"), *many(300, 5, 1, 4), (test_image, 1, 2, "t")]
    return build(make_tiny_genimage, train, validation)


def test_validation_flags_the_format_shortcut(leaky: StagePaths) -> None:
    report = run_validation(leaky, SETTINGS)
    assert report["passed"]
    shortcuts = {s["feature"]: s for s in report["shortcuts"]}
    # PNG is always fake. JPEG is not flagged: one fake JPEG makes it impure.
    pure = shortcuts["format"]["pure_values"]
    assert [(v["value"], v["label"]) for v in pure] == [("PNG", "fake")]
    assert leaky.validation.with_suffix(".md").read_text().count("| ") > 5


def test_dedup_finds_planted_duplicates(leaky: StagePaths) -> None:
    summary = run_dedup(leaky, SETTINGS, workers=1)
    assert summary["exact_duplicate_sets"] == 1
    assert summary["groups_spanning_labels"] == 1
    assert summary["groups_spanning_source_splits"] == 1
    assert summary["unhashable"] == 1


def test_split_removes_every_planted_leak(leaky: StagePaths) -> None:
    run_dedup(leaky, SETTINGS, workers=1)
    summary = run_split(leaky, SETTINGS, seed=42)

    rows = read_parquet_rows(leaky.splits)
    reasons = {r["exclusion_reason"] for r in rows if r["exclusion_reason"]}
    assert reasons == {
        "decode_failed",
        "cross_label_duplicate",
        "duplicate_of_test",
        "exact_duplicate",
    }
    assert summary["counts"]["test"] == 11  # the published test set is kept whole
    assert summary["counts"]["val"] > 0 and summary["problems"] == []


def test_split_is_reproducible_and_seed_dependent(leaky: StagePaths) -> None:
    run_dedup(leaky, SETTINGS, workers=1)
    first = (run_split(leaky, SETTINGS, seed=1), read_parquet_rows(leaky.splits))
    second = (run_split(leaky, SETTINGS, seed=1), read_parquet_rows(leaky.splits))
    other = read_parquet_rows(leaky.splits) if run_split(leaky, SETTINGS, seed=2) else []
    assert first == second
    assert other != first[1]


def test_audit_detects_the_shortcut_and_runs_after_preprocessing(
    make_tiny_genimage: Callable[..., Path],
) -> None:
    paths = build(
        make_tiny_genimage,
        [*many(0, 30, 0, 0, "JPEG"), *many(100, 30, 1, 1)],
        [*many(200, 10, 0, 0, "JPEG"), *many(300, 10, 1, 1)],
    )
    run_dedup(paths, SETTINGS, workers=1)
    run_split(paths, SETTINGS, seed=0)
    report = run_shortcut_audit(paths, SETTINGS, seed=0)

    assert report["raw_files"]["test"]["auc"] == 1.0  # format alone gives it away
    assert report["raw_files"]["test"]["single_feature_separability"]["is_png"] == 1.0
    processed = report["after_preprocessing"]
    assert processed["train_samples"] == 10 and processed["test"]["samples"] == 10
    resized = report["after_preprocessing_aligned_resize256"]
    assert resized["resize_shorter_side"] == 256
    assert set(resized["per_generator_file_size_separability"]) == {"ADM"}


def test_stages_refuse_to_run_out_of_order(make_tiny_genimage: Callable[..., Path]) -> None:
    paths = StagePaths(make_tiny_genimage().parents[1], "tiny_genimage")
    with pytest.raises(StageError, match="mdd ingest"):
        run_validation(paths, SETTINGS)
    write_manifest(
        ingest(
            paths.data_root / "raw" / "tiny_genimage", paths.data_root, load_catalogue()
        ).records,
        paths.manifest,
    )
    with pytest.raises(StageError, match="mdd dedup"):
        run_split(paths, SETTINGS, seed=0)
