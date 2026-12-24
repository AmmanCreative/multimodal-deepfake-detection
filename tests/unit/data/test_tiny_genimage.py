import json
from collections.abc import Callable
from pathlib import Path

import pytest

from mdd.data.generators import load_catalogue
from mdd.data.ingest.report import IngestResult, summarise
from mdd.data.ingest.tiny_genimage import IngestError, ingest
from tests.conftest import encode_image


def run(dataset: Path, **kwargs: int) -> IngestResult:
    return ingest(dataset, dataset.parents[1], load_catalogue(), **kwargs)


def test_clean_dataset(make_tiny_genimage: Callable[..., Path]) -> None:
    result = run(make_tiny_genimage())
    records = result.records

    assert len(records) == 5
    assert not result.rejections
    real = next(r for r in records if r.label == "real")
    assert (real.generator, real.generator_family, real.format) == ("none", "none", "JPEG")
    assert real.jpeg_quality == pytest.approx(90, abs=1.5)
    assert real.storage_path == "raw/tiny_genimage/data/train-00000-of-00001.parquet"
    assert {r.generator for r in records if r.label == "fake"} == {"ADM", "BigGAN", "Midjourney"}
    assert result.empty_generators == ["SD14"]


def test_bad_rows_are_rejected_and_reported(make_tiny_genimage: Callable[..., Path]) -> None:
    dataset = make_tiny_genimage(
        train=[
            (encode_image("PNG"), 1, 1, "ok.png"),
            (encode_image("PNG"), 0, 1, "real_label_fake_generator.png"),
            (encode_image("PNG"), 1, 99, "unknown_code.png"),
            (b"not an image", 1, 2, "broken.png"),
        ]
    )
    result = run(dataset)
    summary = summarise(result)

    assert summary["rows_read"] == 6
    assert summary["rejected"] == 2
    assert summary["decode_failures"] == 1  # unreadable files stay in, marked as failed
    assert "conflicts" in summary["rejection_examples"][0]["reason"]
    json.dumps(summary)  # must be serialisable as written to disk


def test_parallel_and_serial_runs_agree(make_tiny_genimage: Callable[..., Path]) -> None:
    dataset = make_tiny_genimage()
    serial = run(dataset, workers=1).records
    parallel = run(dataset, workers=2).records
    assert serial == parallel


def test_limit_per_shard(make_tiny_genimage: Callable[..., Path]) -> None:
    result = run(make_tiny_genimage(), limit_per_shard=1)
    assert result.rows_read == 2


@pytest.mark.parametrize("revision", [None, "main"], ids=["missing", "not-a-hash"])
def test_revision_must_be_pinned(
    make_tiny_genimage: Callable[..., Path], revision: str | None
) -> None:
    with pytest.raises(IngestError, match=r"revision|commit"):
        run(make_tiny_genimage(revision=revision))


def test_missing_split_stops_ingestion(make_tiny_genimage: Callable[..., Path]) -> None:
    dataset = make_tiny_genimage()
    (dataset / "data" / "validation-00000-of-00001.parquet").unlink()
    with pytest.raises(IngestError, match="validation"):
        run(dataset)
