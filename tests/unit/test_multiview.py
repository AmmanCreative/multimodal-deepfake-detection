"""The v2 image detector end to end, with small OpenFake-style files."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mdd.data.settings import PreprocessSettings  # noqa: E402
from mdd.inference.image import predict_images  # noqa: E402
from mdd.models import multiview  # noqa: E402
from tests.conftest import encode_image  # noqa: E402
from tests.unit.test_training import prepared  # noqa: E402, F401


def small_clip(_: str) -> torch.nn.Module:
    torch.manual_seed(0)
    config = transformers.CLIPVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=224,
        patch_size=56,
        projection_dim=8,
    )
    return transformers.CLIPVisionModelWithProjection(config)


def write_openfake(path: Path, start: int, count: int, extra: list[bytes] | None = None) -> None:
    rows = [
        {
            "image": {"bytes": encode_image("JPEG", (260, 240), seed=start + i), "path": None},
            "label": "fake" if i % 2 else "real",
            "model": "gpt-image-1" if i % 2 else "pexels",
        }
        for i in range(count)
    ]
    for data in extra or []:
        rows.append({"image": {"bytes": data, "path": None}, "label": "real", "model": "laion"})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=20)


def test_extract_train_and_predict(
    prepared,  # type: ignore[no-untyped-def]  # noqa: F811
    tmp_path: Path,
) -> None:
    openfake = tmp_path / "openfake"
    leaked = encode_image("JPEG", (260, 240), seed=5000)  # also the first test image
    write_openfake(openfake / "core" / "validation-0.parquet", 1000, 60, [leaked, b"broken"])
    write_openfake(openfake / "core" / "test-0.parquet", 5000, 70)
    supplement = openfake / "supplement/civitai/2026-11/supplement_civitai-0.parquet"
    supplement.parent.mkdir(parents=True)
    names = ["ChatGPT Images", "Google's Nano Banana", "Krea 2 Turbo"]
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "image": {
                        "bytes": encode_image("JPEG", (240, 240), seed=9000 + i),
                        "path": None,
                    },
                    "label": "fake",
                    "model": names[i % 3],
                    "nsfw_score": 0.9 if i < 3 else 0.0,
                }
                for i in range(90)
            ]
        ),
        supplement,
    )
    old = tmp_path / "old"
    old.mkdir()
    np.savez(
        old / "probe.npz",
        coef=np.ones(8),
        intercept=np.array(0.0),
        threshold=np.array(0.5),
        features=np.array("clip_vitl14"),
    )

    sources = multiview.find_sources(openfake, prepared, seed=0, limit=100)
    assert {s.role for s in sources} == {"train", "openfake_test", "tiny_test"}
    legacy = PreprocessSettings()
    files = multiview.extract_all(sources, prepared.data_root, 0, 100, legacy, 0, small_clip)
    with np.load(files[0]) as cached:
        assert len(cached["id"]) == 61  # the broken file is skipped
        assert cached["clean"].shape == (61, 2, 8)

    extra = next(f for f in files if "civitai" in f.name)
    with np.load(extra) as cached:
        # Krea and the images with a high NSFW score are left out.
        assert set(cached["generator"].tolist()) == set(names[:2])
        assert len(cached["id"]) == 58

    run_dir, results = multiview.train_detector(files, old, tmp_path / "runs", 0, tmp_path, 20)
    assert results["samples"]["near_copies_removed"] >= 1
    assert set(results["tests"]) == {"openfake_test", "tiny_test"}
    assert results["tests"]["openfake_test"]["generators"]["gpt-image-1"]["in_training"]
    assert "| openfake_test | old |" in (run_dir / "results.md").read_text()

    # The saved detector gives a new file the same score as during evaluation.
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(leaked)
    predictions, _ = predict_images([photo], run_dir, tmp_path, small_clip)
    tagged = tmp_path / "tagged.jpg"
    tagged.write_bytes(leaked + b"..digitalsourcetype/trainedAlgorithmicMedia")
    marked, _ = predict_images([tagged], run_dir, tmp_path, small_clip)
    assert marked[0].verdict == "AI-GENERATED" and "metadata" in marked[0].warnings[0]
    with np.load(files[1]) as cached:
        row = cached["id"].tolist().index("test-0/0")
        stored = cached["clean"][row : row + 1].astype(np.float32)
    detector = multiview.MultiViewDetector(run_dir / "detector.npz")
    assert predictions[0].score == pytest.approx(float(detector.score(stored)[0]), abs=0.01)


@pytest.mark.parametrize("workers", [1, 3, 8])
def test_workers_read_each_row_once(tmp_path: Path, workers: int) -> None:
    shard = tmp_path / "core" / "test-0.parquet"
    write_openfake(shard, 0, 70)
    ids = [item[0] for w in range(workers) for item in multiview._iter_shard(shard, w, workers)]
    assert sorted(ids) == sorted(f"test-0/{i}" for i in range(70))


def test_missing_files_give_a_clear_error(
    prepared,  # type: ignore[no-untyped-def]  # noqa: F811
    tmp_path: Path,
) -> None:
    from mdd.data.pipeline import StageError

    with pytest.raises(StageError, match="No OpenFake files"):
        multiview.find_sources(tmp_path, prepared, 0, 10)
