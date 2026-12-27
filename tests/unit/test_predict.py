"""Scoring new files with a saved probe, using a tiny random encoder."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from mdd.inference.image import PredictionError, predict_images
from tests.conftest import encode_image
from tests.unit.test_phase4 import tiny_clip


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    folder.mkdir()
    np.savez(
        folder / "probe.npz",
        coef=np.zeros(16),
        intercept=np.array(1.0),
        threshold=np.array(0.5),
        features=np.array("clip_vitl14"),
    )
    config = {"features": {"preprocess": {"crop_size": 32}, "seed": 0}}
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def test_folder_with_good_broken_and_large_files(run_dir: Path, tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.png").write_bytes(encode_image("PNG", (200, 200)))
    (images / "b.jpg").write_bytes(b"broken")
    (images / "c.JPG").write_bytes(encode_image("JPEG", (1400, 1200)))
    (images / "notes.txt").write_text("ignored")
    results, threshold = predict_images([images], run_dir, tmp_path, tiny_clip)

    assert [r.path.name for r in results] == ["a.png", "b.jpg", "c.JPG"]
    # Zero weights leave only the intercept, so the score is sigmoid(1).
    assert results[0].score == pytest.approx(0.7311, abs=1e-4)
    assert results[0].verdict == "AI-GENERATED" and not results[0].warnings
    assert results[1].score is None and results[1].verdict == "unreadable"
    assert "larger" in results[2].warnings[0]
    assert threshold == 0.5


def test_clear_errors(run_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(PredictionError, match="Not found"):
        predict_images([tmp_path / "missing.png"], run_dir, tmp_path, tiny_clip)
    with pytest.raises(PredictionError, match=r"probe\.npz"):
        predict_images([tmp_path], tmp_path, tmp_path, tiny_clip)
