"""FaceForensics++ preparation, per-video results and prediction, on tiny videos."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mdd.data.ingest import faceforensics as ff
from mdd.data.pipeline import StageError, StagePaths
from mdd.evaluation.video import evaluate_videos, video_scores
from mdd.preprocessing import face
from mdd.utils.io import read_parquet_rows


def centre_face(_frame: face.Frame) -> list[face.Box]:
    return [(40.0, 30.0, 40.0, 50.0)]


def write_video(path: Path, seed: int, frames: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, (128, 96))
    base = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    image = cv2.resize(base, (128, 96), interpolation=cv2.INTER_CUBIC)
    for i in range(frames):
        writer.write(np.roll(image, i, axis=1))
    writer.release()


@pytest.fixture
def ff_root(tmp_path: Path) -> Path:
    root = tmp_path / "ff"
    splits = {"train": 4, "val": 2, "test": 2}
    number = 0
    (root / "splits").mkdir(parents=True)
    for split, count in splits.items():
        pairs = []
        for _ in range(count):
            pairs.append([f"{number:03}", f"{number + 1:03}"])
            number += 2
        (root / "splits" / f"{split}.json").write_text(json.dumps(pairs))
        for a, b in pairs:
            for video in (a, b):
                target = root / "original_sequences/youtube/c23/videos" / f"{video}.mp4"
                write_video(target, int(video))
            for method in (*ff.METHODS, ff.UNSEEN_METHOD):
                folder = root / "manipulated_sequences" / method / "c23/videos"
                write_video(folder / f"{a}_{b}.mp4", 100 + int(a))
                write_video(folder / f"{b}_{a}.mp4", 100 + int(b))
    return root


def test_plan_uses_official_splits(ff_root: Path) -> None:
    videos = ff.plan_videos(ff_root, seed=0, frames=4, train_fakes=3)
    per_split: dict[str, set[str]] = {}
    for v in videos:
        per_split.setdefault(v.split, set()).update(v.video_id.split("/")[1].split("_"))
    assert not per_split["train"] & per_split["test"]
    assert not per_split["train"] & per_split["val"]
    assert {v.split for v in videos if v.method == ff.UNSEEN_METHOD} == {"test"}
    assert sum(v.split == "train" and v.method == "FaceSwap" for v in videos) == 3


def test_missing_video_is_reported(ff_root: Path) -> None:
    next((ff_root / "manipulated_sequences/FaceSwap/c23/videos").glob("*.mp4")).unlink()
    with pytest.raises(StageError, match="1 videos are missing"):
        ff.plan_videos(ff_root, seed=0, frames=4, train_fakes=100)


def test_prepare_train_evaluate_and_predict(
    ff_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from mdd.data.settings import DataSettings
    from mdd.evaluation.evaluate import evaluate_run
    from mdd.inference import video as inference
    from mdd.training.config import TrainConfig
    from mdd.training.run import train_run

    monkeypatch.setattr(face, "yunet", lambda: centre_face)
    monkeypatch.setattr(inference, "yunet", lambda: centre_face)
    broken = ff_root / "original_sequences/youtube/c23/videos/000.mp4"
    broken.write_bytes(b"not a video")
    paths = StagePaths(tmp_path / "data", ff.DATASET_ID)
    report = ff.prepare_faces(ff_root, paths, 0, frames=4, train_fakes=3, workers=1)
    assert [name for name, _ in report["undecodable"]] == ["original/000"]
    assert report["face_images"]["train/real"] == 7 * 8  # real videos give twice the frames
    rows = read_parquet_rows(paths.index)
    assert (paths.data_root / rows[0]["path"]).exists()

    config = TrainConfig.model_validate(
        {
            "name": "faces",
            "dataset": ff.DATASET_ID,
            "model": {"architecture": "resnet18", "pretrained": False},
            "data": {"batch_size": 8, "num_workers": 0, "holdout_families": ["faceshifter"]},
            "optimisation": {"epochs": 1, "warmup_steps": 1, "mixed_precision": False},
            "evaluation": {"bootstrap_resamples": 10},
            "tracking": {"wandb_mode": "disabled"},
        }
    )
    settings = DataSettings.model_validate({"preprocess": {"crop_size": 32}})
    run_dir = train_run(config, settings, paths, tmp_path / "runs", 0, tmp_path)
    evaluate_run(run_dir, paths)
    results = evaluate_videos(run_dir, ff.UNSEEN_METHOD, resamples=10)
    assert results["videos"] == {"val": 4 * 5, "test": 4 * 6}
    assert set(results["per_method"]) == {*ff.METHODS, ff.UNSEEN_METHOD}
    assert "never seen" in (run_dir / "video_results.md").read_text()

    # A test video scored as a new file gets a valid score from the same model.
    scorer = inference.FaceScorer(run_dir)
    good = next((ff_root / "original_sequences/youtube/c23/videos").glob("012.mp4"))
    item = inference.predict_video(good, scorer)
    known = video_scores(read_parquet_rows(run_dir / "predictions.parquet"), "test")
    assert item.verdict in {"REAL", "FAKE"} and item.score is not None
    assert item.score == pytest.approx(known["original/012"][1], abs=0.05)
    assert inference.predict_video(broken, scorer).verdict == "UNREADABLE"
    monkeypatch.setattr(inference, "yunet", lambda: lambda _frame: [])
    assert inference.predict_video(good, scorer).verdict == "INCONCLUSIVE"


def test_face_choice_and_edge_crops() -> None:
    small, large = (0.0, 0.0, 10.0, 10.0), (50.0, 50.0, 40.0, 40.0)
    assert face.choose_face([small, large], None) == large
    assert face.choose_face([small, large], (1.0, 1.0, 10.0, 10.0)) == small
    assert face.choose_face([], small) is None
    frame = np.zeros((60, 60, 3), dtype=np.uint8)
    assert face.crop_face(frame, (-5.0, 40.0, 30.0, 30.0)).shape == (256, 256, 3)


def test_bundled_detector_loads_and_ignores_plain_images() -> None:
    assert face.yunet()(np.full((900, 1200, 3), 127, dtype=np.uint8)) == []
