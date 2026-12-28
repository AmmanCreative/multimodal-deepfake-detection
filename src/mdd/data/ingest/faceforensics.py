"""Prepare FaceForensics++ for the existing image training code.

Face crops are saved as images, with the same index format as Tiny GenImage, so
'mdd train', 'mdd features' and 'mdd probe' all work on them unchanged.

Splits are the official ones. They divide source videos, and a fake belongs to
the split of both videos used to make it, so no person is in two splits.
FaceShifter appears only in test: it is the manipulation the model never saw.
"""

import json
import logging
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mdd.data.materialise import INDEX_SCHEMA
from mdd.data.pipeline import StageError, StagePaths
from mdd.data.splits import SPLIT_SCHEMA
from mdd.evaluation.shortcuts import run_audit
from mdd.utils.io import write_json, write_parquet

logger = logging.getLogger(__name__)

DATASET_ID = "faceforensics_pp"
METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
UNSEEN_METHOD = "FaceShifter"
PROPERTIES = ["width", "height", "fps", "frames", "bytes_per_frame", "face_pixels"]


@dataclass(frozen=True)
class Video:
    video_id: str  # e.g. Deepfakes/071_054
    path: Path
    split: str
    method: str  # "none" for original videos
    frames: int


def plan_videos(root: Path, seed: int, frames: int, train_fakes: int) -> list[Video]:
    """Which videos to use. Val and test are complete; train fakes are a sample.

    Real training videos give twice as many frames, because there are twice as
    many fake training videos at the default sample size.
    """
    videos = []
    rng = np.random.default_rng(seed)
    for split, name in (("train", "train"), ("val", "val"), ("test", "test")):
        file = root / "splits" / f"{name}.json"
        if not file.exists():
            raise StageError(f"Missing official split file {file}")
        pairs = json.loads(file.read_text(encoding="utf-8"))
        folder = root / "original_sequences" / "youtube" / "c23" / "videos"
        for video in sorted(v for pair in pairs for v in pair):
            count = frames * 2 if split == "train" else frames
            videos.append(Video(f"original/{video}", folder / f"{video}.mp4", split, "none", count))
        names = sorted(n for a, b in pairs for n in (f"{a}_{b}", f"{b}_{a}"))
        for method in (*METHODS, UNSEEN_METHOD) if split == "test" else METHODS:
            chosen = names
            if split == "train" and train_fakes < len(names):
                chosen = sorted(rng.choice(names, train_fakes, replace=False).tolist())
            folder_fake = root / "manipulated_sequences" / method / "c23" / "videos"
            videos += [
                Video(f"{method}/{n}", folder_fake / f"{n}.mp4", split, method, frames)
                for n in chosen
            ]
    missing = [v.path for v in videos if not v.path.exists()]
    if missing:
        raise StageError(f"{len(missing)} videos are missing, for example {missing[0]}")
    return videos


def _process(task: tuple[Video, Path]) -> dict[str, Any]:
    """Crop one video. A finished video leaves meta.json, so a rerun skips it."""
    import cv2

    from mdd.preprocessing.face import extract_faces, yunet

    video, folder = task
    meta_file = folder / "meta.json"
    if meta_file.exists():
        saved: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8"))
        if saved["requested"] == video.frames:
            return saved
    cv2.setNumThreads(1)
    try:
        files, info = extract_faces(video.path, video.frames, folder, yunet())
        meta = {**info, "files": [f.name for f in files], "error": None}
    except (OSError, ValueError, cv2.error) as exc:
        meta = {"files": [], "error": f"{type(exc).__name__}: {exc}"[:200]}
    meta["requested"] = video.frames
    folder.mkdir(parents=True, exist_ok=True)
    write_json(meta, meta_file)
    return meta


def prepare_faces(
    root: Path,
    paths: StagePaths,
    seed: int,
    frames: int = 8,
    train_fakes: int = 360,
    workers: int = 4,
) -> dict[str, Any]:
    videos = plan_videos(root, seed, frames, train_fakes)
    base = paths.data_root / "interim" / DATASET_ID / "faces"
    tasks = [(v, base / v.video_id) for v in videos]
    metas = []
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for done, meta in enumerate(pool.map(_process, tasks, chunksize=4), start=1):
                metas.append(meta)
                if done % 100 == 0:
                    logger.info("cropped faces from %d of %d videos", done, len(videos))
    else:
        metas = [_process(task) for task in tasks]

    rows = [
        {
            "sample_id": f"{video.video_id}#{Path(name).stem}",
            "split": video.split,
            "label": "real" if video.method == "none" else "fake",
            "generator": video.method,
            "generator_family": video.method.lower(),
            "path": (folder / name).relative_to(paths.data_root).as_posix(),
            "prior_quality": None,
        }
        for (video, folder), meta in zip(tasks, metas, strict=True)
        for name in meta["files"]
    ]
    if not rows:
        raise StageError("No faces were found in any video")
    write_parquet(rows, INDEX_SCHEMA, paths.index)
    write_parquet(
        [
            {
                "sample_id": r["sample_id"],
                "split": r["split"],
                "exclusion_reason": None,
                "dup_group": r["sample_id"].split("#")[0],
            }
            for r in rows
        ],
        SPLIT_SCHEMA,
        paths.splits,
    )

    usable = [(v, m) for v, m in zip(videos, metas, strict=True) if m["files"]]

    def table(split: str) -> tuple[Any, Any]:
        part = [(v, m) for v, m in usable if v.split == split]
        x = np.array([[m[p] for p in PROPERTIES] for _, m in part], dtype=np.float64)
        return x, np.array([int(v.method != "none") for v, _ in part], dtype=np.int_)

    audit = run_audit(table("train"), {s: table(s) for s in ("val", "test")}, PROPERTIES, seed)
    errors = [(v.video_id, m["error"]) for v, m in zip(videos, metas, strict=True) if m["error"]]
    no_face = [
        v.video_id for v, m in zip(videos, metas, strict=True) if not m["files"] and not m["error"]
    ]
    report = {
        "videos": dict(Counter(f"{v.split}/{v.method}" for v, _ in usable)),
        "face_images": dict(Counter(f"{r['split']}/{r['label']}" for r in rows)),
        "undecodable": errors,
        "no_face_found": no_face,
        "properties_only_auc": {s: audit[s]["auc"] for s in ("val", "test")},
    }
    write_json(report, paths.index.with_suffix(".report.json"))
    return report
