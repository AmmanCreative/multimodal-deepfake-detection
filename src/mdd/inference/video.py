"""Score new videos with a trained face model (a fine-tuned network or a CLIP probe)."""

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mdd.data.settings import PreprocessSettings
from mdd.evaluation.video import RESULTS_FILE
from mdd.inference.image import PredictionError
from mdd.preprocessing.face import extract_faces, yunet

FRAMES = 8
MIN_FACES = 3  # with fewer usable frames, no verdict is given


@dataclass(frozen=True)
class VideoPrediction:
    path: Path
    score: float | None
    verdict: str
    faces: int
    note: str | None = None


class FaceScorer:
    """Loads a run once, then scores folders of face crops."""

    def __init__(self, run_dir: Path) -> None:
        import torch

        results = run_dir / RESULTS_FILE
        if not results.exists():
            raise PredictionError(f"No {RESULTS_FILE} in {run_dir}; run 'mdd video-eval' first")
        self.threshold = float(json.loads(results.read_text(encoding="utf-8"))["threshold"])
        saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.probe: Any = None
        if (run_dir / "probe.npz").exists():
            from mdd.models.clip_probe import LinearProbe, load_encoder

            self.probe = LinearProbe(run_dir / "probe.npz")
            self.model = load_encoder(self.probe.features)
            settings, self.seed = saved["features"]["preprocess"], saved["features"]["seed"]
        else:
            from mdd.models.image import build_image_model, to_device
            from mdd.training.loop import load_checkpoint

            architecture = saved["train"]["model"]["architecture"]
            self.model = to_device(build_image_model(architecture, False), self.device)
            load_checkpoint(run_dir / "checkpoints" / "best.pt", self.model, self.device)
            settings, self.seed = saved["preprocess"], saved["seed"]
        self.preprocess = PreprocessSettings.model_validate(settings)

    def score(self, files: list[Path]) -> float:
        """Mean 'fake' score over face crops of one video."""
        from mdd.data.pipeline import StagePaths
        from mdd.models.clip_probe import embed
        from mdd.training.data import ImageDataset, make_loader
        from mdd.training.loop import predict

        rows = [
            {
                "sample_id": hashlib.sha256(f.read_bytes()).hexdigest(),
                "path": str(f.resolve()),
                "label": "real",  # placeholder: the model never sees it
            }
            for f in files
        ]
        if self.probe is not None:
            paths = StagePaths(files[0].parent, "new_files")
            features = embed(self.model, rows, paths, self.preprocess, self.seed, 16, 0)
            return float(np.mean(self.probe.score(features)))
        dataset = ImageDataset(rows, files[0].parent, self.preprocess, self.seed, train=False)
        loader = make_loader(dataset, 16, 0, None)
        return float(np.mean(predict(self.model, loader, self.device, self.device.type == "cuda")))


def predict_video(path: Path, scorer: FaceScorer) -> VideoPrediction:
    if not path.is_file():
        raise PredictionError(f"Not found: {path}")
    with tempfile.TemporaryDirectory() as folder:
        try:
            files, _ = extract_faces(path, FRAMES, Path(folder), yunet())
        except ValueError as exc:
            return VideoPrediction(path, None, "UNREADABLE", 0, str(exc))
        if len(files) < MIN_FACES:
            note = f"a face was found in only {len(files)} of {FRAMES} frames"
            return VideoPrediction(path, None, "INCONCLUSIVE", len(files), note)
        score = scorer.score(files)
    verdict = "FAKE" if score >= scorer.threshold else "REAL"
    return VideoPrediction(path, score, verdict, len(files))
