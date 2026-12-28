"""Score any image file with a trained CLIP probe.

Files go through exactly the evaluation preprocessing the probe was tested
with. Properties that make a score less trustworthy are returned as warnings
instead of being hidden.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from mdd.data.media import ImageInfo, inspect_image
from mdd.data.pipeline import StagePaths
from mdd.data.settings import PreprocessSettings
from mdd.errors import MDDError
from mdd.models.clip_probe import (
    LinearProbe,
    Loader,
    embed,
    load_clip_vision,
    load_encoder,
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# Shorter sides in the training data run from 128 to 1024 pixels.
MIN_TRAINED_SIDE, MAX_TRAINED_SIDE = 128, 1024


class PredictionError(MDDError):
    """The files or the run folder given cannot be used."""


@dataclass(frozen=True)
class Prediction:
    path: Path
    score: float | None  # 0 leans real, 1 leans AI-generated; None if unreadable
    verdict: str
    warnings: tuple[str, ...] = ()


def ai_marker(data: bytes) -> str | None:
    """What the file's own metadata says about AI, if anything.

    Looks for the IPTC 'digital source type' that some AI tools write into their
    original files, often inside signed C2PA data. The signature is not checked.
    Screenshots and most messaging apps remove it, so a missing marker proves nothing.
    """
    text = data.lower()
    if b"compositewithtrainedalgorithmicmedia" in text:
        return "AI-EDITED"
    if b"trainedalgorithmicmedia" in text:
        return "AI-GENERATED"
    return None


def find_images(inputs: list[Path]) -> list[Path]:
    """Expand folders to the image files directly inside them."""
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            files += sorted(p for p in item.iterdir() if p.suffix.lower() in EXTENSIONS)
        elif item.is_file():
            files.append(item)
        else:
            raise PredictionError(f"Not found: {item}")
    if not files:
        raise PredictionError(f"No images found; supported types: {sorted(EXTENSIONS)}")
    return files


def size_warnings(info: ImageInfo) -> tuple[str, ...]:
    side = min(info.width or 0, info.height or 0)
    if side > MAX_TRAINED_SIDE:
        return (
            f"{info.width}x{info.height} is larger than the training images; only a small "
            "centre crop is checked, so this score is less reliable",
        )
    if side < MIN_TRAINED_SIDE:
        return (f"{info.width}x{info.height} is smaller than the training images",)
    return ()


def _apply_marker(item: Prediction) -> Prediction:
    """The file's own AI label decides the verdict; the model's score stays visible."""
    marker = ai_marker(item.path.read_bytes())
    if marker is None:
        return item
    note = f"the file's metadata says {marker}; the model alone said {item.verdict}"
    return Prediction(item.path, item.score, marker, (note, *item.warnings))


def _predict_multiview(
    files: list[Path], run_dir: Path, loader_fn: Loader
) -> tuple[list[Prediction], float]:
    """The v2 detector: several views per image, and 'inconclusive' when too blurry."""
    from mdd.models.multiview import MultiViewDetector, score_files

    detector = MultiViewDetector(run_dir / "detector.npz")
    contents = [path.read_bytes() for path in files]
    infos = [inspect_image(data) for data in contents]
    good = [data for data, info in zip(contents, infos, strict=True) if info.ok]
    scored = iter(score_files(good, detector, loader_fn) if good else [])
    results = []
    for path, info in zip(files, infos, strict=True):
        if not info.ok:
            reason = (info.error or "cannot decode",)
            results.append(Prediction(path, None, "unreadable", reason))
            continue
        score, blurry = next(scored)
        verdict = "AI-GENERATED" if score >= detector.threshold else "REAL"
        warnings: tuple[str, ...] = ()
        if blurry:
            warnings = (f"too blurry to trust; without the blur check: {verdict}",)
            verdict = "INCONCLUSIVE"
        results.append(Prediction(path, score, verdict, warnings))
    return results, detector.threshold


def predict_images(
    inputs: list[Path], run_dir: Path, data_root: Path, loader_fn: Loader = load_clip_vision
) -> tuple[list[Prediction], float]:
    """Return one prediction per file, in input order, and the frozen threshold."""
    if (run_dir / "detector.npz").exists():
        predictions, limit = _predict_multiview(find_images(inputs), run_dir, loader_fn)
        return [_apply_marker(p) for p in predictions], limit
    probe_file = run_dir / "probe.npz"
    if not probe_file.exists():
        raise PredictionError(f"No probe.npz in {run_dir}; give a run made by 'mdd probe'")
    probe = LinearProbe(probe_file)
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    preprocess = PreprocessSettings.model_validate(saved["features"]["preprocess"])

    files = find_images(inputs)
    results: dict[int, Prediction] = {}
    rows, positions, infos = [], [], []
    for i, path in enumerate(files):
        data = path.read_bytes()
        info = inspect_image(data)
        if not info.ok:
            results[i] = Prediction(path, None, "unreadable", (info.error or "cannot decode",))
            continue
        # The content hash seeds the JPEG step, so a file always gets the same score.
        rows.append(
            {
                "sample_id": hashlib.sha256(data).hexdigest(),
                "path": str(path.resolve()),
                "label": "real",  # placeholder: the dataset needs one, the model never sees it
            }
        )
        positions.append(i)
        infos.append(info)

    if rows:
        embeddings = embed(
            load_encoder(probe.features, loader_fn),
            rows,
            StagePaths(data_root, "new_files"),
            preprocess,
            saved["features"]["seed"],
            batch_size=16,
            num_workers=0,
        )
        for i, info, score in zip(positions, infos, probe.score(embeddings), strict=True):
            verdict = "AI-GENERATED" if score >= probe.threshold else "REAL"
            results[i] = Prediction(files[i], float(score), verdict, size_warnings(info))
    return [results[i] for i in range(len(files))], probe.threshold
