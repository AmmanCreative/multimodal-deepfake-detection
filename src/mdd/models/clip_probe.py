"""Frozen CLIP features with a linear classifier (the 'UnivFD' recipe).

CLIP's image encoder is never trained here. Its features are extracted once and
saved, then a logistic regression is fitted on them, which takes seconds. That
makes it cheap to repeat training with whole generator families held out, or
with augmented (deliberately degraded) copies of the training images.
"""

import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

from mdd.data.pipeline import StageError, StagePaths
from mdd.data.settings import PreprocessSettings
from mdd.evaluation.evaluate import baseline
from mdd.evaluation.results import compute_results, to_markdown, write_results
from mdd.preprocessing.perturb import Perturb, random_degradation
from mdd.training.data import ImageDataset, make_loader
from mdd.training.run import check_families, load_index, new_run_dir, remove_families
from mdd.utils.env import git_state
from mdd.utils.io import write_json

logger = logging.getLogger(__name__)

CLIP_MODELS = {"clip_vitl14": "openai/clip-vit-large-patch14"}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
# Regularisation strengths tried; larger alpha means a simpler classifier.
ALPHA_GRID = (100.0, 10.0, 1.0, 0.1, 0.01, 0.001)
AUGMENTED_SUFFIX = "_aug"

Features = NDArray[np.float32]
Loader = Callable[[str], nn.Module]


def load_clip_vision(name: str) -> nn.Module:
    """Download (once) and load CLIP's image encoder from Hugging Face."""
    from transformers import CLIPVisionModelWithProjection

    model: nn.Module = CLIPVisionModelWithProjection.from_pretrained(name)
    return model


def features_path(paths: StagePaths, model_key: str) -> Path:
    return paths.data_root / "processed" / "features" / f"{paths.dataset}.{model_key}.npz"


def _check_model(model_key: str) -> str:
    base = model_key.removesuffix(AUGMENTED_SUFFIX)
    if base not in CLIP_MODELS:
        raise StageError(f"Unknown feature model {base!r}; choose from {sorted(CLIP_MODELS)}")
    return CLIP_MODELS[base]


def load_encoder(model_key: str, loader_fn: Loader = load_clip_vision) -> nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return loader_fn(_check_model(model_key)).to(device).eval()


def embed(
    model: nn.Module,
    rows: list[dict[str, Any]],
    paths: StagePaths,
    preprocess: PreprocessSettings,
    seed: int,
    batch_size: int,
    num_workers: int,
    perturb: Perturb | None = None,
) -> Features:
    """L2-normalised embeddings, in row order, using the evaluation preprocessing."""
    device = next(model.parameters()).device
    dataset = ImageDataset(
        rows,
        paths.data_root,
        preprocess,
        seed,
        train=False,
        mean=CLIP_MEAN,
        std=CLIP_STD,
        perturb=perturb,
    )
    loader = make_loader(dataset, batch_size, num_workers, shuffle_seed=None)
    chunks: list[Features] = []
    with torch.no_grad():
        for done, (images, _, _) in enumerate(loader, start=1):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(pixel_values=images.to(device)).image_embeds.float()
            chunks.append(nn.functional.normalize(output, dim=1).cpu().numpy())
            if done % 50 == 0:
                logger.info("embedded %d of %d images", done * batch_size, len(rows))
    return np.concatenate(chunks).astype(np.float32)


def save_features(
    path: Path, sample_ids: list[str], embeddings: Features, meta: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(
        temporary,
        sample_ids=np.array(sample_ids),
        embeddings=embeddings.astype(np.float16),
        meta=np.array(json.dumps(meta)),
    )
    temporary.replace(path)


def extract_features(
    paths: StagePaths,
    model_key: str,
    preprocess: PreprocessSettings,
    seed: int,
    batch_size: int = 64,
    num_workers: int = 4,
    loader_fn: Loader = load_clip_vision,
    augment_train: bool = False,
) -> Path:
    """Embed every indexed image once and save the result.

    With ``augment_train``, embed one randomly degraded copy of each training
    image instead, saved under '<model>_aug', for the augmented probe.
    """
    index = load_index(paths)
    if augment_train:
        rows = sorted(index["train"], key=lambda r: r["sample_id"])
        key = model_key + AUGMENTED_SUFFIX
    else:
        rows = sorted((r for s in index.values() for r in s), key=lambda r: r["sample_id"])
        key = model_key
    model = load_encoder(model_key, loader_fn)
    perturb = random_degradation(seed) if augment_train else None
    embeddings = embed(model, rows, paths, preprocess, seed, batch_size, num_workers, perturb)
    path = features_path(paths, key)
    meta = {
        "model": _check_model(model_key),
        "preprocess": preprocess.model_dump(mode="json"),
        "seed": seed,
        "augmented": augment_train,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_features(path, [r["sample_id"] for r in rows], embeddings, meta)
    return path


def load_features(path: Path) -> tuple[dict[str, int], Features, dict[str, Any]]:
    if not path.exists():
        hint = "--augment-train " if AUGMENTED_SUFFIX in path.name else ""
        raise StageError(f"No features at {path}; run 'mdd features {hint}' first")
    with np.load(path) as data:
        ids = {str(sid): i for i, sid in enumerate(data["sample_ids"])}
        embeddings = data["embeddings"].astype(np.float32)
        meta: dict[str, Any] = json.loads(str(data["meta"]))
    return ids, embeddings, meta


def _fit(x: Features, y: NDArray[np.int_], alpha: float, seed: int) -> LogisticRegression:
    model = LogisticRegression(alpha=alpha, max_iter=5000, random_state=seed)
    model.fit(x, y)
    return model


def save_probe(run_dir: Path, model: LogisticRegression, model_key: str, threshold: float) -> Path:
    """Weights as plain numbers (no pickle), so the API can load them safely."""
    path = run_dir / "probe.npz"
    np.savez(
        path,
        coef=model.coef_[0].astype(np.float64),
        intercept=np.array(model.intercept_[0], dtype=np.float64),
        threshold=np.array(threshold),
        features=np.array(model_key),
    )
    return path


class LinearProbe:
    """A saved probe: score = sigmoid(features . coef + intercept)."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as data:
            self.coef = data["coef"]
            self.intercept = float(data["intercept"])
            self.threshold = float(data["threshold"])
            self.features = str(data["features"])

    def score(self, embeddings: Features) -> NDArray[np.float64]:
        logits = embeddings.astype(np.float64) @ self.coef + self.intercept
        scores: NDArray[np.float64] = 1 / (1 + np.exp(-logits))
        return scores


def run_probe(
    paths: StagePaths,
    model_key: str,
    holdout_families: tuple[str, ...],
    runs_dir: Path,
    seed: int,
    project_root: Path,
    resamples: int = 1000,
    augmented: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Fit the probe, choosing alpha on clean validation AUC, then save it.

    With ``augmented``, training also uses the degraded copies of the training
    images. Validation and test stay clean, so results compare directly.
    """
    ids, embeddings, meta = load_features(features_path(paths, model_key))
    index = load_index(paths)
    check_families(index, holdout_families)
    rows = {
        "train": remove_families(index["train"], holdout_families),
        "val": remove_families(index["val"], holdout_families),
        "test": index["test"],
    }
    missing = [r["sample_id"] for part in rows.values() for r in part if r["sample_id"] not in ids]
    if missing:
        raise StageError(f"{len(missing)} images have no features; rerun 'mdd features'")

    def matrix(split: str) -> tuple[Features, NDArray[np.int_]]:
        x = embeddings[[ids[r["sample_id"]] for r in rows[split]]]
        y = np.array([int(r["label"] == "fake") for r in rows[split]], dtype=np.int_)
        return x, y

    (x_train, y_train), (x_val, y_val), (x_test, _) = (matrix(s) for s in ("train", "val", "test"))
    if augmented:
        aug_ids, aug_embeddings, _ = load_features(
            features_path(paths, model_key + AUGMENTED_SUFFIX)
        )
        absent = [r["sample_id"] for r in rows["train"] if r["sample_id"] not in aug_ids]
        if absent:
            raise StageError(f"{len(absent)} training images have no augmented features")
        degraded = aug_embeddings[[aug_ids[r["sample_id"]] for r in rows["train"]]]
        x_train = np.vstack([x_train, degraded])
        y_train = np.concatenate([y_train, y_train])

    search = {}
    for alpha in ALPHA_GRID:
        candidate = _fit(x_train, y_train, alpha, seed)
        search[alpha] = float(roc_auc_score(y_val, candidate.predict_proba(x_val)[:, 1]))
        logger.info("alpha=%s: val AUC %.4f", alpha, search[alpha])
    best_alpha = max(search, key=lambda a: search[a])
    model = _fit(x_train, y_train, best_alpha, seed)
    scores = {
        "val": model.predict_proba(x_val)[:, 1].tolist(),
        "test": model.predict_proba(x_test)[:, 1].tolist(),
    }

    suffix = (AUGMENTED_SUFFIX if augmented else "") + "".join(
        f"_holdout-{f}" for f in holdout_families
    )
    run_dir = new_run_dir(runs_dir, f"probe_{model_key}{suffix}")
    write_json(
        {
            "probe": {
                "features": model_key,
                "holdout_families": list(holdout_families),
                "augmented": augmented,
            },
            "features": meta,
            "seed": seed,
            "alpha_search": {str(a): auc for a, auc in search.items()},
            "chosen_alpha": best_alpha,
        },
        run_dir / "config.json",
    )
    write_json({"git": git_state(project_root)}, run_dir / "metadata.json")

    preprocess = PreprocessSettings.model_validate(meta["preprocess"])
    aligned = any(r["prior_quality"] is not None for r in rows["test"])
    results = {
        "run": run_dir.name,
        "features": meta["model"],
        "augmented": augmented,
        "chosen_alpha": best_alpha,
        "preprocess": meta["preprocess"],
        "aligned_fakes": aligned,
        **compute_results(rows, scores, holdout_families, resamples, seed),
        "baseline": baseline(paths, aligned, preprocess),
    }
    save_probe(run_dir, model, model_key, results["threshold"]["value"])
    header = [
        f"Model: frozen `{meta['model']}` features + logistic regression "
        f"(alpha = {best_alpha}, chosen on validation AUC)  ",
        f"Training augmentation: {'degraded copies added' if augmented else 'none'}  ",
        f"Preprocessing: resize_shorter_side = {preprocess.resize_shorter_side}, "
        f"aligned fakes = {aligned}  ",
    ]
    write_results(run_dir, results, rows, scores, to_markdown(results, run_dir.name, header))
    return run_dir, results


def fake_families(paths: StagePaths) -> list[str]:
    index = load_index(paths)
    return sorted(
        {r["generator_family"] for rows in index.values() for r in rows if r["label"] == "fake"}
    )
