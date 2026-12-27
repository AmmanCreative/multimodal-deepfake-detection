"""How much do scores fall when test images are damaged?

Each perturbation level is applied to every test image; CLIP embeddings of the
damaged images are computed once per level and cached, then every probe given
is scored on them. Accuracy and recall use each probe's own threshold, frozen
on clean validation data, as a deployed detector would.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from mdd.data.pipeline import StagePaths
from mdd.data.settings import PreprocessSettings
from mdd.evaluation.metrics import at_threshold, auc
from mdd.models.clip_probe import (
    LinearProbe,
    Loader,
    embed,
    features_path,
    load_clip_vision,
    load_encoder,
    load_features,
    save_features,
)
from mdd.preprocessing.perturb import TEST_LEVELS, Level, apply_level
from mdd.training.run import load_index
from mdd.utils.io import write_json, write_text

logger = logging.getLogger(__name__)


def _level_features(
    paths: StagePaths,
    level: Level | None,
    rows: list[dict[str, Any]],
    model_key: str,
    seed: int,
    batch_size: int,
    num_workers: int,
    get_model: Any,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Test-set embeddings for one level, from cache if already computed."""
    if level is None:  # clean test images: reuse the main features file
        ids, embeddings, _ = load_features(features_path(paths, model_key))
        return embeddings[[ids[r["sample_id"]] for r in rows]]
    cache = (
        paths.data_root
        / "processed"
        / "features"
        / "robustness"
        / (f"{paths.dataset}.{model_key}.{level.name}.npz")
    )
    if cache.exists():
        ids, embeddings, _ = load_features(cache)
        if all(r["sample_id"] in ids for r in rows):
            return embeddings[[ids[r["sample_id"]] for r in rows]]
    _, _, meta = load_features(features_path(paths, model_key))
    preprocess = PreprocessSettings.model_validate(meta["preprocess"])
    logger.info("embedding test images with %s", level.name)
    embeddings = embed(
        get_model(),
        rows,
        paths,
        preprocess,
        seed,
        batch_size,
        num_workers,
        perturb=apply_level(level, seed),
    )
    save_features(
        cache, [r["sample_id"] for r in rows], embeddings, {**meta, "perturbation": level.name}
    )
    return embeddings


def run_robustness(
    paths: StagePaths,
    probe_dirs: list[Path],
    output_dir: Path,
    seed: int,
    batch_size: int = 64,
    num_workers: int = 4,
    loader_fn: Loader = load_clip_vision,
    levels: tuple[Level, ...] = TEST_LEVELS,
) -> tuple[Path, dict[str, Any]]:
    probes = {d.name: LinearProbe(d / "probe.npz") for d in probe_dirs}
    model_keys = {p.features for p in probes.values()}
    if len(model_keys) != 1:
        raise ValueError("all probes must use the same feature model")
    model_key = model_keys.pop()

    rows = sorted(load_index(paths)["test"], key=lambda r: r["sample_id"])
    labels = np.array([int(r["label"] == "fake") for r in rows])
    encoder: list[Any] = []

    def get_model() -> Any:
        if not encoder:
            encoder.append(load_encoder(model_key, loader_fn))
        return encoder[0]

    table: dict[str, dict[str, Any]] = {}
    for level in (None, *levels):
        name = "clean" if level is None else level.name
        x = _level_features(paths, level, rows, model_key, seed, batch_size, num_workers, get_model)
        table[name] = {}
        for probe_name, probe in probes.items():
            scores = probe.score(x)
            at = at_threshold(labels, scores, probe.threshold)
            table[name][probe_name] = {
                "auc": round(auc(labels, scores), 4),
                "accuracy": round(at["accuracy"], 4),
                "recall": round(at["recall"], 4),
                "false_positive_rate": round(at["false_positive_rate"], 4),
            }
        logger.info("%s done", name)

    report = {"samples": len(rows), "seed": seed, "probes": list(probes), "results": table}
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"robustness_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    write_json(report, stem.with_suffix(".json"))
    write_text(to_markdown(report), stem.with_suffix(".md"))
    return stem.with_suffix(".md"), report


def to_markdown(report: dict[str, Any]) -> str:
    probes = report["probes"]
    lines = [
        "# Robustness: test images with deliberate damage",
        "",
        f"{report['samples']} test images. Recall and false-positive rate use each probe's",
        "threshold, frozen on clean validation data. Noise is never used in training",
        "augmentation, so it is a test of damage the augmented probe has not seen.",
        "",
        "| Perturbation | " + " | ".join(f"{p} AUC | recall | FPR" for p in probes) + " |",
        "|---|" + "---|---|---|" * len(probes),
    ]
    for name, by_probe in report["results"].items():
        cells = []
        for p in probes:
            r = by_probe[p]
            cells += [f"{r['auc']:.4f}", f"{r['recall']:.3f}", f"{r['false_positive_rate']:.3f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def describe_levels() -> str:
    return json.dumps([level.name for level in TEST_LEVELS])
