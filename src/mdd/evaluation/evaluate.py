"""Score a finished run on validation and test, and write its results.

The threshold comes from validation data and is frozen before test is scored.
Every number is computed here from saved predictions; nothing is typed by hand.
"""

import json
import logging
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch

from mdd.data.pipeline import StagePaths, variant_name
from mdd.data.settings import PreprocessSettings
from mdd.evaluation.metrics import bootstrap, choose_threshold, describe
from mdd.models.image import build_image_model, to_device
from mdd.training.config import TrainConfig
from mdd.training.data import ImageDataset, make_loader
from mdd.training.loop import load_checkpoint, predict
from mdd.training.run import select_rows
from mdd.utils.io import write_json, write_parquet, write_text

logger = logging.getLogger(__name__)

PREDICTION_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("label", pa.string(), nullable=False),
        pa.field("generator", pa.string(), nullable=False),
        pa.field("score", pa.float64(), nullable=False),
    ]
)
METRICS = ("auc", "eer", "accuracy", "precision", "recall", "f1", "false_positive_rate")


def _baseline(
    paths: StagePaths, aligned: bool, preprocess: PreprocessSettings
) -> dict[str, Any] | None:
    """The file-property audit's test AUC for this run's preprocessing variant."""
    if not paths.audit.exists():
        return None
    audit = json.loads(paths.audit.read_text(encoding="utf-8"))
    key = variant_name(aligned, preprocess.resize_shorter_side)
    if key not in audit:
        logger.warning("audit has no %s variant; add it to audit.resize_candidates", key)
        return None
    return {"source": f"{paths.audit.name}:{key}", "test_auc": audit[key]["test"]["auc"]}


def _markdown(results: dict[str, Any]) -> str:
    test = results["test"]
    lines = [
        f"# Results: {results['run']}",
        "",
        f"Checkpoint: `{results['checkpoint']}` (epoch {results['best_epoch']})  ",
        f"Threshold: {results['threshold']['value']:.4f}, chosen on validation "
        f"({results['threshold']['method']})  ",
        f"Preprocessing: resize_shorter_side = {results['preprocess']['resize_shorter_side']}, "
        f"aligned fakes = {results['aligned_fakes']}  ",
        f"Test samples: {results['samples']['test']}; 95% bootstrap intervals in brackets.",
        "",
        "| Metric | Validation | Test |",
        "|---|---|---|",
    ]
    lines += [f"| {m} | {describe(results['val'], m)} | {describe(test, m)} |" for m in METRICS]
    lines += ["", "## Test AUC per generator (real images vs that generator)", ""]
    lines += ["| Generator | AUC | Recall at threshold |", "|---|---|---|"]
    for generator, result in results["per_generator"].items():
        lines.append(f"| {generator} | {describe(result, 'auc')} | {describe(result, 'recall')} |")
    baseline = results.get("baseline")
    if baseline:
        lines += [
            "",
            f"File-property baseline (no pixels): test AUC {baseline['test_auc']} "
            f"from `{baseline['source']}`.",
        ]
    return "\n".join(lines) + "\n"


def evaluate_run(run_dir: Path, paths: StagePaths, checkpoint_name: str = "best") -> dict[str, Any]:
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config = TrainConfig.model_validate(saved["train"])
    preprocess = PreprocessSettings.model_validate(saved["preprocess"])
    seed: int = saved["seed"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = config.optimisation.mixed_precision and device.type == "cuda"
    model = to_device(build_image_model(config.model.architecture, pretrained=False), device)
    checkpoint_path = run_dir / "checkpoints" / f"{checkpoint_name}.pt"
    checkpoint = load_checkpoint(checkpoint_path, model, device)

    rows = select_rows(paths, config, seed)
    scores: dict[str, list[float]] = {}
    for split in ("val", "test"):
        dataset = ImageDataset(rows[split], paths.data_root, preprocess, seed, train=False)
        loader = make_loader(dataset, config.data.batch_size, config.data.num_workers, None)
        scores[split] = predict(model, loader, device, mixed_precision).tolist()
        logger.info("scored %d %s samples", len(rows[split]), split)

    def labels(split: str) -> list[int]:
        return [int(r["label"] == "fake") for r in rows[split]]

    threshold = choose_threshold(labels("val"), scores["val"])
    resamples = config.evaluation.bootstrap_resamples
    results: dict[str, Any] = {
        "run": run_dir.name,
        "checkpoint": checkpoint_path.name,
        "best_epoch": checkpoint["state"]["best_epoch"],
        "threshold": {"value": threshold.value, "method": threshold.method},
        "preprocess": preprocess.model_dump(mode="json"),
        "aligned_fakes": any(r["prior_quality"] is not None for r in rows["test"]),
        "samples": {split: len(rows[split]) for split in ("val", "test")},
        "val": bootstrap(labels("val"), scores["val"], threshold.value, resamples, seed=seed),
        "test": bootstrap(labels("test"), scores["test"], threshold.value, resamples, seed=seed),
    }

    test_rows, test_scores = rows["test"], scores["test"]
    real = [i for i, r in enumerate(test_rows) if r["label"] == "real"]
    per_generator = {}
    for generator in sorted({r["generator"] for r in test_rows if r["label"] == "fake"}):
        chosen = real + [i for i, r in enumerate(test_rows) if r["generator"] == generator]
        per_generator[generator] = bootstrap(
            [int(test_rows[i]["label"] == "fake") for i in chosen],
            [test_scores[i] for i in chosen],
            threshold.value,
            resamples,
            seed=seed,
        )
    results["per_generator"] = per_generator
    aligned = any(r["prior_quality"] is not None for r in rows["test"])
    results["baseline"] = _baseline(paths, aligned, preprocess)

    write_parquet(
        [
            {
                "sample_id": r["sample_id"],
                "split": split,
                "label": r["label"],
                "generator": r["generator"],
                "score": scores[split][i],
            }
            for split in ("val", "test")
            for i, r in enumerate(rows[split])
        ],
        PREDICTION_SCHEMA,
        run_dir / "predictions.parquet",
    )
    write_json(results, run_dir / "results.json")
    write_text(_markdown(results), run_dir / "results.md")
    return results
