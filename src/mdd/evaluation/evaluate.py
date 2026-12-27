"""Score a finished training run on validation and test, and write its results.

The threshold comes from validation data and is frozen before test is scored.
Every number is computed here from saved predictions; nothing is typed by hand.
"""

import json
import logging
from pathlib import Path
from typing import Any

import torch

from mdd.data.pipeline import StagePaths, variant_name
from mdd.data.settings import PreprocessSettings
from mdd.evaluation.results import compute_results, to_markdown, write_results
from mdd.models.image import build_image_model, to_device
from mdd.training.config import TrainConfig
from mdd.training.data import ImageDataset, make_loader
from mdd.training.loop import load_checkpoint, predict
from mdd.training.run import select_rows

logger = logging.getLogger(__name__)


def baseline(
    paths: StagePaths, aligned: bool, preprocess: PreprocessSettings
) -> dict[str, Any] | None:
    """The file-property audit's test AUC for this preprocessing variant."""
    if not paths.audit.exists():
        return None
    audit = json.loads(paths.audit.read_text(encoding="utf-8"))
    key = variant_name(aligned, preprocess.resize_shorter_side)
    if key not in audit:
        logger.warning("audit has no %s variant; add it to audit.resize_candidates", key)
        return None
    return {"source": f"{paths.audit.name}:{key}", "test_auc": audit[key]["test"]["auc"]}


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

    aligned = any(r["prior_quality"] is not None for r in rows["test"])
    results = {
        "run": run_dir.name,
        "checkpoint": checkpoint_path.name,
        "best_epoch": checkpoint["state"]["best_epoch"],
        "preprocess": preprocess.model_dump(mode="json"),
        "aligned_fakes": aligned,
        **compute_results(
            rows,
            scores,
            config.data.holdout_families,
            config.evaluation.bootstrap_resamples,
            seed,
        ),
        "baseline": baseline(paths, aligned, preprocess),
    }
    header = [
        f"Checkpoint: `{checkpoint_path.name}` (epoch {results['best_epoch']})  ",
        f"Preprocessing: resize_shorter_side = {preprocess.resize_shorter_side}, "
        f"aligned fakes = {aligned}  ",
    ]
    write_results(run_dir, results, rows, scores, to_markdown(results, run_dir.name, header))
    return results
