"""Results per video: a video's score is the mean score of its face crops.

Counting videos, not frames, avoids treating frames of one video as separate
evidence. The threshold is chosen on validation videos and then frozen.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mdd.evaluation.metrics import bootstrap, choose_threshold, describe
from mdd.utils.io import read_parquet_rows, write_json, write_text

RESULTS_FILE = "video_results.json"
_METRICS = ("auc", "eer", "accuracy", "recall", "false_positive_rate")


def video_scores(predictions: list[dict[str, Any]], split: str) -> dict[str, tuple[str, float]]:
    """{video: (method, mean score)}"""
    scores: dict[str, list[float]] = defaultdict(list)
    methods: dict[str, str] = {}
    for row in predictions:
        if row["split"] == split:
            video = row["sample_id"].split("#")[0]
            scores[video].append(row["score"])
            methods[video] = row["generator"]
    return {v: (methods[v], float(np.mean(s))) for v, s in sorted(scores.items())}


def evaluate_videos(
    run_dir: Path, unseen: str, resamples: int = 1000, seed: int = 0
) -> dict[str, Any]:
    predictions = read_parquet_rows(run_dir / "predictions.parquet")
    val, test = video_scores(predictions, "val"), video_scores(predictions, "test")

    def arrays(items: list[tuple[str, float]]) -> tuple[list[int], list[float]]:
        return [int(m != "none") for m, _ in items], [s for _, s in items]

    y_val, s_val = arrays(list(val.values()))
    threshold = choose_threshold(y_val, s_val).value

    def measure(methods: set[str], source: dict[str, tuple[str, float]]) -> dict[str, Any]:
        items = [i for i in source.values() if i[0] in methods | {"none"}]
        return bootstrap(*arrays(items), threshold, resamples, seed=seed)

    fakes = sorted({m for m, _ in test.values()} - {"none"})
    seen = set(fakes) - {unseen}
    results: dict[str, Any] = {
        "run": run_dir.name,
        "threshold": threshold,
        "videos": {"val": len(val), "test": len(test)},
        "val": measure(seen, val),
        "test_seen_methods": measure(seen, test),
        "per_method": {m: measure({m}, test) for m in fakes},
        "unseen_method": unseen,
    }
    write_json(results, run_dir / RESULTS_FILE)
    write_text(to_markdown(results), run_dir / "video_results.md")
    return results


def to_markdown(results: dict[str, Any]) -> str:
    lines = [
        f"# Video results: {results['run']}",
        "",
        f"One score per video (mean of its face crops). Threshold {results['threshold']:.4f},",
        f"chosen on validation videos. Videos: {results['videos']}. 95% bootstrap intervals.",
        "",
        "| Videos | AUC | EER | Accuracy | Recall on fakes | Real called fake |",
        "|---|---|---|---|---|---|",
    ]
    rows = [("Validation", results["val"]), ("Test, seen methods", results["test_seen_methods"])]
    for method, result in results["per_method"].items():
        note = " (**never seen**)" if method == results["unseen_method"] else ""
        rows.append((f"Test: {method}{note}", result))
    for name, result in rows:
        lines.append(f"| {name} | " + " | ".join(describe(result, m) for m in _METRICS) + " |")
    return "\n".join(lines) + "\n"
