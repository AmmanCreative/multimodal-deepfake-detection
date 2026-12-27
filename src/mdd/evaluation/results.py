"""Turn scores into the results files every run writes, whatever the model.

Used by both fine-tuned networks and linear probes, so their numbers are
computed and reported in exactly the same way.
"""

from pathlib import Path
from typing import Any

import pyarrow as pa

from mdd.evaluation.metrics import bootstrap, choose_threshold, describe
from mdd.utils.io import write_json, write_parquet, write_text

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


def _labels(rows: list[dict[str, Any]]) -> list[int]:
    return [int(r["label"] == "fake") for r in rows]


def compute_results(
    rows: dict[str, list[dict[str, Any]]],
    scores: dict[str, list[float]],
    holdout_families: tuple[str, ...],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Metrics on val and test, with the threshold frozen on val first."""
    threshold = choose_threshold(_labels(rows["val"]), scores["val"])
    results: dict[str, Any] = {
        "threshold": {"value": threshold.value, "method": threshold.method},
        "holdout_families": list(holdout_families),
        "samples": {split: len(rows[split]) for split in ("val", "test")},
        "val": bootstrap(
            _labels(rows["val"]), scores["val"], threshold.value, resamples, seed=seed
        ),
        "test": bootstrap(
            _labels(rows["test"]), scores["test"], threshold.value, resamples, seed=seed
        ),
    }

    test_rows, test_scores = rows["test"], scores["test"]
    real = [i for i, r in enumerate(test_rows) if r["label"] == "real"]

    def against_real(fake: list[int]) -> dict[str, Any]:
        chosen = real + fake
        return bootstrap(
            [int(test_rows[i]["label"] == "fake") for i in chosen],
            [test_scores[i] for i in chosen],
            threshold.value,
            resamples,
            seed=seed,
        )

    per_generator = {}
    for generator in sorted({r["generator"] for r in test_rows if r["label"] == "fake"}):
        fake = [i for i, r in enumerate(test_rows) if r["generator"] == generator]
        family = test_rows[fake[0]]["generator_family"]
        per_generator[generator] = {
            **against_real(fake),
            "family": family,
            "seen": family not in holdout_families,
        }
    results["per_generator"] = per_generator

    groups = {"seen": [], "unseen": []}  # type: dict[str, list[int]]
    for i, r in enumerate(test_rows):
        if r["label"] == "fake":
            groups["unseen" if r["generator_family"] in holdout_families else "seen"].append(i)
    results["by_seen"] = {name: against_real(idx) for name, idx in groups.items() if idx}
    return results


def to_markdown(results: dict[str, Any], title: str, lines_before: list[str]) -> str:
    lines = [f"# Results: {title}", "", *lines_before]
    holdout = results["holdout_families"]
    lines += [
        f"Threshold: {results['threshold']['value']:.4f}, chosen on validation "
        f"({results['threshold']['method']})  ",
        f"Held-out families: {', '.join(holdout) if holdout else 'none'}  ",
        f"Test samples: {results['samples']['test']}; 95% bootstrap intervals in brackets.",
        "",
        "| Metric | Validation | Test |",
        "|---|---|---|",
    ]
    lines += [
        f"| {m} | {describe(results['val'], m)} | {describe(results['test'], m)} |" for m in METRICS
    ]
    if len(results["by_seen"]) > 1:
        lines += ["", "## Test AUC: generators seen vs not seen in training", ""]
        lines += ["| Fakes | AUC |", "|---|---|"]
        lines += [f"| {k} | {describe(v, 'auc')} |" for k, v in results["by_seen"].items()]
    lines += ["", "## Test AUC per generator (real images vs that generator)", ""]
    lines += ["| Generator | Family | Seen in training | AUC | Recall at threshold |"]
    lines += ["|---|---|---|---|---|"]
    for generator, r in results["per_generator"].items():
        lines.append(
            f"| {generator} | {r['family']} | {'yes' if r['seen'] else '**no**'} "
            f"| {describe(r, 'auc')} | {describe(r, 'recall')} |"
        )
    baseline = results.get("baseline")
    if baseline:
        lines += [
            "",
            f"File-property baseline (no pixels): test AUC {baseline['test_auc']} "
            f"from `{baseline['source']}`.",
        ]
    return "\n".join(lines) + "\n"


def write_results(
    run_dir: Path,
    results: dict[str, Any],
    rows: dict[str, list[dict[str, Any]]],
    scores: dict[str, list[float]],
    markdown: str,
) -> None:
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
    write_text(markdown, run_dir / "results.md")
