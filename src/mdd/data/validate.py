"""Checks a manifest must pass before training, plus a per-generator profile."""

from collections import Counter, defaultdict
from statistics import median
from typing import Any, Literal

from pydantic import ValidationError

from mdd.data.schema import MediaRecord
from mdd.data.settings import ValidationSettings

Level = Literal["error", "warning"]


def _issue(level: Level, check: str, message: str) -> dict[str, str]:
    return {"level": level, "check": check, "message": message}


def _size(record: dict[str, Any]) -> str | None:
    return f"{record['width']}x{record['height']}" if record["width"] else None


def _shape(record: dict[str, Any]) -> str | None:
    if not record["width"]:
        return None
    return "square" if record["width"] == record["height"] else "non-square"


# File properties that should carry no information about the label.
SHORTCUT_FEATURES = {
    "format": lambda r: r["format"],
    "color_mode": lambda r: r["color_mode"],
    "size": _size,
    "shape": _shape,
}


def profile_generators(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per generator ('none' for real images) describing its files."""
    by_generator: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_generator[record["generator"]].append(record)

    rows = []
    for generator, group in sorted(by_generator.items()):
        qualities = [r["jpeg_quality"] for r in group if r["jpeg_quality"] is not None]
        rows.append(
            {
                "generator": generator,
                "label": group[0]["label"],
                "family": group[0]["generator_family"],
                "count": len(group),
                "formats": dict(Counter(r["format"] for r in group)),
                "color_modes": dict(Counter(r["color_mode"] for r in group)),
                "top_sizes": dict(Counter(map(_size, group)).most_common(3)),
                "median_kb": round(median(r["file_size_bytes"] for r in group) / 1024, 1),
                "median_jpeg_quality": median(qualities) if qualities else None,
            }
        )
    return rows


def find_shortcuts(
    records: list[dict[str, Any]], min_share: float, purity: float
) -> list[dict[str, Any]]:
    """File properties whose values almost always belong to one label.

    A detector can learn these instead of real generation traces. A feature
    is 'separating' when every common value is pure, so it alone could
    classify most of the dataset.
    """
    records = [r for r in records if r["decode_ok"]]  # broken files are reported separately
    total = len(records)
    findings = []
    for feature, getter in SHORTCUT_FEATURES.items():
        by_value: dict[Any, Counter[str]] = defaultdict(Counter)
        for record in records:
            by_value[getter(record)][record["label"]] += 1

        pure_values = []
        covered = 0
        for value, labels in by_value.items():
            count = sum(labels.values())
            label, top = labels.most_common(1)[0]
            if count / total >= min_share and top / count >= purity:
                pure_values.append({"value": value, "label": label, "count": count})
                covered += count
        if pure_values:
            findings.append(
                {
                    "feature": feature,
                    "share_of_samples_explained": round(covered / total, 4),
                    "pure_values": sorted(pure_values, key=lambda v: -v["count"])[:10],
                }
            )
    return findings


def validate_manifest(
    records: list[dict[str, Any]], settings: ValidationSettings
) -> dict[str, Any]:
    """Return a report. Any 'error' issue means the manifest must not be used."""
    issues: list[dict[str, str]] = []

    ids = Counter(r["sample_id"] for r in records)
    repeated = [sid for sid, n in ids.items() if n > 1]
    if repeated:
        issues.append(_issue("error", "unique_ids", f"{len(repeated)} repeated sample_id values"))

    invalid = 0
    for record in records:
        try:
            MediaRecord.model_validate(record)
        except ValidationError:
            invalid += 1
    if invalid:
        issues.append(_issue("error", "record_rules", f"{invalid} records break manifest rules"))

    labels = Counter(r["label"] for r in records)
    for label in ("real", "fake"):
        if not labels[label]:
            issues.append(_issue("error", "labels", f"no {label} samples"))

    failed = sum(not r["decode_ok"] for r in records)
    if failed:
        issues.append(
            _issue("warning", "decoding", f"{failed} files do not decode; they will be excluded")
        )

    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        by_split[record["source_split"]][record["label"]] += 1
    for split, counts in sorted(by_split.items()):
        low, high = min(counts["real"], counts["fake"]), max(counts["real"], counts["fake"])
        if low and high / low > settings.max_class_ratio:
            issues.append(_issue("warning", "balance", f"{split}: labels {dict(counts)}"))

    generators = Counter(r["generator"] for r in records if r["label"] == "fake")
    for generator, count in sorted(generators.items()):
        if count < settings.min_samples_per_generator:
            issues.append(_issue("warning", "generator_size", f"{generator}: only {count}"))

    shortcuts = find_shortcuts(records, settings.shortcut_min_share, settings.shortcut_purity)
    for finding in shortcuts:
        issues.append(
            _issue(
                "warning",
                "shortcut",
                f"{finding['feature']} alone predicts the label for "
                f"{finding['share_of_samples_explained']:.1%} of samples",
            )
        )

    return {
        "samples": len(records),
        "passed": not any(i["level"] == "error" for i in issues),
        "issues": issues,
        "by_source_split": {split: dict(counts) for split, counts in sorted(by_split.items())},
        "generators": profile_generators(records),
        "shortcuts": shortcuts,
    }


def to_markdown(report: dict[str, Any], dataset: str) -> str:
    """A readable version of the report, ready to paste into a dataset card."""
    lines = [f"# Validation: {dataset}", "", f"Samples: {report['samples']}  "]
    lines.append(f"Result: {'passed' if report['passed'] else 'FAILED'}")
    lines += ["", "## Issues", ""]
    lines += [f"- **{i['level']}** ({i['check']}): {i['message']}" for i in report["issues"]]
    if not report["issues"]:
        lines.append("None.")
    lines += [
        "",
        "## Generators",
        "",
        "| Generator | Label | Family | Count | Formats | Colour modes | Top sizes "
        "| Median KB | Median JPEG quality |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(counts: dict[Any, int]) -> str:
        return ", ".join(f"{k} {v}" for k, v in counts.items())

    for g in report["generators"]:
        quality = g["median_jpeg_quality"] if g["median_jpeg_quality"] is not None else "-"
        lines.append(
            f"| {g['generator']} | {g['label']} | {g['family']} | {g['count']} "
            f"| {fmt(g['formats'])} | {fmt(g['color_modes'])} | {fmt(g['top_sizes'])} "
            f"| {g['median_kb']} | {quality} |"
        )
    return "\n".join(lines) + "\n"
