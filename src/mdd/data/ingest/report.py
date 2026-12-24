"""Summaries written next to each manifest, for audits and the dataset card."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from mdd.data.schema import MediaRecord

MAX_EXAMPLES = 20


@dataclass(frozen=True)
class Rejection:
    """A source row that could not become a manifest record."""

    location: str
    reason: str


@dataclass
class IngestResult:
    dataset: str
    revision: str
    records: list[MediaRecord]
    rejections: list[Rejection]
    rows_read: int
    empty_generators: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


def _counts(values: list[Any]) -> dict[str, int]:
    return {str(key): count for key, count in sorted(Counter(values).items(), key=str)}


def _quality_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    return {"count": len(values), "min": min(values), "median": median(values), "max": max(values)}


def summarise(result: IngestResult) -> dict[str, Any]:
    """Counts that reveal imbalance, shortcuts and problems at a glance."""
    by_label: dict[str, list[MediaRecord]] = defaultdict(list)
    for record in result.records:
        by_label[record.label.value].append(record)

    per_label = {
        label: {
            "count": len(group),
            "formats": _counts([r.format for r in group]),
            "color_modes": _counts([r.color_mode for r in group]),
            "top_sizes": dict(
                Counter(f"{r.width}x{r.height}" for r in group if r.decode_ok).most_common(5)
            ),
            "jpeg_quality": _quality_summary(
                [r.jpeg_quality for r in group if r.jpeg_quality is not None]
            ),
        }
        for label, group in sorted(by_label.items())
    }

    return {
        "dataset": result.dataset,
        "revision": result.revision,
        "started_at": result.started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "rows_read": result.rows_read,
        "records": len(result.records),
        "rejected": len(result.rejections),
        "decode_failures": sum(not r.decode_ok for r in result.records),
        "by_split_and_label": _counts(
            [f"{r.source_split}/{r.label.value}" for r in result.records]
        ),
        "by_generator": _counts([r.generator for r in result.records]),
        "by_family": _counts([r.generator_family for r in result.records]),
        "empty_generator_classes": result.empty_generators,
        "per_label": per_label,
        "rejection_examples": [
            {"location": r.location, "reason": r.reason} for r in result.rejections[:MAX_EXAMPLES]
        ],
    }


def write_report(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
