"""One table across several runs, for the README and interviews."""

import json
from pathlib import Path
from typing import Any


def _load(run_dir: Path) -> dict[str, Any]:
    results: dict[str, Any] = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    return results


def comparison_table(run_dirs: list[Path]) -> str:
    """Per-generator test AUC per run. Generators held out of training are marked *."""
    runs = [(d.name, _load(d)) for d in run_dirs]
    generators = sorted({g for _, r in runs for g in r["per_generator"]})
    header = ["Run", "Held out", "Test AUC", "Unseen AUC", *generators]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, r in runs:
        unseen = r.get("by_seen", {}).get("unseen")
        cells = [
            name,
            ", ".join(r.get("holdout_families", [])) or "none",
            f"{r['test']['auc']['value']:.4f}",
            f"{unseen['auc']['value']:.4f}" if unseen else "-",
        ]
        for g in generators:
            item = r["per_generator"].get(g)
            if item is None:
                cells.append("-")
            else:
                mark = "" if item.get("seen", True) else "*"
                cells.append(f"{item['auc']['value']:.4f}{mark}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "\\* generator family held out of training: this is an unseen-generator result."]
    return "\n".join(lines) + "\n"
