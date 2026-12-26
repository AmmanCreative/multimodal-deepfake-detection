"""Experiment tracking: always to a local file, optionally to Weights & Biases."""

import json
import os
from pathlib import Path
from typing import Any, Literal

from mdd.errors import ConfigError


class Tracker:
    def __init__(
        self,
        run_dir: Path,
        project: str,
        name: str,
        config: dict[str, Any],
        mode: Literal["online", "offline", "disabled"],
    ) -> None:
        self.metrics_file = run_dir / "metrics.jsonl"
        self._wandb: Any = None
        if mode == "disabled":
            return
        if mode == "online" and not os.environ.get("WANDB_API_KEY"):
            raise ConfigError(
                "WANDB_API_KEY is not set. Put it in .env, or set tracking.wandb_mode "
                "to 'offline' or 'disabled' in the training config."
            )
        import wandb

        self._wandb = wandb.init(
            project=project, name=name, config=config, dir=str(run_dir), mode=mode
        )

    @property
    def url(self) -> str | None:
        return getattr(self._wandb, "url", None) if self._wandb else None

    def log(self, metrics: dict[str, float], step: int) -> None:
        with self.metrics_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, **metrics}) + "\n")
        if self._wandb:
            self._wandb.log(metrics, step=step)

    def summary(self, values: dict[str, Any]) -> None:
        if self._wandb:
            for key, value in values.items():
                self._wandb.summary[key] = value

    def finish(self) -> None:
        if self._wandb:
            self._wandb.finish()
