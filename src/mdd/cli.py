"""Command-line entry point: ``mdd <command>``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mdd import __version__
from mdd.errors import MDDError
from mdd.utils.config import DEFAULT_CONFIG, AppConfig, load_config
from mdd.utils.environment import Status, run_checks
from mdd.utils.logging import setup_logging


def _doctor(config: AppConfig) -> int:
    """Print the machine check. Returns 1 when something must be fixed."""
    results = run_checks(config.paths.data_dir)
    for result in results:
        print(f"[{result.status:<4}] {result.name:<14} {result.detail}")
    failures = [result.name for result in results if result.status is Status.FAIL]
    if failures:
        print(f"\nFix before continuing: {', '.join(failures)}")
        return 1
    print("\nEnvironment is ready.")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mdd", description="Multimodal deepfake detection")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check that this machine can run the project")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        log_file = config.paths.runs_dir / "mdd.jsonl" if config.logging.json_file else None
        logger = setup_logging(config.logging.level, log_file)
        logger.info("command started", extra={"command": args.command, "seed": config.seed})
        # "doctor" is the only command so far; later phases add more here.
        return _doctor(config)
    except MDDError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
