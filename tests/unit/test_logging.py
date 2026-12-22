import json
from pathlib import Path

from mdd.utils.logging import setup_logging


def test_json_log_keeps_extra_fields_and_exceptions(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "run.jsonl"
    logger = setup_logging("INFO", log_file)
    logger.info("loaded", extra={"files": 3})
    try:
        raise ValueError("broken image")
    except ValueError:
        logger.exception("failed")

    first, second = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert (first["message"], first["files"]) == ("loaded", 3)
    assert "broken image" in second["exception"]


def test_repeated_setup_does_not_duplicate_lines(tmp_path: Path) -> None:
    log_file = tmp_path / "run.jsonl"
    setup_logging("INFO", log_file)
    setup_logging("INFO", log_file).info("once")
    assert len(log_file.read_text().splitlines()) == 1
