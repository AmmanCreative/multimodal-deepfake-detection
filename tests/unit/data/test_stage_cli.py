import re
from collections.abc import Callable
from pathlib import Path

import pytest

from mdd import cli
from tests.unit.data.test_pipeline import many


def test_all_stages_from_the_command_line(
    make_tiny_genimage: Callable[..., Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_tiny_genimage(
        train=[*many(0, 20, 0, 0, "JPEG"), *many(100, 20, 1, 1)],
        validation=[*many(200, 6, 0, 0, "JPEG"), *many(300, 6, 1, 1)],
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        f"project_name: demo\npaths: {{data_dir: {tmp_path / 'data'}, runs_dir: {tmp_path}}}\n"
        "logging: {json_file: false}\n",
        encoding="utf-8",
    )
    data_config = tmp_path / "data.yaml"
    data_config.write_text("audit: {processed_samples_per_split: 10}\n", encoding="utf-8")
    base = ["--config", str(config)]

    assert cli.main([*base, "ingest", "tiny_genimage", "--workers", "1"]) == 0
    stage = ["tiny_genimage", "--data-config", str(data_config)]
    assert cli.main([*base, "validate", *stage]) == 0
    assert cli.main([*base, "dedup", *stage, "--workers", "1"]) == 0
    assert cli.main([*base, "split", *stage]) == 0
    assert cli.main([*base, "audit", *stage]) == 0

    output = capsys.readouterr().out
    assert "Leakage check passed." in output
    assert re.search(r"raw_files\s+test\s+AUC 1\.0", output)
    assert "after_preprocessing_aligned" in output
