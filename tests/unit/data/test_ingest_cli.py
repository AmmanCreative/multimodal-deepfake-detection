import json
from collections.abc import Callable
from pathlib import Path

import pytest

from mdd import cli


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        f"project_name: demo\npaths: {{data_dir: {tmp_path / 'data'}, runs_dir: {tmp_path}}}\n"
        "logging: {json_file: false}\n",
        encoding="utf-8",
    )
    return path


def test_ingest_writes_manifest_and_report(
    make_tiny_genimage: Callable[..., Path],
    config_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_tiny_genimage()
    args = ["--config", str(config_file), "ingest", "tiny_genimage", "--workers", "1"]
    assert cli.main(args) == 0

    manifests = tmp_path / "data" / "processed" / "manifests"
    report = json.loads((manifests / "tiny_genimage.report.json").read_text())
    assert report["records"] == 5
    assert "Generator classes with no samples: ['SD14']" in capsys.readouterr().out

    assert cli.main(args) == 2  # refuses to overwrite
    assert cli.main([*args, "--force"]) == 0


def test_smoke_run_uses_a_separate_file(
    make_tiny_genimage: Callable[..., Path], config_file: Path, tmp_path: Path
) -> None:
    make_tiny_genimage()
    args = ["--config", str(config_file), "ingest", "tiny_genimage", "--limit-per-shard", "1"]
    assert cli.main([*args, "--workers", "1"]) == 0
    assert (tmp_path / "data" / "processed" / "manifests" / "tiny_genimage.smoke.parquet").exists()


def test_registry_command(capsys: pytest.CaptureFixture[str], config_file: Path) -> None:
    assert cli.main(["--config", str(config_file), "registry"]) == 0
    assert "tiny_genimage" in capsys.readouterr().out
