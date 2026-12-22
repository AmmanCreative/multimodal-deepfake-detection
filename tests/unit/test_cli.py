from pathlib import Path

import pytest

from mdd import cli
from mdd.utils.environment import CheckResult, Status


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text("project_name: demo\nlogging: {json_file: false}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("status", "exit_code"), [(Status.OK, 0), (Status.WARN, 0), (Status.FAIL, 1)]
)
def test_doctor_exit_code(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, status: Status, exit_code: int
) -> None:
    monkeypatch.setattr(cli, "run_checks", lambda _: [CheckResult("GPU", status, "detail")])
    assert cli.main(["--config", str(config_file), "doctor"]) == exit_code


def test_bad_config_gives_a_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--config", str(tmp_path / "missing.yaml"), "doctor"]) == 2
    assert "Cannot read config file" in capsys.readouterr().err
