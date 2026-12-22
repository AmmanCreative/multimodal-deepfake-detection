from pathlib import Path

import pytest

from mdd.errors import ConfigError
from mdd.utils.config import DATA_DIR_ENV, load_config


@pytest.fixture(autouse=True)
def _no_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_config_is_valid() -> None:
    config = load_config()
    assert config.seed == 42
    assert config.paths.data_dir.is_absolute()


def test_environment_variable_overrides_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "elsewhere"))
    assert load_config().paths.data_dir == tmp_path / "elsewhere"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "project_name: [unclosed",
        "project_name: demo\nsede: 1",
        "project_name: demo\nseed: -1",
        "project_name: demo\nlogging: {level: LOUD}",
    ],
    ids=["empty", "bad-yaml", "typo-key", "negative-seed", "bad-level"],
)
def test_invalid_config_is_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, text))


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Cannot read"):
        load_config(tmp_path / "missing.yaml")
