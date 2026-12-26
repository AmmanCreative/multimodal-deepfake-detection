import os
from pathlib import Path

import pytest

from mdd.utils.env import load_dotenv


def test_dotenv_loads_without_overriding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\nexport FIRST='one'\nSECOND=two\nbroken line\n", encoding="utf-8")
    monkeypatch.delenv("FIRST", raising=False)
    monkeypatch.setenv("SECOND", "already set")
    assert load_dotenv(env) == ["FIRST"]
    assert os.environ["FIRST"] == "one"
    assert os.environ["SECOND"] == "already set"


def test_missing_dotenv_is_fine(tmp_path: Path) -> None:
    assert load_dotenv(tmp_path / ".env") == []
