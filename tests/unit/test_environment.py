import shutil
from pathlib import Path

import pytest

from mdd.utils import environment
from mdd.utils.environment import Status


def test_missing_tool_fails_with_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    result = environment.check_tool("ffmpeg")
    assert result.status is Status.FAIL
    assert "apt install ffmpeg" in result.detail


def test_data_dir_that_does_not_exist_yet_is_handled(tmp_path: Path) -> None:
    results = environment.check_data_dir(tmp_path / "not" / "created")
    assert [result.name for result in results] == ["Disk"]


def test_windows_drive_triggers_a_warning() -> None:
    results = environment.check_data_dir(Path("/mnt/d/data"))
    assert results[-1].name == "Data location"
    assert results[-1].status is Status.WARN


@pytest.mark.gpu
def test_gpu_can_run_a_training_step() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    assert environment.check_gpu().status is Status.OK
