"""Check that this machine can run the project."""

import importlib.util
import shutil
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import psutil

GIB = 1024**3
MIN_FREE_DISK_GIB = 50
MIN_RAM_GIB = 10
MIN_VRAM_GIB = 5.5


class Status(StrEnum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str


def check_python() -> CheckResult:
    version = ".".join(map(str, sys.version_info[:3]))
    status = Status.OK if sys.version_info[:2] == (3, 12) else Status.FAIL
    return CheckResult("Python", status, f"{version} (project needs 3.12)")


def check_tool(name: str) -> CheckResult:
    location = shutil.which(name)
    if location is None:
        return CheckResult(name, Status.FAIL, f"not found; run: sudo apt install {name}")
    return CheckResult(name, Status.OK, location)


def check_ram() -> CheckResult:
    total = psutil.virtual_memory().total / GIB
    status = Status.OK if total >= MIN_RAM_GIB else Status.WARN
    hint = "" if status is Status.OK else "; raise 'memory' in .wslconfig"
    return CheckResult("RAM", status, f"{total:.1f} GiB visible{hint}")


def check_data_dir(data_dir: Path) -> list[CheckResult]:
    """Check free space and warn about the slow Windows-drive bridge in WSL."""
    existing = data_dir
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free / GIB
    results = [
        CheckResult(
            "Disk",
            Status.OK if free >= MIN_FREE_DISK_GIB else Status.WARN,
            f"{free:.0f} GiB free for {data_dir}",
        )
    ]
    parts = data_dir.parts
    if len(parts) > 2 and parts[1] == "mnt" and len(parts[2]) == 1:
        results.append(
            CheckResult(
                "Data location", Status.WARN, "on a Windows drive, which is slow for small files"
            )
        )
    return results


def check_gpu() -> CheckResult:
    """Run a small mixed-precision training step, not just an availability check."""
    if importlib.util.find_spec("torch") is None:
        return CheckResult("GPU", Status.FAIL, "PyTorch missing; run: make setup")

    import torch

    if not torch.cuda.is_available():
        return CheckResult("GPU", Status.FAIL, f"torch {torch.__version__} cannot see a CUDA GPU")

    try:
        device = torch.device("cuda")
        model = torch.nn.Conv2d(3, 8, 3).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(torch.randn(2, 3, 64, 64, device=device)).float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize()
        properties = torch.cuda.get_device_properties(device)
    except RuntimeError as exc:
        return CheckResult("GPU", Status.FAIL, f"test training step failed: {exc}")

    vram = properties.total_memory / GIB
    status = Status.OK if vram >= MIN_VRAM_GIB else Status.WARN
    detail = (
        f"{properties.name}, {vram:.1f} GiB, torch {torch.__version__}, CUDA {torch.version.cuda}"
    )
    return CheckResult("GPU", status, detail)


def run_checks(data_dir: Path) -> list[CheckResult]:
    return [
        check_python(),
        check_tool("git"),
        check_tool("ffmpeg"),
        check_ram(),
        *check_data_dir(data_dir),
        check_gpu(),
    ]
