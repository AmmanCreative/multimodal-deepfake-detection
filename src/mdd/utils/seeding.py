"""Make runs repeatable."""

import importlib.util
import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and, when installed, PyTorch.

    ``deterministic=True`` also asks PyTorch for repeatable GPU operations, which
    is slower. Operations without a repeatable version warn instead of failing.
    """
    random.seed(seed)
    np.random.seed(seed)

    if importlib.util.find_spec("torch") is None:
        return
    if deterministic:
        # CUDA reads this once, so it must be set before the first GPU operation.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import torch

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
