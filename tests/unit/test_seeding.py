import random

import numpy as np
import pytest

from mdd.utils.seeding import seed_everything


def test_same_seed_gives_same_python_and_numpy_values() -> None:
    seed_everything(7)
    first = (random.random(), np.random.rand(3).tolist())
    seed_everything(7)
    assert (random.random(), np.random.rand(3).tolist()) == first


def test_same_seed_gives_same_torch_values() -> None:
    torch = pytest.importorskip("torch")
    seed_everything(7)
    first = torch.rand(4)
    seed_everything(7)
    assert torch.equal(torch.rand(4), first)
