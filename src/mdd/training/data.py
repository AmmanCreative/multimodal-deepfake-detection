"""PyTorch datasets over the materialised image files."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mdd.data.settings import PreprocessSettings
from mdd.models.image import IMAGENET_MEAN, IMAGENET_STD
from mdd.preprocessing.image import preprocess, sample_rng
from mdd.preprocessing.perturb import Perturb


class ImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):  # type: ignore[misc]
    """Returns (normalised image, label as float, row index).

    Training draws a fresh random crop, flip and JPEG quality each epoch from a
    generator seeded by (seed, epoch, row), so a run can be repeated exactly.
    Evaluation uses each sample's own fixed generator and a centre crop.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        data_root: Path,
        settings: PreprocessSettings,
        seed: int,
        train: bool,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        perturb: Perturb | None = None,
    ) -> None:
        self.perturb = perturb
        self.rows = rows
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.data_root = data_root
        self.settings = settings
        self.seed = seed
        self.train = train
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[index]
        data = (self.data_root / row["path"]).read_bytes()
        if self.perturb is not None:
            data = self.perturb(data, row["sample_id"])
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, index))
        else:
            rng = sample_rng(self.seed, row["sample_id"])
        image = np.array(preprocess(data, self.settings, rng, self.train).image)
        if self.train and rng.random() < 0.5:
            image = image[:, ::-1]
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255
        label = torch.tensor(float(row["label"] == "fake"))
        return (tensor - self.mean) / self.std, label, index


def make_loader(
    dataset: ImageDataset, batch_size: int, num_workers: int, shuffle_seed: int | None
) -> DataLoader[tuple[torch.Tensor, torch.Tensor, int]]:
    """Shuffle with a seeded generator for training; keep order for evaluation."""
    generator = None
    if shuffle_seed is not None:
        generator = torch.Generator()
        generator.manual_seed(shuffle_seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_seed is not None,
        generator=generator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle_seed is not None,
        # Workers are recreated each epoch so they see the new epoch number.
        persistent_workers=False,
    )


def subsample(rows: list[dict[str, Any]], limit: int | None, seed: int) -> list[dict[str, Any]]:
    """A balanced random subset of real and fake rows, for quick runs."""
    if limit is None or len(rows) <= limit:
        return rows
    rng = np.random.default_rng(seed)
    chosen: list[dict[str, Any]] = []
    for label in ("real", "fake"):
        group = [r for r in rows if r["label"] == label]
        take = min(len(group), limit // 2)
        chosen += [group[i] for i in sorted(rng.choice(len(group), take, replace=False))]
    return sorted(chosen, key=lambda r: r["sample_id"])
