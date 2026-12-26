"""Image classifiers that output one logit: above 0 leans fake."""

from typing import Any

import torch
from torch import nn
from torchvision import models

# Inputs are normalised with ImageNet statistics, matching the pretrained weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_BUILDERS: dict[str, tuple[Any, Any]] = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}


def build_image_model(architecture: str, pretrained: bool) -> nn.Module:
    """A torchvision ResNet with its 1000-class head replaced by a single logit."""
    if architecture not in _BUILDERS:
        raise ValueError(f"unknown architecture {architecture!r}; choose from {sorted(_BUILDERS)}")
    builder, weights = _BUILDERS[architecture]
    model: nn.Module = builder(weights=weights if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    nn.init.zeros_(model.fc.bias)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_device(model: nn.Module, device: torch.device) -> nn.Module:
    # channels_last speeds up convolutions with mixed precision on NVIDIA GPUs.
    return model.to(device=device, memory_format=torch.channels_last)
