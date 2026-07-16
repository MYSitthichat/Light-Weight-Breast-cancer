from __future__ import annotations

from pathlib import Path

import torch
from torchvision import models

BASELINE_WEIGHTS = {
    "B2": ("vgg16", models.VGG16_Weights.DEFAULT),
    "B3": ("resnet50", models.ResNet50_Weights.DEFAULT),
    "B4": ("densenet121", models.DenseNet121_Weights.DEFAULT),
    "B5": ("efficientnet_b0", models.EfficientNet_B0_Weights.DEFAULT),
    "B6": ("mobilenet_v2", models.MobileNet_V2_Weights.DEFAULT),
}


def _cache_dir() -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints"


def weight_filename(weights_enum) -> str:
    return weights_enum.url.rsplit("/", 1)[-1]


def missing_pretrained_weights(model_keys: list[str]) -> dict[str, str]:
    """Return {model_key: filename} for cached pretrained weights that are missing."""
    cache = _cache_dir()
    missing: dict[str, str] = {}
    for key in model_keys:
        if key not in BASELINE_WEIGHTS:
            continue
        name, weights_enum = BASELINE_WEIGHTS[key]
        fname = weight_filename(weights_enum)
        if not (cache / fname).exists():
            missing[key] = fname
    return missing


def download_pretrained_weights(model_keys: list[str]) -> list[str]:
    """Trigger torchvision download for requested baseline keys. Returns downloaded keys."""
    from ..models.baselines import build_baseline

    downloaded: list[str] = []
    for key in model_keys:
        if key not in BASELINE_WEIGHTS:
            continue
        bname, _ = BASELINE_WEIGHTS[key]
        build_baseline(bname, pretrained=True)
        downloaded.append(key)
    return downloaded
