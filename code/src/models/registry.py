from __future__ import annotations

from dataclasses import dataclass

from .baselines import build_baseline
from .lightweight import LightweightCNN

ATTENTION_MAP = {
    "A0": "none",
    "A1": "se",
    "A2": "eca",
    "A3": "spatial",
    "A4": "cbam",
    "A5": "simam",
}

BASELINE_MAP = {
    "B1": "simple_cnn",
    "B2": "vgg16",
    "B3": "resnet50",
    "B4": "densenet121",
    "B5": "efficientnet_b0",
    "B6": "mobilenet_v2",
}


@dataclass
class ModelSpec:
    model_id: str
    family: str  # proposed | baseline
    input_size: int
    display_name: str


MODEL_REGISTRY: dict[str, ModelSpec] = {}
for aid, attn in ATTENTION_MAP.items():
    MODEL_REGISTRY[aid] = ModelSpec(
        model_id=f"{aid}_{'no_attention' if aid == 'A0' else attn}",
        family="proposed",
        input_size=64,
        display_name=f"Proposed-{aid}",
    )
for bid, bname in BASELINE_MAP.items():
    MODEL_REGISTRY[bid] = ModelSpec(
        model_id=f"{bid}_{bname}",
        family="baseline",
        input_size=224,
        display_name=bname,
    )


def build_model(model_key: str) -> tuple[object, ModelSpec]:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key}. Choose from {list(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[model_key]
    if spec.family == "proposed":
        attn = ATTENTION_MAP[model_key]
        return LightweightCNN(attention=attn), spec
    bname = BASELINE_MAP[model_key]
    return build_baseline(bname, pretrained=True), spec


def all_model_keys() -> list[str]:
    return list(MODEL_REGISTRY.keys())
