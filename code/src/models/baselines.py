from __future__ import annotations

import torch.nn as nn
from torchvision import models


def _squeeze_logits_output(model: nn.Module) -> nn.Module:
    original_forward = model.forward

    def forward(x):
        return original_forward(x).view(-1)

    model.forward = forward  # type: ignore[method-assign]
    return model


class SimpleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.fc(x).squeeze(-1)


def _replace_classifier(model: nn.Module, in_features: int) -> nn.Module:
    model.fc = nn.Linear(in_features, 1)
    return model


def build_baseline(name: str, pretrained: bool = True) -> nn.Module:
    weights = "DEFAULT" if pretrained else None
    if name == "simple_cnn":
        return SimpleCNN()
    if name == "vgg16":
        m = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(4096, 1)
        return _squeeze_logits_output(m)
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        return _squeeze_logits_output(_replace_classifier(m, m.fc.in_features))
    if name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, 1)
        return _squeeze_logits_output(m)
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        return _squeeze_logits_output(m)
    if name == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        return _squeeze_logits_output(m)
    raise ValueError(f"Unknown baseline: {name}")
