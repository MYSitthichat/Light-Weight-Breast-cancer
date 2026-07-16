from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def class_weights_from_labels(labels: np.ndarray | pd.Series) -> torch.Tensor:
    labels = np.asarray(labels, dtype=int)
    n = len(labels)
    weights = []
    for c in (0, 1):
        nc = max(int((labels == c).sum()), 1)
        weights.append(n / (2 * nc))
    return torch.tensor(weights, dtype=torch.float32)


def weighted_bce_loss(weights: torch.Tensor) -> nn.Module:
    return nn.BCEWithLogitsLoss(pos_weight=weights[1] / weights[0])
