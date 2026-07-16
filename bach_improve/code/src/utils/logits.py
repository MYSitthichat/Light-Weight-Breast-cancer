from __future__ import annotations

import torch


def flatten_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits.view(-1)
