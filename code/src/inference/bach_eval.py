from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ..paths import PROJECT_ROOT
from ..utils.logits import flatten_logits
from ..transforms import get_baseline_transforms, get_proposed_transforms


def _tissue_mask(arr: np.ndarray, threshold: int = 220) -> np.ndarray:
    rgb = arr[..., :3].astype(np.float32)
    brightness = rgb.mean(axis=2)
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    saturation = (maxc - minc) / (maxc + 1e-6)
    return (brightness < threshold) | (saturation > 0.08)


def iter_tiles(image: Image.Image, tile_size: int, stride: int):
    arr = np.array(image.convert("RGB"))
    mask = _tissue_mask(arr)
    h, w = arr.shape[:2]
    for y in range(0, max(h - tile_size + 1, 1), stride):
        for x in range(0, max(w - tile_size + 1, 1), stride):
            tile_mask = mask[y : y + tile_size, x : x + tile_size]
            if tile_mask.mean() < 0.2:
                continue
            tile = image.crop((x, y, x + tile_size, y + tile_size))
            yield x, y, tile


@torch.no_grad()
def run_bach_external(
    model: torch.nn.Module,
    device: torch.device,
    bach_meta: pd.DataFrame,
    input_size: int,
    family: str,
    tile_size: int = 256,
    stride: int = 128,
    batch_size: int = 32,
    max_images: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    transform = (
        get_proposed_transforms(input_size, train=False)
        if family == "proposed"
        else get_baseline_transforms(input_size, train=False)
    )

    meta = bach_meta if max_images is None else bach_meta.head(max_images)
    image_rows = []
    tile_rows = []

    for _, row in meta.iterrows():
        path = PROJECT_ROOT / row["image_path"]
        y_true = int(row["binary_label"])
        image_id = Path(row["image_path"]).name
        with Image.open(path) as img:
            img = img.convert("RGB")
            tiles = list(iter_tiles(img, tile_size, stride))
            if not tiles:
                tiles = [(0, 0, img)]

            probs = []
            batch_tensors = []
            batch_meta = []
            for tile_id, (x, y, tile) in enumerate(tiles):
                batch_tensors.append(transform(tile))
                batch_meta.append((tile_id, x, y))
                if len(batch_tensors) == batch_size:
                    xb = torch.stack(batch_tensors).to(device)
                    logits = flatten_logits(model(xb))
                    pb = torch.sigmoid(logits).cpu().numpy().tolist()
                    for (tid, tx, ty), p in zip(batch_meta, pb):
                        probs.append(p)
                        tile_rows.append(
                            {
                                "image_id": image_id,
                                "tile_id": tid,
                                "tile_x": tx,
                                "tile_y": ty,
                                "y_true": y_true,
                                "y_prob": float(p),
                            }
                        )
                    batch_tensors, batch_meta = [], []

            if batch_tensors:
                xb = torch.stack(batch_tensors).to(device)
                logits = flatten_logits(model(xb))
                pb = torch.sigmoid(logits).cpu().numpy().tolist()
                for (tid, tx, ty), p in zip(batch_meta, pb):
                    probs.append(p)
                    tile_rows.append(
                        {
                            "image_id": image_id,
                            "tile_id": tid,
                            "tile_x": tx,
                            "tile_y": ty,
                            "y_true": y_true,
                            "y_prob": float(p),
                        }
                    )

        image_prob = float(np.mean(probs)) if probs else 0.0
        image_rows.append(
            {
                "sample_id": image_id,
                "y_true": y_true,
                "y_prob": image_prob,
                "y_pred": int(image_prob >= 0.5),
            }
        )

    return pd.DataFrame(image_rows), pd.DataFrame(tile_rows)
