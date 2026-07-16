from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .paths import PROJECT_ROOT


class PatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        path = PROJECT_ROOT / row["image_path"]
        with Image.open(path) as img:
            image = img.convert("RGB")
        x = self.transform(image)
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, y, str(row.get("image_path", path.name))


def load_fold_split(fold_csv: Path, subset: str) -> pd.DataFrame:
    df = pd.read_csv(fold_csv)
    return df[df["subset"] == subset].copy()
