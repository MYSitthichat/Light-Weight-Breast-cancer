#!/usr/bin/env python3
"""Preflight: how often does Macenko silently fall back? Run before Phase A M1N."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np
import pandas as pd
from PIL import Image

from src.inference.bach_eval import iter_tiles
from src.paths import PROJECT_ROOT, resolve_from_lightweight
from src.stain import _DEFAULT_STAIN, _macenko_matrix, _rgb_od


def status(pil: Image.Image) -> str:
    rgb = np.asarray(pil.convert("RGB"), dtype=np.float64)
    try:
        stain, st = _macenko_matrix(_rgb_od(rgb, 240.0), 1.0, 0.15)
    except Exception:
        return "exception"
    if st == "default_matrix" or np.allclose(stain, _DEFAULT_STAIN):
        return "default_matrix"
    return "ok"


def main() -> int:
    print("Macenko preflight (no GPU training)")
    print("-" * 60)

    split = resolve_from_lightweight("splits") / "work1_idc_fold_01.csv"
    if not split.exists():
        print(f"Missing split: {split}")
        return 1
    df = pd.read_csv(split)
    idc = df[df["subset"] == "train"].sample(min(400, (df["subset"] == "train").sum()), random_state=0)
    counts: dict[str, int] = {}
    for p in idc["image_path"]:
        path = PROJECT_ROOT / p
        if not path.exists():
            counts["missing_file"] = counts.get("missing_file", 0) + 1
            continue
        with Image.open(path) as im:
            s = status(im)
            counts[s] = counts.get(s, 0) + 1
    print(f"IDC 50x50 patches (n={len(idc)}): {counts}")

    meta_path = resolve_from_lightweight("metadata") / "bach_external_metadata.csv"
    if not meta_path.exists():
        print(f"Missing BACH metadata: {meta_path}")
        return 1
    meta = pd.read_csv(meta_path)
    bach_counts: dict[str, int] = {}
    n_tiles = 0
    for p in meta["image_path"].head(5):
        path = PROJECT_ROOT / p
        if not path.exists():
            bach_counts["missing_file"] = bach_counts.get("missing_file", 0) + 1
            continue
        with Image.open(path) as im:
            for _, _, tile in iter_tiles(im.convert("RGB"), 256, 128):
                s = status(tile)
                bach_counts[s] = bach_counts.get(s, 0) + 1
                n_tiles += 1
    print(f"BACH 256x256 tiles (5 images, n_tiles={n_tiles}): {bach_counts}")

    idc_ok = counts.get("ok", 0)
    idc_n = sum(v for k, v in counts.items() if k != "missing_file")
    idc_rate = idc_ok / idc_n if idc_n else 0.0
    bach_ok = bach_counts.get("ok", 0)
    bach_n = sum(v for k, v in bach_counts.items() if k != "missing_file")
    bach_rate = bach_ok / bach_n if bach_n else 0.0

    print("-" * 60)
    print(f"IDC ok-rate={idc_rate:.1%} | BACH tile ok-rate={bach_rate:.1%}")
    if idc_rate < 0.7 or bach_rate < 0.7:
        print("WARNING: Macenko often falls back — M1N may behave like M1. Investigate before Phase A.")
        return 2
    print("OK: Macenko appears to run on the large majority of samples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
