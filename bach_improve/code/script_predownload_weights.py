#!/usr/bin/env python3
"""Pre-download torchvision pretrained weights for baseline models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.utils.weights_check import BASELINE_WEIGHTS, download_pretrained_weights, missing_pretrained_weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predownload baseline ImageNet weights")
    p.add_argument(
        "--models",
        default="B4",
        help="Comma list e.g. B4 or B2,B3,B4 or 'all' (default: B4 for Phase A)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw = args.models.strip().upper()
    if raw == "ALL":
        keys = list(BASELINE_WEIGHTS)
    else:
        keys = [k.strip().upper() for k in raw.split(",") if k.strip()]
        bad = [k for k in keys if k not in BASELINE_WEIGHTS]
        if bad:
            raise SystemExit(f"Unknown baseline keys: {bad}. Choose from {list(BASELINE_WEIGHTS)}")

    missing = missing_pretrained_weights(keys)
    if not missing:
        print(f"All requested weights already cached: {keys}")
        return 0

    print("Missing weights:")
    for key, fname in missing.items():
        print(f"  {key}: {fname}")

    print("Downloading...")
    download_pretrained_weights(list(missing))
    still_missing = missing_pretrained_weights(keys)
    if still_missing:
        print("Still missing after download:")
        for key, fname in still_missing.items():
            print(f"  {key}: {fname}")
        return 1

    print(f"Done. Cached weights for: {keys}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
