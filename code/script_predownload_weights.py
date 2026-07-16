#!/usr/bin/env python3
"""Pre-download torchvision pretrained weights for baseline models B2-B6."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.utils.weights_check import BASELINE_WEIGHTS, download_pretrained_weights, missing_pretrained_weights


def main() -> int:
    keys = list(BASELINE_WEIGHTS)
    missing = missing_pretrained_weights(keys)
    if not missing:
        print("All baseline pretrained weights are already cached.")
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

    print("Done. All baseline weights cached.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
