"""Build BACH external-test metadata (no split)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from .paths import to_project_relative

ORIGINAL_TO_BINARY: dict[str, tuple[int, str]] = {
    "Normal": (0, "non-invasive"),
    "Benign": (0, "non-invasive"),
    "InSitu": (0, "non-invasive"),
    "Invasive": (1, "invasive"),
}

# Folder names on disk for each original label
LABEL_FOLDER: dict[str, str] = {
    "Normal": "Normal",
    "Benign": "Benign",
    "InSitu": "InSitu",
    "Invasive": "Invasive",
}


def scan_bach_metadata(photos_root: Path, ground_truth_name: str, validate_images: bool = True) -> tuple[pd.DataFrame, list[str]]:
    gt_path = photos_root / ground_truth_name
    if not gt_path.is_file():
        raise FileNotFoundError(f"BACH ground truth not found: {gt_path}")

    rows: list[dict] = []
    bad_images: list[str] = []

    for line in gt_path.read_text(encoding="utf-8").strip().splitlines():
        if not line.strip():
            continue
        filename, original_label = line.split(",", 1)
        original_label = original_label.strip()
        if original_label not in ORIGINAL_TO_BINARY:
            bad_images.append(f"{filename}\tunknown label: {original_label}")
            continue

        folder = LABEL_FOLDER[original_label]
        image_path = photos_root / folder / filename
        if not image_path.is_file():
            bad_images.append(f"{filename}\tmissing file: {image_path}")
            continue

        if validate_images:
            try:
                with Image.open(image_path) as img:
                    img.verify()
            except Exception as exc:  # noqa: BLE001
                bad_images.append(f"{to_project_relative(image_path)}\t{exc}")
                continue

        binary_label, class_name = ORIGINAL_TO_BINARY[original_label]
        rows.append(
            {
                "image_path": to_project_relative(image_path),
                "original_label": original_label,
                "binary_label": binary_label,
                "class_name": class_name,
                "source_dataset": "BACH",
            }
        )

    metadata = pd.DataFrame(rows)
    if len(metadata) != 400:
        raise RuntimeError(f"Expected 400 BACH images, found {len(metadata)}")

    return metadata, bad_images
