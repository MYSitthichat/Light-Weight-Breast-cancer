"""Build IDC metadata from raw patches (ignores pre-packaged train/val/test split)."""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image

from .paths import to_project_relative

PATIENT_RE = re.compile(r"^(\d+)_idx")
CLASS_NAMES = {0: "IDC-negative", 1: "IDC-positive"}


@dataclass
class IdcScanResult:
    metadata: pd.DataFrame
    bad_images: list[str]
    duplicate_paths: list[str]


def extract_patient_id(filename: str) -> str:
    match = PATIENT_RE.match(filename)
    if not match:
        raise ValueError(f"Cannot extract patient_id from filename: {filename}")
    return match.group(1)


def _verify_image(path_str: str) -> tuple[str, str | None]:
    path = Path(path_str)
    try:
        with Image.open(path) as img:
            img.verify()
        return path_str, None
    except Exception as exc:  # noqa: BLE001
        return path_str, str(exc)


def scan_idc_metadata(idc_root: Path, scan_subdirs: list[str], validate_images: bool = True) -> IdcScanResult:
    rows: list[dict] = []
    bad_images: list[str] = []
    seen_paths: set[str] = set()
    duplicate_paths: list[str] = []
    pending_validation: list[tuple[dict, str]] = []

    for subdir in scan_subdirs:
        for label in (0, 1):
            class_dir = idc_root / subdir / str(label)
            if not class_dir.is_dir():
                continue
            for image_path in sorted(class_dir.glob("*.png")):
                rel = to_project_relative(image_path)
                if rel in seen_paths:
                    duplicate_paths.append(rel)
                    continue
                seen_paths.add(rel)

                try:
                    patient_id = extract_patient_id(image_path.name)
                except ValueError as exc:
                    bad_images.append(f"{rel}\t{exc}")
                    continue

                row = {
                    "image_path": rel,
                    "patient_id": patient_id,
                    "label": label,
                    "class_name": CLASS_NAMES[label],
                    "source_dataset": "IDC",
                    "source_pre_split": subdir,
                }
                if validate_images:
                    pending_validation.append((row, str(image_path.resolve())))
                else:
                    rows.append(row)

    if validate_images and pending_validation:
        with ProcessPoolExecutor() as executor:
            futures = {
                executor.submit(_verify_image, path_str): row
                for row, path_str in pending_validation
            }
            for future in as_completed(futures):
                row = futures[future]
                _path_str, err = future.result()
                rel = row["image_path"]
                if err:
                    bad_images.append(f"{rel}\t{err}")
                else:
                    rows.append(row)

    metadata = pd.DataFrame(rows)
    if metadata.empty:
        raise RuntimeError(f"No IDC images found under {idc_root}")

    return IdcScanResult(metadata=metadata, bad_images=bad_images, duplicate_paths=duplicate_paths)
