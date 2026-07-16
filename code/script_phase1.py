#!/usr/bin/env python3
"""
Phase 1 — Prepare IDC/BACH metadata and patient-level five-fold splits.

Does NOT train models, copy images, or split BACH.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.bach_metadata import scan_bach_metadata
from src.idc_metadata import scan_idc_metadata
from src.paths import WORK1_ROOT, load_yaml, resolve_from_work1
from src.splits import assert_no_patient_leakage, create_patient_folds, fold_summary, save_folds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Work1 Phase 1: metadata + patient-level splits")
    parser.add_argument(
        "--config",
        type=Path,
        default=WORK1_ROOT / "configs" / "paths.yaml",
        help="Path to paths.yaml",
    )
    parser.add_argument(
        "--skip-image-validation",
        action="store_true",
        help="Skip PIL verify (faster; not recommended for final run)",
    )
    return parser.parse_args()


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = load_yaml(args.config)
    default_cfg = load_yaml(WORK1_ROOT / "configs" / "work1_default.yaml")

    seed = int(default_cfg.get("random_seed", 42))
    n_folds = int(default_cfg.get("n_outer_folds", 5))
    val_fraction = float(default_cfg.get("val_patient_fraction", 0.15))
    validate_images = not args.skip_image_validation

    metadata_dir = resolve_from_work1(cfg["metadata_dir"])
    splits_dir = resolve_from_work1(cfg["splits_dir"])
    logs_dir = resolve_from_work1(cfg["logs_dir"])
    metadata_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    idc_root = resolve_from_work1(cfg["idc_root"])
    bach_photos_root = resolve_from_work1(cfg["bach_photos_root"])
    idc_scan_subdirs = list(cfg["idc_scan_subdirs"])

    report: list[str] = []
    report.append("Work1 Phase 1 Report")
    report.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    report.append(f"WORK1_ROOT: {WORK1_ROOT}")
    report.append(f"validate_images: {validate_images}")
    report.append("")

    # --- IDC metadata ---
    report.append("=== IDC ===")
    report.append(f"idc_root: {idc_root}")
    report.append("NOTE: Ignoring pre-packaged training/validation/testing assignment.")
    report.append("      Re-splitting by patient_id with StratifiedGroupKFold.")
    report.append("")

    idc_result = scan_idc_metadata(idc_root, idc_scan_subdirs, validate_images=validate_images)
    idc_meta = idc_result.metadata.drop(columns=["source_pre_split"], errors="ignore")
    idc_out = metadata_dir / "idc_metadata.csv"
    idc_meta.to_csv(idc_out, index=False)

    report.append(f"idc_metadata.csv: {idc_out}")
    report.append(f"total patches: {len(idc_meta)}")
    report.append(f"unique patients: {idc_meta['patient_id'].nunique()}")
    report.append(
        "class counts: "
        f"label_0={int((idc_meta['label'] == 0).sum())}, "
        f"label_1={int((idc_meta['label'] == 1).sum())}"
    )
    report.append(f"bad images: {len(idc_result.bad_images)}")
    report.append(f"duplicate paths: {len(idc_result.duplicate_paths)}")
    report.append("")

    if idc_result.bad_images:
        write_lines(logs_dir / "phase1_idc_bad_images.log", idc_result.bad_images)
        report.append(f"IDC bad image log: {logs_dir / 'phase1_idc_bad_images.log'}")
    if idc_result.duplicate_paths:
        write_lines(logs_dir / "phase1_idc_duplicate_paths.log", idc_result.duplicate_paths)

    # --- BACH metadata ---
    report.append("=== BACH (external test only — no split) ===")
    report.append(f"bach_photos_root: {bach_photos_root}")
    bach_meta, bach_bad = scan_bach_metadata(
        bach_photos_root,
        cfg["bach_ground_truth_csv"],
        validate_images=validate_images,
    )
    bach_out = metadata_dir / "bach_external_metadata.csv"
    bach_meta.to_csv(bach_out, index=False)

    report.append(f"bach_external_metadata.csv: {bach_out}")
    report.append(f"total images: {len(bach_meta)}")
    report.append(
        "binary counts: "
        f"non-invasive={int((bach_meta['binary_label'] == 0).sum())}, "
        f"invasive={int((bach_meta['binary_label'] == 1).sum())}"
    )
    report.append(f"bad images: {len(bach_bad)}")
    report.append("")

    if bach_bad:
        write_lines(logs_dir / "phase1_bach_bad_images.log", bach_bad)
        report.append(f"BACH bad image log: {logs_dir / 'phase1_bach_bad_images.log'}")

    # --- Patient-level folds ---
    report.append("=== IDC Patient-level 5-fold splits ===")
    report.append(f"seed: {seed}, n_folds: {n_folds}, val_patient_fraction: {val_fraction}")
    report.append("")

    fold_outputs = create_patient_folds(
        idc_result.metadata,
        n_folds=n_folds,
        val_fraction=val_fraction,
        seed=seed,
    )

    for fold_idx, fold_df in fold_outputs.items():
        assert_no_patient_leakage(fold_df, fold_idx)

    split_paths = save_folds(fold_outputs, splits_dir)
    for p in split_paths:
        report.append(f"written: {p}")

    report.append("")
    for fold_idx, fold_df in fold_outputs.items():
        summary = fold_summary(fold_df)
        report.append(f"--- fold {fold_idx} ---")
        for row in summary["per_subset"]:
            report.append(
                f"  {row['subset']}: patients={row['n_patients']}, patches={row['n_patches']}, "
                f"label_0={row['n_label_0']}, label_1={row['n_label_1']}"
            )
        report.append("")

    # Pre-split leakage warning stats
    if "source_pre_split" in idc_result.metadata.columns:
        report.append("=== Pre-packaged split overlap (informational) ===")
        pre = idc_result.metadata.groupby("patient_id")["source_pre_split"].nunique()
        n_multi = int((pre > 1).sum())
        report.append(f"patients appearing in >1 pre-packaged folder: {n_multi}/{pre.shape[0]}")
        report.append("(These are ignored; all patches reassigned by patient-level fold.)")
        report.append("")

    report_path = logs_dir / "phase1_report.txt"
    write_lines(report_path, report)

    print("\n".join(report))
    print(f"\nReport saved: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
