"""Patient-level five-fold splits for IDC (seed=42)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

REQUIRED_COLUMNS = ["image_path", "patient_id", "label", "outer_fold", "subset"]


def _patient_table(metadata: pd.DataFrame) -> pd.DataFrame:
    patients = (
        metadata.groupby("patient_id")
        .agg(
            n_patches=("image_path", "count"),
            n_positive=("label", lambda s: int((s == 1).sum())),
            n_negative=("label", lambda s: int((s == 0).sum())),
        )
        .reset_index()
    )
    patients["patient_label"] = (patients["n_positive"] > 0).astype(int)
    return patients


def create_patient_folds(
    metadata: pd.DataFrame,
    n_folds: int = 5,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[int, pd.DataFrame]:
    patients = _patient_table(metadata)
    patient_ids = patients["patient_id"].to_numpy()
    patient_labels = patients["patient_label"].to_numpy()
    groups = patient_ids

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_outputs: dict[int, pd.DataFrame] = {}

    for fold_idx, (dev_idx, test_idx) in enumerate(sgkf.split(X=np.zeros(len(patients)), y=patient_labels, groups=groups), start=1):
        dev_patients = set(patient_ids[dev_idx])
        test_patients = set(patient_ids[test_idx])

        dev_patient_df = patients[patients["patient_id"].isin(dev_patients)]
        dev_labels = dev_patient_df["patient_label"].to_numpy()
        dev_ids = dev_patient_df["patient_id"].to_numpy()

        if len(dev_ids) < 2:
            raise RuntimeError(f"Fold {fold_idx}: not enough development patients")

        try:
            train_ids, val_ids = train_test_split(
                dev_ids,
                test_size=val_fraction,
                random_state=seed + fold_idx,
                stratify=dev_labels,
            )
        except ValueError:
            train_ids, val_ids = train_test_split(
                dev_ids,
                test_size=val_fraction,
                random_state=seed + fold_idx,
                shuffle=True,
            )

        train_patients = set(train_ids)
        val_patients = set(val_ids)

        assert train_patients.isdisjoint(val_patients)
        assert train_patients.isdisjoint(test_patients)
        assert val_patients.isdisjoint(test_patients)

        fold_meta = metadata.copy()
        fold_meta["outer_fold"] = fold_idx

        def assign_subset(pid: str) -> str:
            if pid in test_patients:
                return "test"
            if pid in val_patients:
                return "validation"
            if pid in train_patients:
                return "train"
            raise KeyError(f"Patient {pid} not assigned in fold {fold_idx}")

        fold_meta["subset"] = fold_meta["patient_id"].map(assign_subset)
        fold_outputs[fold_idx] = fold_meta[
            ["image_path", "patient_id", "label", "outer_fold", "subset"]
        ]

    return fold_outputs


def assert_no_patient_leakage(fold_df: pd.DataFrame, fold_idx: int) -> None:
    for subset_a, subset_b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        pa = set(fold_df.loc[fold_df["subset"] == subset_a, "patient_id"])
        pb = set(fold_df.loc[fold_df["subset"] == subset_b, "patient_id"])
        overlap = pa & pb
        if overlap:
            raise AssertionError(
                f"Fold {fold_idx}: patient overlap between {subset_a} and {subset_b}: {sorted(overlap)[:5]}"
            )


def fold_summary(fold_df: pd.DataFrame) -> dict:
    rows = []
    for subset in ("train", "validation", "test"):
        sub = fold_df[fold_df["subset"] == subset]
        rows.append(
            {
                "subset": subset,
                "n_patients": sub["patient_id"].nunique(),
                "n_patches": len(sub),
                "n_label_0": int((sub["label"] == 0).sum()),
                "n_label_1": int((sub["label"] == 1).sum()),
            }
        )
    return {"per_subset": rows}


def save_folds(fold_outputs: dict[int, pd.DataFrame], splits_dir: Path) -> list[Path]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fold_idx, df in fold_outputs.items():
        out = splits_dir / f"work1_idc_fold_{fold_idx:02d}.csv"
        df.to_csv(out, index=False)
        written.append(out)
    return written
