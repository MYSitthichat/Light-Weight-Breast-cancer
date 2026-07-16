from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


METRIC_KEYS = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1",
    "mcc",
    "auc",
]


def _is_smoke_fold(fold_dir: Path) -> bool:
    metrics_path = fold_dir / "metrics.json"
    if not metrics_path.exists():
        return False
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(data.get("smoke_test"))


def _load_fold_metrics(model_dir: Path) -> list[dict]:
    rows = []
    for fold_dir in sorted(model_dir.glob("fold_*")):
        metrics_path = fold_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        if data.get("smoke_test"):
            continue
        rows.append(data)
    return rows


def aggregate_model_summaries(model_dir: Path) -> bool:
    """Build summary_*.csv/json under results/{model_id}/ when fold outputs exist."""
    fold_dirs = sorted(model_dir.glob("fold_*"))
    if not fold_dirs:
        return False

    metric_rows = _load_fold_metrics(model_dir)
    if not metric_rows:
        return False

    summary_rows = []
    for split in ("idc_test", "bach_test"):
        for key in METRIC_KEYS:
            vals = [r[split].get(key) for r in metric_rows if split in r]
            vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
            if not vals:
                continue
            summary_rows.append(
                {
                    "split": split,
                    "metric": key,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "n_folds": len(vals),
                }
            )
    pd.DataFrame(summary_rows).to_csv(model_dir / "summary_metrics.csv", index=False)

    idc_preds = []
    bach_preds = []
    idc_rocs = []
    bach_rocs = []
    histories = []
    timings = []

    for fold_dir in fold_dirs:
        if _is_smoke_fold(fold_dir):
            continue
        fold = int(fold_dir.name.split("_")[1])
        for name, bucket in (
            ("idc_test_predictions.csv", idc_preds),
            ("bach_image_predictions.csv", bach_preds),
            ("roc_idc_test.csv", idc_rocs),
            ("roc_bach_test.csv", bach_rocs),
            ("train_history.csv", histories),
        ):
            path = fold_dir / name
            if path.exists():
                df = pd.read_csv(path)
                df["fold"] = fold
                bucket.append(df)
        timing_path = fold_dir / "timing.json"
        if timing_path.exists():
            t = json.loads(timing_path.read_text(encoding="utf-8"))
            if t.get("smoke_test"):
                continue
            timings.append(t)

    if idc_preds:
        pd.concat(idc_preds, ignore_index=True).to_csv(model_dir / "summary_predictions_idc.csv", index=False)
    if bach_preds:
        pd.concat(bach_preds, ignore_index=True).to_csv(model_dir / "summary_predictions_bach.csv", index=False)
    if idc_rocs:
        pd.concat(idc_rocs, ignore_index=True).to_csv(model_dir / "summary_roc_idc.csv", index=False)
    if bach_rocs:
        pd.concat(bach_rocs, ignore_index=True).to_csv(model_dir / "summary_roc_bach.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(model_dir / "summary_train_history.csv", index=False)

    if timings:
        timing_summary = {
            "model_id": model_dir.name,
            "n_folds": len(timings),
            "total_train_seconds": float(sum(t.get("train_seconds", 0) for t in timings)),
            "total_eval_seconds": float(
                sum(t.get("idc_eval_seconds", 0) + t.get("bach_eval_seconds", 0) for t in timings)
            ),
            "total_seconds": float(sum(t.get("total_fold_seconds", 0) for t in timings)),
            "mean_seconds_per_fold": float(np.mean([t.get("total_fold_seconds", 0) for t in timings])),
        }
        (model_dir / "timing_summary.json").write_text(
            json.dumps(timing_summary, indent=2), encoding="utf-8"
        )

    return True
