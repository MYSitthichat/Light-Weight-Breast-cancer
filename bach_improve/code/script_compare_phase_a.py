#!/usr/bin/env python3
"""Summarize Phase A: V0 (vanilla) vs M1 vs M1N for A0, A2, B4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.paths import EXP_ROOT, LIGHTWEIGHT_ROOT

MODELS = {
    "A0": "A0_no_attention",
    "A2": "A2_eca",
    "B4": "B4_densenet121",
}


def _fmt(v) -> str:
    return " n/a  " if v is None else f"{v:.4f}"


def load_summary(root: Path, model_id: str) -> dict | None:
    path = root / model_id / "summary_metrics.csv"
    if not path.exists():
        rows = []
        for fold in range(1, 6):
            mp = root / model_id / f"fold_{fold:02d}" / "metrics.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            if m.get("smoke_test"):
                continue
            rows.append(m)
        if not rows:
            return None
        out: dict = {"n_folds": len(rows)}
        for split in ("idc_test", "bach_test"):
            for key in ("auc", "mcc", "f1", "accuracy"):
                vals = [
                    r[split][key]
                    for r in rows
                    if split in r and key in r[split] and r[split][key] is not None
                ]
                if vals:
                    out[f"{split}_{key}_mean"] = float(sum(vals) / len(vals))
        return out

    df = pd.read_csv(path)
    out = {"n_folds": int(df["n_folds"].max()) if "n_folds" in df.columns else 5}
    for split in ("idc_test", "bach_test"):
        for metric in ("auc", "mcc", "f1", "accuracy"):
            sub = df[(df["split"] == split) & (df["metric"] == metric)]
            if len(sub):
                out[f"{split}_{metric}_mean"] = float(sub.iloc[0]["mean"])
                out[f"{split}_{metric}_std"] = float(sub.iloc[0]["std"])
    return out


def main() -> int:
    arms = {
        "V0": LIGHTWEIGHT_ROOT / "results",
        "M1": EXP_ROOT / "results" / "M1",
        "M1N": EXP_ROOT / "results" / "M1N",
    }
    rows = []
    print("=" * 88)
    print("Phase A comparison (mean over available folds)")
    print("=" * 88)
    for key, model_id in MODELS.items():
        print(f"\n### {key} ({model_id})")
        v0 = load_summary(arms["V0"], model_id)
        for arm, root in arms.items():
            s = load_summary(root, model_id)
            if s is None:
                print(f"  {arm:4s}: MISSING")
                continue
            idc = s.get("idc_test_auc_mean")
            bach = s.get("bach_test_auc_mean")
            mcc = s.get("bach_test_mcc_mean")
            n = s.get("n_folds")
            delta = None
            if (
                arm != "V0"
                and v0
                and bach is not None
                and v0.get("bach_test_auc_mean") is not None
            ):
                delta = bach - v0["bach_test_auc_mean"]
            line = (
                f"  {arm:4s}: n={n} IDC_AUC={_fmt(idc)} "
                f"BACH_AUC={_fmt(bach)} BACH_MCC={_fmt(mcc)}"
            )
            if delta is not None:
                line += f"  dBACH_vs_V0={delta:+.4f}"
            print(line)
            rows.append(
                {
                    "model": key,
                    "model_id": model_id,
                    "arm": arm,
                    "n_folds": n,
                    "idc_auc": idc,
                    "bach_auc": bach,
                    "bach_mcc": mcc,
                    "delta_bach_vs_v0": delta,
                }
            )

    out_csv = EXP_ROOT / "results" / "phase_a_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    # Post-hoc error analysis (NOT a selection criterion / NOT part of the locked gate):
    # In-situ carcinoma is labeled non-invasive, so high scores are expected.
    print("\n" + "=" * 88)
    print("Post-hoc diagnostic: mean P(invasive) by TRUE BACH class")
    print("(n=Normal, b=Benign, is=InSitu, iv=Invasive — NOT used for model selection)")
    print("=" * 88)
    diag = []
    for arm, root in arms.items():
        for key, model_id in MODELS.items():
            fs = sorted((root / model_id).glob("fold_*/bach_image_predictions.csv"))
            # skip smoke folds
            usable = []
            for f in fs:
                mp = f.parent / "metrics.json"
                if mp.exists():
                    try:
                        if json.loads(mp.read_text(encoding="utf-8")).get("smoke_test"):
                            continue
                    except Exception:
                        pass
                usable.append(f)
            if not usable:
                continue
            d = pd.concat([pd.read_csv(f) for f in usable], ignore_index=True)
            d["cls"] = d["sample_id"].astype(str).str.extract(r"^(is|iv|n|b)", expand=False)
            g = d.groupby("cls")["y_prob"].mean()
            row = {
                "arm": arm,
                "model": key,
                "n": len(d),
                "Normal": float(g["n"]) if "n" in g.index else None,
                "Benign": float(g["b"]) if "b" in g.index else None,
                "InSitu": float(g["is"]) if "is" in g.index else None,
                "Invasive": float(g["iv"]) if "iv" in g.index else None,
            }
            diag.append(row)
            print(
                f"  {arm:4s} {key:3s}: "
                f"Normal={_fmt(row['Normal'])} Benign={_fmt(row['Benign'])} "
                f"InSitu={_fmt(row['InSitu'])} Invasive={_fmt(row['Invasive'])}"
            )
    if diag:
        diag_path = EXP_ROOT / "results" / "phase_a_bach_by_class.csv"
        pd.DataFrame(diag).to_csv(diag_path, index=False)
        print(f"Wrote {diag_path}")

    print("\n" + "=" * 88)
    print(f"Wrote {out_csv}")
    print("Gate hint: BACH AUC>=0.70, MCC>0, dBACH>=+0.10, IDC AUC>=0.90")
    print("Note: InSitu labeled as 0 may cap AUC; see by-class diagnostic above.")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
