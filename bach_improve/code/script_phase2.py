#!/usr/bin/env python3
"""Phase 2 for bach_improve — M1 / M1N arms. Writes under bach_improve/results/{ARM}/."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from src.datasets import PatchDataset, load_fold_split
from src.inference.bach_eval import run_bach_external
from src.models.registry import MODEL_REGISTRY, all_model_keys, build_model
from src.paths import EXP_ROOT, LIGHTWEIGHT_ROOT, load_yaml, resolve_from_lightweight
from src.train.trainer import Trainer, evaluate_predictions, save_metrics_json
from src.transforms import get_transforms
from src.utils.efficiency import build_model_profile, save_json
from src.utils.seed import set_seed
from src.utils.summarize import aggregate_model_summaries
from src.utils.weights_check import download_pretrained_weights, missing_pretrained_weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BACH-improve Phase 2 (M1 / M1N)")
    p.add_argument("--model", default="A0", help="Model key e.g. A0, B4, or 'all'")
    p.add_argument(
        "--fold",
        default="all",
        help="Outer fold 1-5, comma list e.g. 1,2,3, or 'all'",
    )
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--progress-bar", action="store_true")
    p.add_argument("--download-weights", action="store_true")
    p.add_argument("--skip-weights-check", action="store_true")
    p.add_argument(
        "--aug-pack",
        default="m1",
        choices=["m1", "m1n"],
        help="m1=strong aug; m1n=m1+Macenko stain-norm",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers (default: 8 on CUDA, 0 on CPU)",
    )
    return p.parse_args()


def resolve_folds(fold_arg: str) -> list[int]:
    raw = str(fold_arg).strip().lower()
    if raw == "all":
        return list(range(1, 6))
    folds = []
    for part in raw.split(","):
        fold = int(part.strip())
        if fold < 1 or fold > 5:
            raise SystemExit("fold must be 1..5, comma-list, or 'all'")
        folds.append(fold)
    return folds


def arm_name(aug_pack: str) -> str:
    return "M1N" if aug_pack.lower() == "m1n" else "M1"


def results_root(aug_pack: str) -> Path:
    return EXP_ROOT / "results" / arm_name(aug_pack)


def fold_dir(aug_pack: str, model_id: str, fold: int) -> Path:
    return results_root(aug_pack) / model_id / f"fold_{fold:02d}"


FOLD_ARTIFACTS = (
    "best.ckpt",
    "metrics.json",
    "timing.json",
    "train_history.csv",
    "idc_test_predictions.csv",
    "bach_image_predictions.csv",
    "roc_idc_test.csv",
    "roc_bach_test.csv",
)


def is_complete(out_dir: Path) -> bool:
    """True only for a finished *full* fold — smoke-test artifacts must not skip resume."""
    if not all((out_dir / name).exists() for name in FOLD_ARTIFACTS):
        return False
    try:
        meta = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("smoke_test"):
        return False
    return True


def run_single(model_key: str, fold: int, args: argparse.Namespace, cfg: dict, bach_cfg: dict) -> None:
    set_seed(int(cfg.get("random_seed", 42)))
    model, spec = build_model(model_key)
    out_dir = fold_dir(args.aug_pack, spec.model_id, fold)

    if args.resume and is_complete(out_dir):
        print(f"[skip] {arm_name(args.aug_pack)} {spec.model_id} fold {fold} already complete")
        return

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(
        f"Device: {device} | Arm: {arm_name(args.aug_pack)} | "
        f"Model: {model_key} ({spec.model_id}) | Fold: {fold}"
    )

    split_csv = resolve_from_lightweight(cfg["splits_dir"]) / f"work1_idc_fold_{fold:02d}.csv"
    if not split_csv.exists():
        raise SystemExit(f"Missing split file: {split_csv}")
    train_df = load_fold_split(split_csv, "train")
    val_df = load_fold_split(split_csv, "validation")
    test_df = load_fold_split(split_csv, "test")

    t_train = get_transforms(spec.family, spec.input_size, train=True, aug_pack=args.aug_pack)
    t_eval = get_transforms(spec.family, spec.input_size, train=False, aug_pack=args.aug_pack)

    batch_size = args.batch_size or int(cfg.get("batch_size", 32))
    if args.num_workers is not None:
        num_workers = args.num_workers
    else:
        num_workers = 0 if device.type == "cpu" else 8

    train_loader = DataLoader(
        PatchDataset(train_df, t_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        PatchDataset(val_df, t_eval),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        PatchDataset(test_df, t_eval),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    max_epochs = args.epochs if args.epochs is not None else int(cfg.get("max_epochs", 50))
    max_train_batches = 15 if args.smoke_test else None
    max_val_batches = 5 if args.smoke_test else None
    max_test_batches = 5 if args.smoke_test else None
    max_bach_images = 3 if args.smoke_test else None

    trainer = Trainer(
        model=model,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=float(cfg.get("learning_rate", 1e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        max_epochs=max_epochs,
        patience=int(cfg.get("early_stopping_patience", 10)),
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
        show_progress=args.progress_bar,
        train_labels=train_df["label"].to_numpy(),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    t_train_start = time.time()
    train_info = trainer.fit()
    train_seconds = time.time() - t_train_start

    ckpt_path = out_dir / "best.ckpt"
    trainer.save_checkpoint(ckpt_path)
    trainer.save_history(out_dir / "train_history.csv")

    t_idc = time.time()
    idc_pred = trainer.predict_loader(test_loader, max_batches=max_test_batches)
    idc_pred["fold"] = fold
    idc_pred.to_csv(out_dir / "idc_test_predictions.csv", index=False)
    idc_eval = evaluate_predictions(idc_pred, fold)
    idc_eval["roc_df"].to_csv(out_dir / "roc_idc_test.csv", index=False)
    idc_eval_seconds = time.time() - t_idc

    bach_meta_path = resolve_from_lightweight(cfg["metadata_dir"]) / "bach_external_metadata.csv"
    if not bach_meta_path.exists():
        raise SystemExit(f"Missing BACH metadata: {bach_meta_path}")
    bach_meta = pd.read_csv(bach_meta_path)
    t_bach = time.time()
    bach_img_pred, bach_tile_pred = run_bach_external(
        model=trainer.model,
        device=device,
        bach_meta=bach_meta,
        input_size=spec.input_size,
        family=spec.family,
        tile_size=int(bach_cfg.get("tile_size_px", 256)),
        stride=int(bach_cfg.get("stride_px", 128)),
        batch_size=batch_size,
        max_images=max_bach_images,
        aug_pack=args.aug_pack,
    )
    bach_img_pred["fold"] = fold
    bach_tile_pred["fold"] = fold
    bach_img_pred.to_csv(out_dir / "bach_image_predictions.csv", index=False)
    bach_tile_pred.to_csv(out_dir / "bach_tile_predictions.csv", index=False)
    bach_eval = evaluate_predictions(bach_img_pred, fold)
    bach_eval["roc_df"].to_csv(out_dir / "roc_bach_test.csv", index=False)
    bach_eval_seconds = time.time() - t_bach

    metrics = {
        "model_id": spec.model_id,
        "model_key": model_key,
        "fold": fold,
        "aug_pack": args.aug_pack,
        "arm": arm_name(args.aug_pack),
        "smoke_test": args.smoke_test,
        "epochs_configured": max_epochs,
        "idc_test": idc_eval["metrics"],
        "bach_test": bach_eval["metrics"],
    }
    save_metrics_json(out_dir / "metrics.json", metrics)

    timing = {
        "fold": fold,
        "aug_pack": args.aug_pack,
        "arm": arm_name(args.aug_pack),
        "train_seconds": train_seconds,
        "idc_eval_seconds": idc_eval_seconds,
        "bach_eval_seconds": bach_eval_seconds,
        "total_fold_seconds": train_seconds + idc_eval_seconds + bach_eval_seconds,
        "epochs_completed": train_info.get("epochs_completed", max_epochs),
        "stopped_early": train_info.get("epochs_completed", max_epochs) < max_epochs,
        "smoke_test": args.smoke_test,
    }
    save_json(out_dir / "timing.json", timing)

    profile = build_model_profile(
        spec.model_id,
        trainer.model,
        spec.input_size,
        device,
        ckpt_path,
        batch_size=batch_size,
    )
    save_json(results_root(args.aug_pack) / spec.model_id / "model_profile.json", profile)

    if args.aug_pack.lower() == "m1n":
        try:
            from src.stain import get_macenko_stats

            print(f"Macenko stats (this process): {get_macenko_stats()}")
        except Exception:
            pass

    print(f"Done: {out_dir}")
    print(f"IDC AUC={metrics['idc_test'].get('auc')} | BACH AUC={metrics['bach_test'].get('auc')}")


def main() -> int:
    args = parse_args()
    paths_cfg = load_yaml(EXP_ROOT / "configs" / "paths.yaml")
    default_cfg = load_yaml(EXP_ROOT / "configs" / "work1_default.yaml")
    bach_cfg = load_yaml(EXP_ROOT / "configs" / "work1_bach_inference.yaml")
    cfg = {**paths_cfg, **default_cfg}

    print(f"EXP_ROOT={EXP_ROOT}")
    print(f"LIGHTWEIGHT_ROOT={LIGHTWEIGHT_ROOT}")
    print(f"Results -> {results_root(args.aug_pack)}")

    folds = resolve_folds(args.fold)
    keys = all_model_keys() if args.model.lower() == "all" else [args.model.upper()]
    for key in keys:
        if key not in MODEL_REGISTRY:
            raise SystemExit(f"Unknown model key: {key}")

    baseline_keys = [k for k in keys if k in {"B2", "B3", "B4", "B5", "B6"}]
    if baseline_keys and not args.skip_weights_check:
        missing = missing_pretrained_weights(baseline_keys)
        if missing:
            print("Missing pretrained weight cache for:")
            for key, fname in missing.items():
                print(f"  {key}: {fname}")
            if args.download_weights:
                print("Downloading missing weights...")
                download_pretrained_weights(list(missing))
                missing = missing_pretrained_weights(baseline_keys)
            if missing:
                raise SystemExit(
                    "Pretrained weights missing. Re-run with --download-weights or cache weights."
                )

    total = len(keys) * len(folds)
    print(f"Planned runs: {total} | arm={arm_name(args.aug_pack)} | models={keys} | folds={folds}")
    print("-" * 60)

    run_idx = 0
    for key in keys:
        spec = MODEL_REGISTRY[key]
        for fold in folds:
            run_idx += 1
            print(f"[Run {run_idx}/{total}] Starting {arm_name(args.aug_pack)} {key} fold {fold}")
            run_single(key, fold, args, cfg, bach_cfg)
            print(f"[Run {run_idx}/{total}] Finished {arm_name(args.aug_pack)} {key} fold {fold}")
            print("-" * 60)

        model_dir = results_root(args.aug_pack) / spec.model_id
        if aggregate_model_summaries(model_dir):
            print(f"Summaries updated: {model_dir}")

    print(f"All done: {total} runs for arm {arm_name(args.aug_pack)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
