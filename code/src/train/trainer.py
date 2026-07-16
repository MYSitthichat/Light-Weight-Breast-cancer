from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..metrics.classification import compute_metrics, roc_points
from ..utils.logits import flatten_logits
from ..train.losses import class_weights_from_labels, weighted_bce_loss
from ..utils.seed import set_seed


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        max_epochs: int = 50,
        patience: int = 10,
        max_train_batches: int | None = None,
        max_val_batches: int | None = None,
        show_progress: bool = False,
        train_labels: np.ndarray | pd.Series | None = None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.max_epochs = max_epochs
        self.patience = patience
        self.max_train_batches = max_train_batches
        self.max_val_batches = max_val_batches
        self.show_progress = show_progress

        if train_labels is None:
            train_labels = np.array(
                [int(train_loader.dataset.df.iloc[i]["label"]) for i in range(len(train_loader.dataset))],
                dtype=int,
            )
        weights = class_weights_from_labels(np.asarray(train_labels)).to(device)
        self.criterion = weighted_bce_loss(weights)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=3, factor=0.5
        )

        self.history: list[dict] = []
        self.best_val_loss = float("inf")
        self.best_state: dict | None = None
        self.epochs_without_improve = 0

    def _run_epoch(self, loader: DataLoader, train: bool, max_batches: int | None) -> tuple[float, dict]:
        self.model.train(train)
        losses = []
        ys, ps = [], []

        iterator = loader
        if self.show_progress:
            try:
                from tqdm import tqdm

                phase = "train" if train else "val"
                iterator = tqdm(loader, desc=phase, leave=False)
            except ImportError:
                pass

        for i, (x, y, _) in enumerate(iterator):
            if max_batches is not None and i >= max_batches:
                break
            x = x.to(self.device)
            y = y.to(self.device)
            with torch.set_grad_enabled(train):
                logits = flatten_logits(self.model(x))
                loss = self.criterion(logits, y)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
            losses.append(loss.item())
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            ys.extend(y.cpu().numpy().tolist())
            ps.extend(prob.tolist())

        metrics = compute_metrics(np.array(ys), np.array(ps)) if ys else {}
        return float(np.mean(losses)) if losses else 0.0, metrics

    def fit(self) -> dict:
        t0 = time.time()
        for epoch in range(1, self.max_epochs + 1):
            train_loss, _ = self._run_epoch(self.train_loader, True, self.max_train_batches)
            val_loss, val_metrics = self._run_epoch(self.val_loader, False, self.max_val_batches)
            self.scheduler.step(val_loss)
            lr = self.optimizer.param_groups[0]["lr"]
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics.get("accuracy", 0.0),
                    "val_auc": val_metrics.get("auc", float("nan")),
                    "val_mcc": val_metrics.get("mcc", 0.0),
                    "lr": lr,
                }
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                self.epochs_without_improve = 0
            else:
                self.epochs_without_improve += 1

            print(
                f"Epoch {epoch}/{self.max_epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_auc={val_metrics.get('auc', float('nan')):.4f}"
            )

            if self.epochs_without_improve >= self.patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        return {"train_seconds": time.time() - t0, "epochs_completed": len(self.history)}

    def predict_loader(self, loader: DataLoader, max_batches: int | None = None) -> pd.DataFrame:
        self.model.eval()
        rows = []
        with torch.no_grad():
            for i, (x, y, sid) in enumerate(loader):
                if max_batches is not None and i >= max_batches:
                    break
                x = x.to(self.device)
                logits = flatten_logits(self.model(x))
                probs = torch.sigmoid(logits).cpu().numpy()
                labels = y.numpy()
                if isinstance(sid, (list, tuple)):
                    ids = sid
                else:
                    ids = [sid]
                for j in range(len(labels)):
                    sample_id = ids[j] if j < len(ids) else str(j)
                    p = float(probs[j] if np.ndim(probs) else probs)
                    yt = int(labels[j])
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "y_true": yt,
                            "y_prob": p,
                            "y_pred": int(p >= 0.5),
                        }
                    )
        return pd.DataFrame(rows)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict(), "best_val_loss": self.best_val_loss}, path)

    def save_history(self, path: Path) -> None:
        pd.DataFrame(self.history).to_csv(path, index=False)


def evaluate_predictions(df: pd.DataFrame, fold: int) -> dict:
    metrics = compute_metrics(df["y_true"].to_numpy(), df["y_prob"].to_numpy())
    fpr, tpr, thr = roc_points(df["y_true"].to_numpy(), df["y_prob"].to_numpy())
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
    return {"metrics": metrics, "roc_df": roc_df}


def save_metrics_json(path: Path, payload: dict) -> None:
    import math

    def _sanitize(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    path.write_text(json.dumps(_sanitize(payload), indent=2), encoding="utf-8")
