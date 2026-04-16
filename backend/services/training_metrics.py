"""
training_metrics.py -- in-memory buffer for per-epoch training metrics.

Keyed by job_id. Lifecycle matches training jobs (thread-based, not persisted).
Written by the training loop via append(); read by the metrics API endpoint.

Each entry: {step, fold, epoch, train_loss, train_rmse, val_loss?, val_rmse?}
  step  -- global sequence number across all folds (x-axis for the live chart)
  fold  -- 0..n_folds-1 for cv folds; n_folds for the final retrain pass
"""

from __future__ import annotations

import threading
from typing import Optional

_lock = threading.Lock()
_metrics: dict[int, list[dict]] = {}


def append(
    job_id: int,
    fold: int,
    epoch: int,
    train_loss: Optional[float],
    train_rmse: float,
    val_loss: Optional[float] = None,
    val_rmse: Optional[float] = None,
    phase: str = "cv",
) -> None:
    with _lock:
        if job_id not in _metrics:
            _metrics[job_id] = []
        step = len(_metrics[job_id]) + 1
        entry: dict = {
            "step": step,
            "fold": fold,
            "epoch": epoch,
            "phase": phase,
            "train_rmse": round(train_rmse, 4),
        }
        if train_loss is not None:
            entry["train_loss"] = round(train_loss, 4)
        if val_loss is not None:
            entry["val_loss"] = round(val_loss, 4)
        if val_rmse is not None:
            entry["val_rmse"] = round(val_rmse, 4)
        _metrics[job_id].append(entry)


def get(job_id: int) -> list[dict]:
    with _lock:
        return list(_metrics.get(job_id, []))


def clear(job_id: int) -> None:
    with _lock:
        _metrics.pop(job_id, None)
