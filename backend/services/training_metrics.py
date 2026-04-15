"""
training_metrics.py -- in-memory buffer for per-epoch training metrics.

Keyed by job_id. Lifecycle matches training jobs (thread-based, not persisted).
Written by the training loop via append(); read by the metrics API endpoint.
"""

from __future__ import annotations

import threading
from typing import Optional

_lock = threading.Lock()
_metrics: dict[int, list[dict]] = {}


def append(job_id: int, epoch: int, loss: float, rmse: float) -> None:
    with _lock:
        if job_id not in _metrics:
            _metrics[job_id] = []
        _metrics[job_id].append({"epoch": epoch, "loss": round(loss, 4), "rmse": round(rmse, 4)})


def get(job_id: int) -> list[dict]:
    with _lock:
        return list(_metrics.get(job_id, []))


def clear(job_id: int) -> None:
    with _lock:
        _metrics.pop(job_id, None)
