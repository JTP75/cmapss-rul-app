"""
naive_forecaster.py — Baseline model that predicts the mean RUL of the training set.

Used as the initial registered model and as a sanity-check baseline. Artifact is
stored as a JSON file ({"mean_rul": float}) so it can be inspected easily.
"""

from __future__ import annotations

import json
import numpy as np

from backend.models.base import ModelWrapper


class NaiveForecaster(ModelWrapper):
    """Predicts a constant value equal to the mean RUL observed during training."""

    def __init__(self) -> None:
        super().__init__(model_type="naive")
        self._mean_rul: float | None = None

    # ------------------------------------------------------------------
    # ModelWrapper interface
    # ------------------------------------------------------------------

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        progress_callback=None,
        fold: int = 0,
    ) -> dict[str, float]:
        self._mean_rul = float(np.mean(y))
        y_pred = self.predict(X)
        metrics = self._compute_metrics(y, y_pred)
        if X_val is not None and y_val is not None:
            val_metrics = self._compute_metrics(y_val, self.predict(X_val))
            metrics["val_rmse"] = val_metrics["rmse"]
            metrics["val_mape"] = val_metrics["mape"]
            metrics["val_smape"] = val_metrics["smape"]
            if progress_callback:
                progress_callback(fold, 0, None, metrics["rmse"], None, val_metrics["rmse"])
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._mean_rul is None:
            raise RuntimeError("NaiveForecaster must be trained before predict() is called.")
        return np.full(len(X), self._mean_rul, dtype=np.float64)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        y_pred = self.predict(X)
        return self._compute_metrics(y, y_pred)

    def save(self, path: str) -> None:
        if self._mean_rul is None:
            raise RuntimeError("Cannot save an untrained NaiveForecaster.")
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"mean_rul": self._mean_rul, "model_type": self.model_type}, f)

    def load(self, path: str) -> None:
        with open(path, "r") as f:
            data = json.load(f)
        self._mean_rul = float(data["mean_rul"])

    # ------------------------------------------------------------------

    @property
    def mean_rul(self) -> float | None:
        return self._mean_rul
