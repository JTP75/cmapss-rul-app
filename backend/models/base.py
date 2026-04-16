"""
base.py — ModelWrapper abstract base class.

All model implementations (sklearn, PyTorch, TensorFlow, etc.) must subclass
ModelWrapper and implement the five abstract methods. This is the Strategy
interface; ModelFactory is the Factory that creates instances.
"""

from __future__ import annotations

import abc
from typing import Any
import numpy as np


class ModelWrapper(abc.ABC):
    """
    Abstract wrapper around any ML estimator for RUL prediction.

    Attributes:
        model_type: String identifier used by ModelFactory (e.g. "random_forest").
        metadata:   Arbitrary dict for storing hyperparams, training info, etc.
    """

    def __init__(self, model_type: str, metadata: dict[str, Any] | None = None) -> None:
        self.model_type = model_type
        self.metadata: dict[str, Any] = metadata or {}

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        progress_callback=None,
        fold: int = 0,
    ) -> dict[str, float]:
        """
        Fit the model on training data.

        Args:
            X:                 Feature matrix, shape (n_samples, ...).
            y:                 Target RUL values, shape (n_samples,).
            X_val:             Optional validation features (same shape as X).
            y_val:             Optional validation targets.
            progress_callback: Called as (fold, epoch, train_loss, train_rmse,
                               val_loss, val_rmse) at each reporting checkpoint.
                               val_loss/val_rmse are None when X_val is not given
                               or on the final-retrain pass.
            fold:              Fold index — 0..n_folds-1 for cv folds,
                               n_folds for the final all-data retrain.

        Returns:
            Metrics dict e.g. {"rmse": 21.9, "mape": 0.34, "smape": 0.28}.
        """

    @abc.abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict RUL for each sample.

        Args:
            X: Feature matrix, shape (n_samples, n_features).

        Returns:
            Predicted RUL values, shape (n_samples,), clipped to >= 0.
        """

    @abc.abstractmethod
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """
        Evaluate the model on held-out data.

        Args:
            X: Feature matrix.
            y: True RUL values.

        Returns:
            Metrics dict.
        """

    @abc.abstractmethod
    def save(self, path: str) -> None:
        """Serialize the fitted model to *path*."""

    @abc.abstractmethod
    def load(self, path: str) -> None:
        """Deserialize a previously saved model from *path* (in-place)."""

    # ------------------------------------------------------------------
    # Helpers available to all subclasses
    # ------------------------------------------------------------------

    def default_input_adapter(self):
        """Return the InputAdapter this model expects. Override in sequence models."""
        from backend.preprocessing.input_adapter import FlatAdapter
        return FlatAdapter()

    def _compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        """Convenience wrapper — calls backend.metrics.scoring functions."""
        from backend.metrics.scoring import rmse, mape, smape
        return {
            "rmse": rmse(y_true, y_pred),
            "mape": mape(y_true, y_pred),
            "smape": smape(y_true, y_pred),
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model_type={self.model_type!r})"
