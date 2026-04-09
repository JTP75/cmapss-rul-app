"""
sklearn_wrapper.py — Wraps any scikit-learn estimator that implements fit/predict.

The underlying estimator is passed as a class + kwargs; the wrapper instantiates
it on construction. Serialization uses joblib for efficient .pkl files.
"""

from __future__ import annotations

import os
from typing import Any, Type
import numpy as np
import joblib

from backend.models.base import ModelWrapper


class SklearnModelWrapper(ModelWrapper):
    """Generic wrapper for scikit-learn regression estimators."""

    def __init__(
        self,
        estimator_class: Type,
        model_type: str,
        **estimator_kwargs: Any,
    ) -> None:
        """
        Args:
            estimator_class: A sklearn estimator class (e.g. RandomForestRegressor).
            model_type:      String key for the factory registry.
            **estimator_kwargs: Hyperparameters forwarded to the estimator constructor.
        """
        super().__init__(model_type=model_type, metadata={"hyperparams": estimator_kwargs})
        self._estimator_class = estimator_class
        self._estimator_kwargs = estimator_kwargs
        self._estimator = estimator_class(**estimator_kwargs)

    # ------------------------------------------------------------------
    # ModelWrapper interface
    # ------------------------------------------------------------------

    def train(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        self._estimator.fit(X, y)
        y_pred = self.predict(X)
        return self._compute_metrics(y, y_pred)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self._estimator.predict(X), 0, None)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        y_pred = self.predict(X)
        return self._compute_metrics(y, y_pred)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(
            {
                "estimator": self._estimator,
                "estimator_class": self._estimator_class,
                "estimator_kwargs": self._estimator_kwargs,
                "model_type": self.model_type,
            },
            path,
        )

    def load(self, path: str) -> None:
        data = joblib.load(path)
        self._estimator = data["estimator"]
        self._estimator_class = data["estimator_class"]
        self._estimator_kwargs = data["estimator_kwargs"]
        self.model_type = data["model_type"]

    # ------------------------------------------------------------------

    @property
    def estimator(self):
        return self._estimator
