"""
pytorch_wrapper.py — Wraps a torch.nn.Module for RUL regression.

This is a structural stub. The interface is complete (train/predict/save/load),
but the default training loop is minimal. Subclass or replace _build_model()
and override train() for production LSTM/Transformer implementations.
"""

from __future__ import annotations

import os
import logging
from typing import Any, Type
import numpy as np

from backend.models.base import ModelWrapper

logger = logging.getLogger(__name__)


class PyTorchModelWrapper(ModelWrapper):
    """Wrapper for a torch.nn.Module regression model."""

    def __init__(
        self,
        model_class: Type,
        model_type: str,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 64,
        **model_kwargs: Any,
    ) -> None:
        super().__init__(
            model_type=model_type,
            metadata={"epochs": epochs, "lr": lr, "batch_size": batch_size, "model_kwargs": model_kwargs},
        )
        self._model_class = model_class
        self._model_kwargs = model_kwargs
        self._epochs = epochs
        self._lr = lr
        self._batch_size = batch_size
        self._model = None  # lazily built on first train/load

    # ------------------------------------------------------------------
    # ModelWrapper interface
    # ------------------------------------------------------------------

    def train(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        import torch
        import torch.nn as nn
        import torch.optim as optim

        self._model = self._model_class(**self._model_kwargs)
        optimizer = optim.Adam(self._model.parameters(), lr=self._lr)
        criterion = nn.MSELoss()

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        n = len(X_t)

        self._model.train()
        for epoch in range(self._epochs):
            perm = torch.randperm(n)
            epoch_loss = 0.0
            steps = 0
            for i in range(0, n, self._batch_size):
                idx = perm[i:i + self._batch_size]
                optimizer.zero_grad()
                output = self._model(X_t[idx])
                loss = criterion(output, y_t[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                steps += 1
            if (epoch + 1) % 10 == 0:
                logger.debug("Epoch %d/%d - avg loss: %.4f", epoch + 1, self._epochs, epoch_loss / steps)

        y_pred = self.predict(X)
        return self._compute_metrics(y, y_pred)

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        if self._model is None:
            raise RuntimeError("PyTorchModelWrapper must be trained before predict() is called.")
        self._model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            output = self._model(X_t).squeeze(1).numpy()
        return np.clip(output, 0, None)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        y_pred = self.predict(X)
        return self._compute_metrics(y, y_pred)

    def save(self, path: str) -> None:
        import torch
        if self._model is None:
            raise RuntimeError("Cannot save an untrained PyTorchModelWrapper.")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "state_dict": self._model.state_dict(),
                "model_class": self._model_class,
                "model_kwargs": self._model_kwargs,
                "model_type": self.model_type,
                "epochs": self._epochs,
                "lr": self._lr,
                "batch_size": self._batch_size,
            },
            path,
        )

    def load(self, path: str) -> None:
        import torch
        checkpoint = torch.load(path, weights_only=False)
        self._model_class = checkpoint["model_class"]
        self._model_kwargs = checkpoint["model_kwargs"]
        self.model_type = checkpoint["model_type"]
        self._epochs = checkpoint["epochs"]
        self._lr = checkpoint["lr"]
        self._batch_size = checkpoint.get("batch_size", 64)
        self._model = self._model_class(**self._model_kwargs)
        self._model.load_state_dict(checkpoint["state_dict"])
        self._model.eval()
