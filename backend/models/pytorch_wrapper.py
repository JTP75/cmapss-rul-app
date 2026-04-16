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
        window_size: int = 0,
        **model_kwargs: Any,
    ) -> None:
        super().__init__(
            model_type=model_type,
            metadata={"epochs": epochs, "lr": lr, "batch_size": batch_size,
                      "window_size": window_size, "model_kwargs": model_kwargs},
        )
        self._model_class = model_class
        self._model_kwargs = model_kwargs
        self._epochs = epochs
        self._lr = lr
        self._batch_size = batch_size
        self._window_size = window_size
        self._model = None  # lazily built on first train/load

    def default_input_adapter(self):
        from backend.preprocessing.input_adapter import FlatAdapter, SequenceAdapter
        if self._window_size > 0:
            return SequenceAdapter(self._window_size)
        return FlatAdapter()

    # ------------------------------------------------------------------
    # ModelWrapper interface
    # ------------------------------------------------------------------

    def train(self, X: np.ndarray, y: np.ndarray, progress_callback=None) -> dict[str, float]:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from backend.metrics.scoring import rmse as compute_rmse

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # infer input_size from data so it matches the actual post-pipeline feature count
        self._model_kwargs["input_size"] = X.shape[-1]
        self._model = self._model_class(**self._model_kwargs).to(device)
        optimizer = optim.Adam(self._model.parameters(), lr=self._lr)
        criterion = nn.MSELoss()

        # keep full dataset on CPU; only mini-batches are moved to device
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        n = len(X_t)
        log_every = max(1, self._epochs // 20)

        logger.info(
            "[%s] training start — samples: %d, shape: %s, epochs: %d, batch_size: %d, lr: %g, device: %s",
            self.model_type, n, tuple(X_t.shape[1:]), self._epochs, self._batch_size, self._lr,
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        )

        self._model.train()
        for epoch in range(self._epochs):
            perm = torch.randperm(n)
            epoch_loss = 0.0
            steps = 0
            for i in range(0, n, self._batch_size):
                idx = perm[i:i + self._batch_size]
                X_batch = X_t[idx].to(device)
                y_batch = y_t[idx].to(device)
                optimizer.zero_grad()
                output = self._model(X_batch)
                loss = criterion(output, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                steps += 1

            if (epoch + 1) % log_every == 0:
                self._model.eval()
                with torch.no_grad():
                    chunks = [
                        self._model(X_t[i:i + self._batch_size].to(device)).squeeze(1).cpu()
                        for i in range(0, n, self._batch_size)
                    ]
                    y_pred_t = torch.cat(chunks).numpy()
                train_rmse = compute_rmse(y, np.clip(y_pred_t, 0, None))
                self._model.train()
                avg_loss = epoch_loss / steps
                logger.info(
                    "[%s] epoch %d/%d — loss: %.4f, rmse: %.2f",
                    self.model_type, epoch + 1, self._epochs, avg_loss, train_rmse,
                )
                if progress_callback:
                    progress_callback(epoch + 1, avg_loss, train_rmse)

        y_pred = self.predict(X)
        metrics = self._compute_metrics(y, y_pred)

        # free training tensors and flush GPU cache before returning
        del X_t, y_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info(
            "[%s] training done — rmse: %.2f, mape: %.4f, smape: %.4f",
            self.model_type, metrics["rmse"], metrics["mape"], metrics["smape"],
        )
        return metrics

    def release(self) -> None:
        """Move model to CPU and free GPU cache. Called when evicting from the model cache."""
        import torch
        if self._model is not None:
            self._model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        if self._model is None:
            raise RuntimeError("PyTorchModelWrapper must be trained before predict() is called.")
        device = next(self._model.parameters()).device
        X_t = torch.tensor(X, dtype=torch.float32)
        self._model.eval()
        with torch.no_grad():
            chunks = [
                self._model(X_t[i:i + self._batch_size].to(device)).squeeze(1).cpu()
                for i in range(0, len(X_t), self._batch_size)
            ]
        return np.clip(torch.cat(chunks).numpy(), 0, None)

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
                "window_size": self._window_size,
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
        self._window_size = checkpoint.get("window_size", 0)
        self._model = self._model_class(**self._model_kwargs)
        self._model.load_state_dict(checkpoint["state_dict"])
        self._model.eval()
