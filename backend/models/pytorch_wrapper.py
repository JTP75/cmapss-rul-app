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
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        **model_kwargs: Any,
    ) -> None:
        super().__init__(
            model_type=model_type,
            metadata={"epochs": epochs, "lr": lr, "batch_size": batch_size,
                      "window_size": window_size, "weight_decay": weight_decay,
                      "grad_clip": grad_clip, "model_kwargs": model_kwargs},
        )
        self._model_class = model_class
        self._model_kwargs = model_kwargs
        self._epochs = epochs
        self._lr = lr
        self._batch_size = batch_size
        self._window_size = window_size
        self._weight_decay = weight_decay
        self._grad_clip = grad_clip
        self._model = None  # lazily built on first train/load

    def default_input_adapter(self):
        from backend.preprocessing.input_adapter import FlatAdapter, SequenceAdapter
        if self._window_size > 0:
            return SequenceAdapter(self._window_size)
        return FlatAdapter()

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
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from backend.metrics.scoring import rmse as compute_rmse

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # infer input_size from data so it matches the actual post-pipeline feature count
        self._model_kwargs["input_size"] = X.shape[-1]
        self._model = self._model_class(**self._model_kwargs).to(device)
        optimizer = optim.Adam(self._model.parameters(), lr=self._lr, weight_decay=self._weight_decay)
        criterion = nn.MSELoss()

        # keep full dataset on CPU; only mini-batches are moved to device
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        n = len(X_t)
        bs = self._batch_size
        log_every = max(1, self._epochs // 20)

        has_val = X_val is not None and y_val is not None
        X_val_t = torch.tensor(X_val, dtype=torch.float32) if has_val else None
        y_val_np = y_val if has_val else None
        n_val = len(X_val_t) if has_val else 0

        fold_label = "final" if n_val == 0 else f"fold {fold + 1}"
        logger.info(
            "[%s] %s — train samples: %d, val samples: %d, shape: %s, "
            "epochs: %d, batch_size: %d, lr: %g, device: %s",
            self.model_type, fold_label, n, n_val, tuple(X_t.shape[1:]),
            self._epochs, bs, self._lr,
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        )

        self._model.train()
        for epoch in range(self._epochs):
            perm = torch.randperm(n)
            epoch_loss = 0.0
            steps = 0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                X_batch = X_t[idx].to(device)
                y_batch = y_t[idx].to(device)
                optimizer.zero_grad()
                output = self._model(X_batch)
                loss = criterion(output, y_batch)
                loss.backward()
                if self._grad_clip > 0:
                    nn.utils.clip_grad_norm_(self._model.parameters(), self._grad_clip)
                optimizer.step()
                epoch_loss += loss.item()
                steps += 1

            if (epoch + 1) % log_every == 0:
                self._model.eval()
                with torch.no_grad():
                    chunks = [
                        self._model(X_t[i:i + bs].to(device)).squeeze(1).cpu()
                        for i in range(0, n, bs)
                    ]
                    y_pred_t = torch.cat(chunks).numpy()
                train_rmse = compute_rmse(y, np.clip(y_pred_t, 0, None))

                avg_loss = epoch_loss / steps
                val_loss_val: float | None = None
                val_rmse_val: float | None = None
                if has_val:
                    with torch.no_grad():
                        val_chunks = [
                            self._model(X_val_t[i:i + bs].to(device)).squeeze(1).cpu()
                            for i in range(0, n_val, bs)
                        ]
                        y_val_pred = torch.cat(val_chunks).numpy()
                    val_loss_val = float(criterion(
                        torch.tensor(y_val_pred).unsqueeze(1),
                        torch.tensor(y_val_np, dtype=torch.float32).unsqueeze(1),
                    ))
                    val_rmse_val = compute_rmse(y_val_np, np.clip(y_val_pred, 0, None))

                self._model.train()
                logger.info(
                    "[%s] %s  epoch %d/%d — loss: %.4f, rmse: %.2f%s",
                    self.model_type, fold_label, epoch + 1, self._epochs, avg_loss, train_rmse,
                    f", val_loss: {val_loss_val:.4f}, val_rmse: {val_rmse_val:.2f}"
                    if has_val else "",
                )
                if progress_callback:
                    progress_callback(fold, epoch + 1, avg_loss, train_rmse,
                                      val_loss_val, val_rmse_val)

        y_pred = self.predict(X)
        metrics = self._compute_metrics(y, y_pred)

        if has_val:
            val_metrics = self._compute_metrics(y_val_np, self.predict(X_val))
            metrics["val_rmse"] = val_metrics["rmse"]
            metrics["val_mape"] = val_metrics["mape"]
            metrics["val_smape"] = val_metrics["smape"]

        # free training tensors and flush GPU cache before returning
        del X_t, y_t, X_val_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info(
            "[%s] %s done — rmse: %.2f, mape: %.4f%s",
            self.model_type, fold_label, metrics["rmse"], metrics["mape"],
            f", val_rmse: {metrics['val_rmse']:.2f}" if has_val else "",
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
        return np.clip(torch.cat(chunks).numpy(), 0, 500)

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
                "weight_decay": self._weight_decay,
                "grad_clip": self._grad_clip,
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
        self._weight_decay = checkpoint.get("weight_decay", 1e-4)
        self._grad_clip = checkpoint.get("grad_clip", 1.0)
        self._model = self._model_class(**self._model_kwargs)
        self._model.load_state_dict(checkpoint["state_dict"])
        self._model.eval()
