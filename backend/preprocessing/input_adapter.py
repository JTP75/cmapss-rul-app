"""
input_adapter.py -- InputAdapter: bridges a preprocessed DataFrame to
the numpy array shape a model expects.

FlatAdapter:     2D (N, F)     -- one sample per row (default for all models)
SequenceAdapter: 3D (N, T, F)  -- sliding windows of T consecutive cycles (LSTM, etc.)

The adapter fitted during training is saved alongside pipeline.pkl as
input_adapter.pkl and loaded transparently at inference time.
"""

from __future__ import annotations

import abc
import logging
import os
import pickle

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class InputAdapter(abc.ABC):
    """Interface between a preprocessed DataFrame and model-input numpy arrays."""

    @abc.abstractmethod
    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "InputAdapter":
        """Learn any parameters from the training data. Returns self."""

    @abc.abstractmethod
    def transform_train(
        self, df: pd.DataFrame, feature_cols: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Build (X, y) from a DataFrame that has a 'rul' column.
        X shape depends on implementation; y is always (N,).
        """

    @abc.abstractmethod
    def transform_predict(
        self, df: pd.DataFrame, feature_cols: list[str]
    ) -> np.ndarray:
        """
        Build X for inference — one sample per unique unit_number.
        The order of samples matches engines_ordered(df).
        """

    @abc.abstractmethod
    def required_history(self) -> int:
        """Minimum number of trailing cycles needed per engine for one prediction."""

    def engines_ordered(self, df: pd.DataFrame) -> list[int]:
        """Units in the order produced by transform_predict."""
        return sorted(int(u) for u in df["unit_number"].unique())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.debug("InputAdapter saved to %s.", path)

    @staticmethod
    def load(path: str) -> "InputAdapter":
        with open(path, "rb") as f:
            adapter = pickle.load(f)
        logger.debug("InputAdapter loaded from %s.", path)
        return adapter


class FlatAdapter(InputAdapter):
    """
    One row per sample, no windowing.
    Default for sklearn, naive, and flat PyTorch models.
    """

    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "FlatAdapter":
        return self

    def transform_train(
        self, df: pd.DataFrame, feature_cols: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        available = [c for c in feature_cols if c in df.columns]
        X = df[available].values.astype(np.float64)
        y = df["rul"].values.astype(np.float64)
        return X, y

    def transform_predict(
        self, df: pd.DataFrame, feature_cols: list[str]
    ) -> np.ndarray:
        available = [c for c in feature_cols if c in df.columns]
        # one row per engine (last cycle), matching SequenceAdapter's one-sample-per-engine contract
        last = df.sort_values("n_cycles").groupby("unit_number", sort=False).last().reset_index()
        last = last.sort_values("unit_number")
        return last[available].values.astype(np.float64)

    def required_history(self) -> int:
        return 1


class SequenceAdapter(InputAdapter):
    """
    Sliding windows of window_size consecutive cycles per engine.

    Training:  rolling windows across each engine's full history.
               Each window produces one sample with the RUL at its last cycle.
    Inference: last window_size cycles per engine (padded with first row if shorter).
               Produces exactly one sample per unique unit_number.
    """

    def __init__(self, window_size: int) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}.")
        self.window_size = window_size
        self._feature_cols: list[str] = []

    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "SequenceAdapter":
        self._feature_cols = [c for c in feature_cols if c in df.columns]
        return self

    def transform_train(
        self, df: pd.DataFrame, feature_cols: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        cols = self._feature_cols or [c for c in feature_cols if c in df.columns]
        X_list: list[np.ndarray] = []
        y_list: list[float] = []

        for _, group in df.groupby("unit_number", sort=True):
            group = group.sort_values("n_cycles")
            features = group[cols].values.astype(np.float64)
            labels = group["rul"].values.astype(np.float64)
            n = len(features)

            # pad engines shorter than window_size
            if n < self.window_size:
                pad_rows = self.window_size - n
                pad = np.tile(features[0], (pad_rows, 1))
                features = np.vstack([pad, features])
                labels = np.concatenate([np.full(pad_rows, labels[0]), labels])
                n = len(features)

            for end in range(self.window_size, n + 1):
                X_list.append(features[end - self.window_size:end])
                y_list.append(labels[end - 1])

        X = np.array(X_list, dtype=np.float64)  # (N, window_size, F)
        y = np.array(y_list, dtype=np.float64)  # (N,)
        logger.debug(
            "SequenceAdapter.transform_train: %d windows from %d engines (window_size=%d).",
            len(X), df["unit_number"].nunique(), self.window_size,
        )
        return X, y

    def transform_predict(
        self, df: pd.DataFrame, feature_cols: list[str]
    ) -> np.ndarray:
        cols = self._feature_cols or [c for c in feature_cols if c in df.columns]
        windows: list[np.ndarray] = []

        for unit in self.engines_ordered(df):
            group = df[df["unit_number"] == unit].sort_values("n_cycles")
            features = group[cols].values.astype(np.float64)
            if len(features) < self.window_size:
                pad = np.tile(features[0], (self.window_size - len(features), 1))
                features = np.vstack([pad, features])
            windows.append(features[-self.window_size:])

        return np.array(windows, dtype=np.float64)  # (n_engines, window_size, F)

    def required_history(self) -> int:
        return self.window_size
