"""
window.py -- WindowFeatureBuilder preprocessing step.

For windowed models (e.g. windowed SVR, RF with lag features), flattens the
last `window_size` cycles of each engine's sensor readings into a single row.

Input:  DataFrame with unit_number, n_cycles, and feature columns.
Output: One row per engine where all N*window_size sensor readings are
        concatenated into a flat feature vector.

Note: engines with fewer cycles than window_size are padded with the first cycle.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

from backend.preprocessing.pipeline import PreprocessingStep
from config.ConfigConst import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


class WindowFeatureBuilder(PreprocessingStep):
    """Collapses the last window_size cycles per engine into one flat row."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._feature_cols: list[str] = []

    def fit(self, df: pd.DataFrame) -> "WindowFeatureBuilder":
        self._feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates a new pandas dataframe containing time-windowed data as features.
        
        #### iterate over units with pandas `df.groupby()` so windows dont cross engine unit boundaries
        
        1. sort each engine unit in ascending order
        2. extract feature columns (op settings and sensors)
        3. pad the engines features to be at least `window_size` samples
        4. slice the window size from the most recent data (bottom)
        5. flatten window to row vector
        6. carry metadata over to the new data frame

        Args:
            df (pd.DataFrame): input data set

        Returns:
            pd.DataFrame: windowed data
        """
        
        # unfit guard
        if not self._feature_cols:
            raise RuntimeError("WindowFeatureBuilder must be fitted before transform().")

        rows = []
        for unit, group in df.groupby("unit_number", sort=False):
            group = group.sort_values("n_cycles")
            features = group[self._feature_cols].values
            if len(features) < self.window_size:
                pad = np.tile(features[0], (self.window_size - len(features), 1))
                features = np.vstack([pad, features])
            window = features[-self.window_size:]
            flat = window.flatten()

            # carry through metadata columns if present
            last = group.iloc[-1]
            row: dict = {"unit_number": unit, "n_cycles": last["n_cycles"]}
            if "rul" in group.columns:
                row["rul"] = last["rul"]
            col_names = [
                f"{col}_t{t}" for t in range(self.window_size) for col in self._feature_cols
            ]
            for name, val in zip(col_names, flat):
                row[name] = val
            rows.append(row)

        return pd.DataFrame(rows)
