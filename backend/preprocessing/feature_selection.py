"""
feature_selection.py -- LowVarianceFilter preprocessing step.

Drops feature columns whose variance across the training set falls below
a configurable threshold. Near-constant sensors carry no predictive signal
and add noise to distance-based models (SVR, KNN).

Identified low-variance sensors in CMAPSS (from EDA notebook):
    FD001/FD003: sensors 01, 05, 06, 10, 16, 18, 19
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from backend.preprocessing.pipeline import PreprocessingStep
from config.ConfigConst import LOW_VAR_THRESHOLD, FEATURE_COLUMNS

logger = logging.getLogger(__name__)


class LowVarianceFilter(PreprocessingStep):
    """
    Drops feature columns with variance below threshold.

    Only considers columns that are in FEATURE_COLUMNS (op_settings + sensors).
    Non-feature columns (unit_number, n_cycles, rul) are always kept.
    """

    def __init__(self, threshold: float = LOW_VAR_THRESHOLD) -> None:
        self.threshold = threshold
        self._cols_to_keep: Optional[list[str]] = None

    def fit(self, df: pd.DataFrame) -> "LowVarianceFilter":
        feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        variances = df[feature_cols].var()
        self._cols_to_keep = variances[variances >= self.threshold].index.tolist()
        dropped = [c for c in feature_cols if c not in self._cols_to_keep]
        if dropped:
            logger.info(
                "LowVarianceFilter: dropping %d low-variance columns: %s",
                len(dropped), dropped,
            )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._cols_to_keep is None:
            raise RuntimeError("LowVarianceFilter must be fitted before transform().")
        non_feature = [c for c in df.columns if c not in FEATURE_COLUMNS]
        keep = non_feature + [c for c in self._cols_to_keep if c in df.columns]
        return df[keep].copy()

    @property
    def kept_columns(self) -> Optional[list[str]]:
        return self._cols_to_keep
