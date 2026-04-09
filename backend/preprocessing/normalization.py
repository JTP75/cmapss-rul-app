"""
normalization.py -- ZScoreNormalizer preprocessing step.

Applies (x - mean) / std per feature column. Fitted means and stds are
stored so inference uses the training distribution.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from backend.preprocessing.pipeline import PreprocessingStep
from config.ConfigConst import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


class ZScoreNormalizer(PreprocessingStep):
    """Per-column Z-score normalization for feature columns."""

    def __init__(self) -> None:
        self._means: Optional[pd.Series] = None
        self._stds: Optional[pd.Series] = None

    def fit(self, df: pd.DataFrame) -> "ZScoreNormalizer":
        feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        self._means = df[feature_cols].mean()
        self._stds = df[feature_cols].std().replace(0, 1.0)  # avoid div-by-zero
        logger.debug("ZScoreNormalizer fitted on %d feature columns.", len(feature_cols))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._means is None or self._stds is None:
            raise RuntimeError("ZScoreNormalizer must be fitted before transform().")
        result = df.copy()
        shared_cols = [c for c in self._means.index if c in result.columns]
        result[shared_cols] = (result[shared_cols] - self._means[shared_cols]) / self._stds[shared_cols]
        return result
