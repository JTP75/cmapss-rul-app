"""
rul_labeling.py -- RulLabeler preprocessing step.

Computes per-cycle RUL for training data using the piecewise-linear strategy:
    RUL = min(max_cycle - current_cycle, clip)

This caps RUL at `clip` (default 125) because engines far from failure are
all equally "healthy" from a predictive standpoint. Capping reduces the model's
tendency to overfit the early portion of each trajectory.

This step adds a 'rul' column. It must be applied before feature selection and
normalization in the training pipeline, and is SKIPPED during inference.
"""

from __future__ import annotations

import logging
import pandas as pd

from backend.preprocessing.pipeline import PreprocessingStep
from config.ConfigConst import RUL_CLIP

logger = logging.getLogger(__name__)


class RulLabeler(PreprocessingStep):
    """Adds a 'rul' column to a training DataFrame using piecewise-linear capping."""

    def __init__(self, clip: int = RUL_CLIP) -> None:
        self.clip = clip

    def fit(self, df: pd.DataFrame) -> "RulLabeler":
        # stateless -- nothing to learn from the data
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if "unit_number" not in df.columns or "n_cycles" not in df.columns:
            raise ValueError("RulLabeler requires 'unit_number' and 'n_cycles' columns.")
        result = df.copy()
        max_cycles = result.groupby("unit_number")["n_cycles"].transform("max")
        raw_rul = max_cycles - result["n_cycles"]
        result["rul"] = raw_rul.clip(upper=self.clip)
        logger.debug(
            "RulLabeler: added 'rul' column (clip=%d). Max RUL in dataset: %d.",
            self.clip, int(result["rul"].max()),
        )
        return result
