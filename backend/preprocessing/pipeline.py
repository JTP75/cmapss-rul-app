"""
pipeline.py -- PreprocessingPipeline orchestrator.

A pipeline is an ordered list of PreprocessingStep objects. Each step has
fit(df) and transform(df) methods. The pipeline chains them sequentially.

Pipeline state (fitted parameters like means, stds, selected columns) is
saved alongside model artifacts so inference uses the same transformations
as training.
"""

from __future__ import annotations

import abc
import os
import pickle
import logging
from typing import Optional
import pandas as pd

logger = logging.getLogger(__name__)


class PreprocessingStep(abc.ABC):
    """Interface that all preprocessing steps must implement."""

    @abc.abstractmethod
    def fit(self, df: pd.DataFrame) -> "PreprocessingStep":
        """Learn parameters from df. Returns self for chaining."""

    @abc.abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the (fitted) transformation and return a new DataFrame."""

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class PreprocessingPipeline:
    """
    Chains multiple PreprocessingStep objects sequentially.

    Usage for training:
        pipeline = PreprocessingPipeline([LowVarianceFilter(), ZScoreNormalizer()])
        X_train = pipeline.fit_transform(train_df)
        pipeline.save_state("artifact_dir/pipeline.pkl")

    Usage for inference:
        pipeline = PreprocessingPipeline([LowVarianceFilter(), ZScoreNormalizer()])
        pipeline.load_state("artifact_dir/pipeline.pkl")
        X_pred = pipeline.transform(input_df)
    """

    def __init__(self, steps: list[PreprocessingStep]) -> None:
        self.steps = steps
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "PreprocessingPipeline":
        current = df.copy()
        for step in self.steps:
            step.fit(current)
            current = step.transform(current)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        current = df.copy()
        for step in self.steps:
            current = step.transform(current)
        return current

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def save_state(self, path: str) -> None:
        """Pickle the entire pipeline (with fitted step state) to path."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Pipeline state saved to %s.", path)

    @staticmethod
    def load_state(path: str) -> "PreprocessingPipeline":
        """Restore a previously saved pipeline from path."""
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        logger.info("Pipeline state loaded from %s.", path)
        return pipeline
