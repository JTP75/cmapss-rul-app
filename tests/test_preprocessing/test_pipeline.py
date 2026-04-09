"""Tests for backend/preprocessing/pipeline.py"""
import numpy as np
import pandas as pd
import pytest
from backend.preprocessing.pipeline import PreprocessingPipeline, PreprocessingStep
from backend.preprocessing.rul_labeling import RulLabeler
from backend.preprocessing.normalization import ZScoreNormalizer
from backend.preprocessing.feature_selection import LowVarianceFilter
from config.ConfigConst import FEATURE_COLUMNS


@pytest.fixture
def train_df():
    rng = np.random.default_rng(42)
    n = 60
    data = {col: rng.uniform(0, 100, n) for col in FEATURE_COLUMNS}
    data["unit_number"] = [1] * 20 + [2] * 20 + [3] * 20
    data["n_cycles"] = list(range(1, 21)) * 3
    return pd.DataFrame(data)


def test_fit_transform_runs(train_df):
    pipeline = PreprocessingPipeline([RulLabeler(), ZScoreNormalizer()])
    out = pipeline.fit_transform(train_df)
    assert "rul" in out.columns
    assert len(out) == len(train_df)


def test_save_and_load_produces_same_output(train_df, tmp_path):
    pipeline = PreprocessingPipeline([ZScoreNormalizer()])
    pipeline.fit(train_df)
    out1 = pipeline.transform(train_df)

    path = str(tmp_path / "pipeline.pkl")
    pipeline.save_state(path)

    loaded = PreprocessingPipeline.load_state(path)
    out2 = loaded.transform(train_df)

    for col in FEATURE_COLUMNS:
        if col in out1.columns:
            np.testing.assert_allclose(out1[col].values, out2[col].values, rtol=1e-5)


def test_steps_applied_in_order(train_df):
    """RulLabeler must add 'rul' before ZScoreNormalizer can see it."""
    pipeline = PreprocessingPipeline([RulLabeler(), LowVarianceFilter(), ZScoreNormalizer()])
    out = pipeline.fit_transform(train_df)
    assert "rul" in out.columns


def test_empty_steps_is_identity(train_df):
    pipeline = PreprocessingPipeline([])
    out = pipeline.fit_transform(train_df)
    pd.testing.assert_frame_equal(out, train_df)


def test_custom_step_can_be_added():
    class DoubleStep(PreprocessingStep):
        def fit(self, df):
            return self
        def transform(self, df):
            result = df.copy()
            result["sensor_01"] = result["sensor_01"] * 2
            return result

    df = pd.DataFrame({"sensor_01": [1.0, 2.0, 3.0]})
    pipeline = PreprocessingPipeline([DoubleStep()])
    out = pipeline.fit_transform(df)
    np.testing.assert_array_equal(out["sensor_01"].values, [2.0, 4.0, 6.0])
