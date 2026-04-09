"""Tests for backend/preprocessing/normalization.py"""
import numpy as np
import pandas as pd
import pytest
from backend.preprocessing.normalization import ZScoreNormalizer
from config.ConfigConst import FEATURE_COLUMNS


@pytest.fixture
def feature_df():
    """Small DataFrame with all FEATURE_COLUMNS present."""
    rng = np.random.default_rng(1)
    n = 50
    data = {col: rng.uniform(10, 100, n) for col in FEATURE_COLUMNS}
    data["unit_number"] = [1] * n
    data["n_cycles"] = list(range(1, n + 1))
    return pd.DataFrame(data)


def test_normalized_mean_near_zero(feature_df):
    norm = ZScoreNormalizer()
    out = norm.fit_transform(feature_df)
    for col in FEATURE_COLUMNS:
        if col in out.columns:
            assert abs(out[col].mean()) < 1e-6, f"{col} mean not near zero"


def test_normalized_std_near_one(feature_df):
    norm = ZScoreNormalizer()
    out = norm.fit_transform(feature_df)
    for col in FEATURE_COLUMNS:
        if col in out.columns:
            assert abs(out[col].std() - 1.0) < 0.05, f"{col} std not near 1"


def test_non_feature_columns_unchanged(feature_df):
    norm = ZScoreNormalizer()
    out = norm.fit_transform(feature_df)
    assert list(out["unit_number"]) == list(feature_df["unit_number"])
    assert list(out["n_cycles"]) == list(feature_df["n_cycles"])


def test_zero_variance_column_does_not_produce_nan():
    data = {col: [5.0] * 10 for col in FEATURE_COLUMNS}
    data["unit_number"] = list(range(10))
    df = pd.DataFrame(data)
    norm = ZScoreNormalizer()
    out = norm.fit_transform(df)
    assert not out[FEATURE_COLUMNS].isnull().any().any()


def test_transform_before_fit_raises():
    norm = ZScoreNormalizer()
    with pytest.raises(RuntimeError):
        norm.transform(pd.DataFrame({"op_setting_01": [1.0]}))


def test_inference_uses_training_distribution(feature_df):
    """Transform on new data uses training mean/std, not the new data's."""
    norm = ZScoreNormalizer()
    norm.fit(feature_df)

    new_data = feature_df.copy()
    new_data[FEATURE_COLUMNS] += 1000.0  # shift all values
    out = norm.transform(new_data)
    # shifted data normalized with original stats should give large positive means
    for col in FEATURE_COLUMNS:
        if col in out.columns:
            assert out[col].mean() > 5.0
