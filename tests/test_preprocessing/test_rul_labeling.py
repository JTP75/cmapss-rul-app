"""Tests for backend/preprocessing/rul_labeling.py"""
import pandas as pd
import pytest
from backend.preprocessing.rul_labeling import RulLabeler


@pytest.fixture
def simple_df():
    """Two engines: engine 1 has 5 cycles, engine 2 has 3 cycles."""
    return pd.DataFrame({
        "unit_number": [1, 1, 1, 1, 1, 2, 2, 2],
        "n_cycles":    [1, 2, 3, 4, 5, 1, 2, 3],
        "sensor_01":   [0.1] * 8,
    })


def test_last_cycle_has_rul_zero(simple_df):
    labeler = RulLabeler(clip=125)
    out = labeler.fit_transform(simple_df)
    last_cycles = out.groupby("unit_number").apply(lambda g: g.sort_values("n_cycles").iloc[-1], include_groups=False)
    assert all(last_cycles["rul"] == 0)


def test_rul_decreases_monotonically(simple_df):
    labeler = RulLabeler(clip=125)
    out = labeler.fit_transform(simple_df)
    for _, group in out.groupby("unit_number"):
        rul_vals = group.sort_values("n_cycles")["rul"].values
        assert all(rul_vals[i] >= rul_vals[i + 1] for i in range(len(rul_vals) - 1))


def test_rul_clipped_at_threshold():
    df = pd.DataFrame({
        "unit_number": [1] * 200,
        "n_cycles": list(range(1, 201)),
        "sensor_01": [0.5] * 200,
    })
    labeler = RulLabeler(clip=125)
    out = labeler.fit_transform(df)
    assert out["rul"].max() == 125


def test_rul_column_added(simple_df):
    labeler = RulLabeler(clip=125)
    out = labeler.fit_transform(simple_df)
    assert "rul" in out.columns


def test_missing_columns_raises():
    labeler = RulLabeler()
    with pytest.raises(ValueError):
        labeler.transform(pd.DataFrame({"sensor_01": [1, 2, 3]}))
