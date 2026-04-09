"""Tests for backend/models/naive_forecaster.py"""
import json
import os
import numpy as np
import pytest
from backend.models.naive_forecaster import NaiveForecaster


@pytest.fixture
def trained_naive():
    m = NaiveForecaster()
    X = np.zeros((10, 5))
    y = np.array([100, 80, 60, 40, 20, 10, 90, 70, 50, 30], dtype=float)
    m.train(X, y)
    return m


def test_predict_before_train_raises():
    m = NaiveForecaster()
    with pytest.raises(RuntimeError):
        m.predict(np.zeros((3, 5)))


def test_train_stores_mean_rul(trained_naive):
    assert trained_naive.mean_rul == pytest.approx(55.0)


def test_predict_returns_constant_array(trained_naive):
    preds = trained_naive.predict(np.zeros((7, 5)))
    assert len(preds) == 7
    assert np.all(preds == pytest.approx(55.0))


def test_train_returns_metrics(trained_naive):
    X = np.zeros((10, 5))
    y = np.array([100, 80, 60, 40, 20, 10, 90, 70, 50, 30], dtype=float)
    m = NaiveForecaster()
    metrics = m.train(X, y)
    assert set(metrics.keys()) == {"rmse", "mape", "smape"}
    assert all(v >= 0 for v in metrics.values())


def test_evaluate_returns_metrics(trained_naive):
    metrics = trained_naive.evaluate(np.zeros((5, 5)), np.array([50, 60, 70, 40, 55], dtype=float))
    assert "rmse" in metrics


def test_save_and_load_round_trip(trained_naive, tmp_path):
    path = str(tmp_path / "naive.json")
    trained_naive.save(path)
    assert os.path.exists(path)

    m2 = NaiveForecaster()
    m2.load(path)
    assert m2.mean_rul == pytest.approx(55.0)

    preds = m2.predict(np.zeros((3, 5)))
    assert np.all(preds == pytest.approx(55.0))


def test_save_untrained_raises(tmp_path):
    m = NaiveForecaster()
    with pytest.raises(RuntimeError):
        m.save(str(tmp_path / "naive.json"))


def test_artifact_is_readable_json(trained_naive, tmp_path):
    path = str(tmp_path / "naive.json")
    trained_naive.save(path)
    with open(path) as f:
        data = json.load(f)
    assert "mean_rul" in data
    assert data["mean_rul"] == pytest.approx(55.0)
