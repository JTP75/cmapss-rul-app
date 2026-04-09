"""Tests for backend/models/factory.py"""
import pytest
from backend.models.factory import ModelFactory
from backend.models.naive_forecaster import NaiveForecaster
from backend.models.sklearn_wrapper import SklearnModelWrapper
from backend.models.base import ModelWrapper


def test_create_naive_returns_naive_forecaster():
    m = ModelFactory.create("naive")
    assert isinstance(m, NaiveForecaster)


def test_create_linear_regression():
    m = ModelFactory.create("linear_regression")
    assert isinstance(m, SklearnModelWrapper)
    assert m.model_type == "linear_regression"


def test_create_svr():
    m = ModelFactory.create("svr")
    assert isinstance(m, SklearnModelWrapper)
    assert m.model_type == "svr"


def test_create_random_forest():
    m = ModelFactory.create("random_forest")
    assert isinstance(m, SklearnModelWrapper)
    assert m.model_type == "random_forest"


def test_create_unknown_type_raises():
    with pytest.raises(ValueError, match="Unknown model type"):
        ModelFactory.create("nonexistent_model")


def test_registered_types_returns_list():
    types = ModelFactory.registered_types()
    assert isinstance(types, list)
    assert "naive" in types
    assert "random_forest" in types


def test_register_custom_type():
    class DummyWrapper(ModelWrapper):
        def train(self, X, y): return {}
        def predict(self, X):
            import numpy as np
            return np.zeros(len(X))
        def evaluate(self, X, y): return {}
        def save(self, path): pass
        def load(self, path): pass

    ModelFactory.register("dummy_test", lambda **kw: DummyWrapper("dummy_test"))
    m = ModelFactory.create("dummy_test")
    assert isinstance(m, DummyWrapper)


def test_random_forest_accepts_hyperparams():
    m = ModelFactory.create("random_forest", n_estimators=10)
    assert m.estimator.n_estimators == 10
