"""Tests for backend/models/base.py — verifies the ABC contract."""
import pytest
import numpy as np
from backend.models.base import ModelWrapper


def test_cannot_instantiate_abstract_class():
    with pytest.raises(TypeError):
        ModelWrapper("test")  # type: ignore


def test_subclass_must_implement_all_methods():
    """A subclass missing any abstract method should still fail to instantiate."""
    class IncompleteWrapper(ModelWrapper):
        def train(self, X, y): ...
        # missing predict, evaluate, save, load

    with pytest.raises(TypeError):
        IncompleteWrapper("incomplete")


def test_concrete_subclass_instantiates():
    class ConcreteWrapper(ModelWrapper):
        def train(self, X, y): return {}
        def predict(self, X): return np.zeros(len(X))
        def evaluate(self, X, y): return {}
        def save(self, path): pass
        def load(self, path): pass

    w = ConcreteWrapper("test_type")
    assert w.model_type == "test_type"
    assert w.metadata == {}


def test_compute_metrics_available_to_subclass():
    class ConcreteWrapper(ModelWrapper):
        def train(self, X, y): return self._compute_metrics(y, self.predict(X))
        def predict(self, X): return np.ones(len(X)) * 50.0
        def evaluate(self, X, y): return self._compute_metrics(y, self.predict(X))
        def save(self, path): pass
        def load(self, path): pass

    w = ConcreteWrapper("test")
    y_true = np.array([40.0, 60.0, 50.0])
    metrics = w.evaluate(np.zeros((3, 5)), y_true)
    assert "rmse" in metrics
    assert "mape" in metrics
    assert "smape" in metrics
    assert metrics["rmse"] >= 0
