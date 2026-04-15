"""
factory.py — ModelFactory: creates ModelWrapper instances from type strings.

New model types are registered by calling ModelFactory.register(). The factory
is pre-populated with all bundled types. To add a custom model:

    from backend.models.factory import ModelFactory
    from backend.models.sklearn_wrapper import SklearnModelWrapper
    from sklearn.ensemble import GradientBoostingRegressor

    ModelFactory.register(
        "gradient_boosting",
        lambda **kw: SklearnModelWrapper(GradientBoostingRegressor, "gradient_boosting", **kw)
    )
"""

from __future__ import annotations

import logging
from typing import Callable, Any

from backend.models.base import ModelWrapper
from backend.models.pytorch_wrapper import PyTorchModelWrapper
from backend.models.simple_lstm import LSTMRegressor

logger = logging.getLogger(__name__)

# Registry: model_type string -> factory callable(**kwargs) -> ModelWrapper
_registry: dict[str, Callable[..., ModelWrapper]] = {}


class ModelFactory:
    """Factory for creating ModelWrapper instances from type strings."""

    @classmethod
    def register(cls, model_type: str, constructor: Callable[..., ModelWrapper]) -> None:
        """
        Register a new model type.

        Args:
            model_type:  String identifier (e.g. "gradient_boosting").
            constructor: Callable(**kwargs) -> ModelWrapper.
        """
        if model_type in _registry:
            logger.warning("ModelFactory: overwriting existing registration for '%s'.", model_type)
        _registry[model_type] = constructor
        logger.debug("ModelFactory: registered model type '%s'.", model_type)

    @classmethod
    def create(cls, model_type: str, **kwargs: Any) -> ModelWrapper:
        """
        Instantiate a model by type string.

        Args:
            model_type: Registered model type string.
            **kwargs:   Hyperparameters forwarded to the constructor.

        Returns:
            A ModelWrapper instance (untrained).

        Raises:
            ValueError: If model_type is not registered.
        """
        if model_type not in _registry:
            available = sorted(_registry.keys())
            raise ValueError(
                f"Unknown model type: '{model_type}'. "
                f"Registered types: {available}"
            )
        return _registry[model_type](**kwargs)

    @classmethod
    def registered_types(cls) -> list[str]:
        return sorted(_registry.keys())


# ---------------------------------------------------------------------------
# Built-in registrations
# ---------------------------------------------------------------------------

def _register_defaults() -> None:
    from backend.models.naive_forecaster import NaiveForecaster
    from backend.models.sklearn_wrapper import SklearnModelWrapper
    from sklearn.linear_model import LinearRegression
    from sklearn.svm import SVR
    from sklearn.ensemble import RandomForestRegressor

    ModelFactory.register("naive", lambda **kw: NaiveForecaster())

    ModelFactory.register(
        "linear_regression",
        lambda **kw: SklearnModelWrapper(LinearRegression, "linear_regression", **kw),
    )
    ModelFactory.register(
        "svr",
        lambda **kw: SklearnModelWrapper(
            SVR, "svr",
            kernel=kw.pop("kernel", "rbf"),
            C=kw.pop("C", 10),
            epsilon=kw.pop("epsilon", 10),
            **kw,
        ),
    )
    ModelFactory.register(
        "random_forest",
        lambda **kw: SklearnModelWrapper(
            RandomForestRegressor, "random_forest",
            n_estimators=kw.pop("n_estimators", 100),
            random_state=kw.pop("random_state", 42),
            **kw,
        ),
    )
    ModelFactory.register(
        "simple_lstm",
        lambda **kw: PyTorchModelWrapper(
            model_class=LSTMRegressor,
            model_type="simple_lstm",
            input_size=kw.pop("input_size", 23),
            hidden_size=kw.pop("hidden_size", 64),
            num_layers=kw.pop("num_layers", 2),
            dropout=kw.pop("dropout", 0.2),
            epochs=kw.pop("epochs", 50),
            lr=kw.pop("lr", 1e-3),
            **kw,
        )
    )


_register_defaults()
