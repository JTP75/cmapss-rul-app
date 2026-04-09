"""Shared pytest fixtures for the RUL Prediction System test suite."""

import os
import tempfile
import sqlite3
import pytest
import numpy as np
import pandas as pd


@pytest.fixture(scope="session")
def app():
    """Flask app with an in-memory SQLite database (no CMAPSS seeding)."""
    import importlib
    import backend

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    test_config = {
        "DATABASE": db_path,
        "TESTING": True,
        "DEBUG": False,
    }

    # Patch seed so it doesn't attempt to load CMAPSS files during tests
    import unittest.mock as mock
    with mock.patch("backend.database.seed.seed_cmapss_data"):
        application = backend.create_app(test_config=test_config)

    yield application

    os.unlink(db_path)


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


@pytest.fixture
def db(app):
    """Standalone SQLite connection to the test database."""
    from backend.database.connection import get_db_standalone
    conn = get_db_standalone(app.config["DATABASE"])
    yield conn
    conn.close()


@pytest.fixture
def sample_sensor_df():
    """5-row DataFrame of valid sensor data matching CMAPSS column names."""
    from config.ConfigConst import CMAPSS_COLUMNS
    rng = np.random.default_rng(42)
    rows = 5
    data = {col: rng.uniform(0, 100, rows) for col in CMAPSS_COLUMNS}
    data["unit_number"] = [1] * rows
    data["n_cycles"] = list(range(1, rows + 1))
    return pd.DataFrame(data)


@pytest.fixture
def sample_train_df():
    """Small training dataset: 3 engines × 30 cycles with monotone degradation."""
    from config.ConfigConst import CMAPSS_COLUMNS
    rng = np.random.default_rng(0)
    records = []
    for unit in range(1, 4):
        for cycle in range(1, 31):
            row = {col: rng.uniform(0, 100) for col in CMAPSS_COLUMNS}
            row["unit_number"] = unit
            row["n_cycles"] = cycle
            records.append(row)
    return pd.DataFrame(records)
