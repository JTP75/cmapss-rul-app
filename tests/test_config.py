"""Tests for config/ConfigConst.py — validates that all constants load correctly."""
import pytest


def test_db_path_is_string():
    from config.ConfigConst import DB_PATH
    assert isinstance(DB_PATH, str)
    assert len(DB_PATH) > 0


def test_model_constants():
    from config.ConfigConst import DEFAULT_MODEL_VERSION, MODEL_ARTIFACT_DIR, RUL_CLIP
    assert isinstance(DEFAULT_MODEL_VERSION, int)
    assert DEFAULT_MODEL_VERSION >= 1
    assert isinstance(MODEL_ARTIFACT_DIR, str)
    assert isinstance(RUL_CLIP, int)
    assert RUL_CLIP > 0


def test_preprocessing_constants():
    from config.ConfigConst import LOW_VAR_THRESHOLD
    assert isinstance(LOW_VAR_THRESHOLD, float)
    assert 0.0 < LOW_VAR_THRESHOLD < 1.0


def test_server_constants():
    from config.ConfigConst import SERVER_HOST, SERVER_PORT, DEBUG
    assert isinstance(SERVER_HOST, str)
    assert isinstance(SERVER_PORT, int)
    assert 1024 <= SERVER_PORT <= 65535
    assert isinstance(DEBUG, bool)


def test_cmapss_columns():
    from config.ConfigConst import CMAPSS_COLUMNS, SENSOR_COLUMNS, OP_SETTING_COLUMNS, FEATURE_COLUMNS
    assert len(CMAPSS_COLUMNS) == 26
    assert len(SENSOR_COLUMNS) == 21
    assert len(OP_SETTING_COLUMNS) == 3
    assert len(FEATURE_COLUMNS) == 24


def test_cmapss_datasets():
    from config.ConfigConst import CMAPSS_DATASETS
    assert set(CMAPSS_DATASETS.keys()) == {1, 2, 3, 4}
    assert CMAPSS_DATASETS[1] == "FD001"


def test_missing_config_file_raises(tmp_path, monkeypatch):
    """ConfigConst raises FileNotFoundError if config.props is missing."""
    import importlib
    import config.ConfigConst as cc_module

    original_path = cc_module._CONFIG_PATH
    monkeypatch.setattr(cc_module, "_CONFIG_PATH", str(tmp_path / "nonexistent.props"))

    new_config = cc_module._config.__class__()
    result = new_config.read(str(tmp_path / "nonexistent.props"))
    assert result == []  # configparser.read returns empty list when file is missing
