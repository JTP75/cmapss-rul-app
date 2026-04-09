"""Tests for backend/validation/validators.py"""
import pytest
from backend.validation.validators import validate_predict_input, validate_train_input
from config.ConfigConst import FEATURE_COLUMNS


def _valid_record():
    return {col: 1.0 for col in FEATURE_COLUMNS}


def _valid_predict_body(n=2):
    return {"sensor_data": [_valid_record() for _ in range(n)]}


# ---------------------------------------------------------------------------
# predict validation
# ---------------------------------------------------------------------------

def test_valid_predict_passes():
    records, errors = validate_predict_input(_valid_predict_body())
    assert errors == []
    assert len(records) == 2


def test_predict_not_dict():
    _, errors = validate_predict_input([1, 2, 3])
    assert len(errors) > 0


def test_predict_missing_sensor_data():
    _, errors = validate_predict_input({})
    assert any("sensor_data" in e for e in errors)


def test_predict_empty_sensor_data():
    _, errors = validate_predict_input({"sensor_data": []})
    assert len(errors) > 0


def test_predict_missing_columns():
    record = {"op_setting_01": 1.0}  # missing all other columns
    _, errors = validate_predict_input({"sensor_data": [record]})
    assert len(errors) > 0


def test_predict_non_numeric_value():
    record = _valid_record()
    record["sensor_01"] = "not_a_number"
    _, errors = validate_predict_input({"sensor_data": [record]})
    assert any("sensor_01" in e for e in errors)


def test_predict_record_not_dict():
    _, errors = validate_predict_input({"sensor_data": ["not_a_dict"]})
    assert len(errors) > 0


def test_predict_optional_model_id_ignored():
    body = _valid_predict_body()
    body["model_id"] = 99
    records, errors = validate_predict_input(body)
    assert errors == []


# ---------------------------------------------------------------------------
# train validation
# ---------------------------------------------------------------------------

def test_valid_train_passes():
    body = {"model_type": "naive", "model_name": "my_model"}
    data, errors = validate_train_input(body)
    assert errors == []


def test_train_missing_model_type():
    _, errors = validate_train_input({"model_name": "foo"})
    assert any("model_type" in e for e in errors)


def test_train_invalid_model_type():
    _, errors = validate_train_input({"model_type": "alien_ai", "model_name": "foo"})
    assert any("alien_ai" in e for e in errors)


def test_train_missing_model_name():
    _, errors = validate_train_input({"model_type": "naive"})
    assert any("model_name" in e for e in errors)


def test_train_invalid_dataset_ids():
    body = {"model_type": "naive", "model_name": "x", "dataset_ids": [99]}
    _, errors = validate_train_input(body)
    assert len(errors) > 0


def test_train_valid_dataset_ids():
    body = {"model_type": "naive", "model_name": "x", "dataset_ids": [1, 2]}
    _, errors = validate_train_input(body)
    assert errors == []


def test_train_invalid_unit_numbers():
    body = {"model_type": "naive", "model_name": "x", "unit_numbers": [-1, 0]}
    _, errors = validate_train_input(body)
    assert len(errors) > 0
