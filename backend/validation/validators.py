"""
validators.py -- Input validation for API endpoints.

Validation failures are logged at WARNING level with full detail so they are
visible in server logs. Callers receive a structured errors list to return
in a 400 response.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.validation.schemas import (
    PREDICT_REQUIRED_COLUMNS,
    VALID_MODEL_TYPES,
    VALID_DATASET_IDS,
)

logger = logging.getLogger(__name__)


def validate_predict_input(data: Any) -> tuple[list[dict], list[str]]:
    """
    Validate the body of POST /api/v1/predict.

    Returns:
        (records, errors) -- records is the cleaned sensor_data list,
        errors is a list of human-readable error strings (empty = valid).
    """
    errors: list[str] = []

    if not isinstance(data, dict):
        errors.append("Request body must be a JSON object.")
        _log_errors(errors, "predict")
        return [], errors

    sensor_data = data.get("sensor_data")
    if sensor_data is None:
        errors.append("Missing required field: 'sensor_data'.")
        _log_errors(errors, "predict")
        return [], errors

    if not isinstance(sensor_data, list) or len(sensor_data) == 0:
        errors.append("'sensor_data' must be a non-empty list of records.")
        _log_errors(errors, "predict")
        return [], errors

    for i, record in enumerate(sensor_data):
        if not isinstance(record, dict):
            errors.append(f"Record {i}: must be a JSON object.")
            continue

        missing = [col for col in PREDICT_REQUIRED_COLUMNS if col not in record]
        if missing:
            errors.append(f"Record {i}: missing columns: {missing}.")

        for col in PREDICT_REQUIRED_COLUMNS:
            if col in record:
                try:
                    float(record[col])
                except (TypeError, ValueError):
                    errors.append(f"Record {i}: column '{col}' must be numeric, got {record[col]!r}.")

    if errors:
        _log_errors(errors, "predict")
        return [], errors

    return sensor_data, []


def validate_train_input(data: Any) -> tuple[dict, list[str]]:
    """
    Validate the body of POST /api/v1/train.

    Returns:
        (cleaned_data, errors)
    """
    errors: list[str] = []

    if not isinstance(data, dict):
        errors.append("Request body must be a JSON object.")
        _log_errors(errors, "train")
        return {}, errors

    model_type = data.get("model_type")
    if model_type is None:
        errors.append("Missing required field: 'model_type'.")
    elif model_type not in VALID_MODEL_TYPES:
        errors.append(
            f"Invalid model_type '{model_type}'. Valid types: {sorted(VALID_MODEL_TYPES)}."
        )

    model_name = data.get("model_name")
    if model_name is None:
        errors.append("Missing required field: 'model_name'.")
    elif not isinstance(model_name, str) or not model_name.strip():
        errors.append("'model_name' must be a non-empty string.")

    dataset_ids = data.get("dataset_ids")
    if dataset_ids is not None:
        if not isinstance(dataset_ids, list):
            errors.append("'dataset_ids' must be a list of integers.")
        else:
            invalid = [d for d in dataset_ids if d not in VALID_DATASET_IDS]
            if invalid:
                errors.append(f"Invalid dataset_ids: {invalid}. Valid ids: {sorted(VALID_DATASET_IDS)}.")

    unit_numbers = data.get("unit_numbers")
    if unit_numbers is not None:
        if not isinstance(unit_numbers, list):
            errors.append("'unit_numbers' must be a list of integers or null.")
        elif not all(isinstance(u, int) and u > 0 for u in unit_numbers):
            errors.append("All 'unit_numbers' must be positive integers.")

    if errors:
        _log_errors(errors, "train")
        return {}, errors

    return data, []


def validate_predict_window_input(data: Any) -> tuple[dict, list[str]]:
    """
    Validate the body of POST /api/v1/predict/window.

    Required: dataset_id, split, cycle_start, cycle_end
    Optional: unit_numbers, model_id

    Returns:
        (cleaned_data, errors)
    """
    errors: list[str] = []

    if not isinstance(data, dict):
        errors.append("Request body must be a JSON object.")
        _log_errors(errors, "predict_window")
        return {}, errors

    dataset_id = data.get("dataset_id")
    if not isinstance(dataset_id, int) or dataset_id not in (1, 2, 3, 4):
        errors.append("dataset_id must be an integer between 1 and 4.")

    split = data.get("split")
    if split not in ("train", "test"):
        errors.append("split must be 'train' or 'test'.")

    cycle_start = data.get("cycle_start")
    if not isinstance(cycle_start, int) or cycle_start < 1:
        errors.append("cycle_start must be a positive integer.")

    cycle_end = data.get("cycle_end")
    if not isinstance(cycle_end, int) or cycle_end < 1:
        errors.append("cycle_end must be a positive integer.")

    if isinstance(cycle_start, int) and isinstance(cycle_end, int) and cycle_start > cycle_end:
        errors.append("cycle_start must be <= cycle_end.")

    unit_numbers = data.get("unit_numbers")
    if unit_numbers is not None:
        if not isinstance(unit_numbers, list):
            errors.append("'unit_numbers' must be a list of integers or null.")
        elif not all(isinstance(u, int) and u > 0 for u in unit_numbers):
            errors.append("All 'unit_numbers' must be positive integers.")

    if errors:
        _log_errors(errors, "predict_window")
        return {}, errors

    return data, []


def _log_errors(errors: list[str], endpoint: str) -> None:
    logger.warning(
        "Validation failed on endpoint '%s' (%d error(s)):\n  %s",
        endpoint, len(errors), "\n  ".join(errors),
    )
