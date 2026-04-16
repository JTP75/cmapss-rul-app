"""POST /api/v1/predict and POST /api/v1/predict/simulate"""

import math

from flask import request, jsonify

from backend.api.v1 import v1_bp
from backend.database.connection import get_db
from backend.validation.validators import validate_predict_input, validate_predict_window_input
from backend.services import prediction_service


def _sanitize(obj):
    """Recursively replace inf/nan floats with None so jsonify never sees them."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


@v1_bp.route("/predict", methods=["POST"])
def predict():
    """
    Predict RUL from sensor data.
    ---
    tags:
      - Predictions
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required:
            - sensor_data
          properties:
            model_id:
              type: integer
              description: Model to use (uses active model if omitted)
            sensor_data:
              type: array
              items:
                type: object
                description: One record per engine cycle with all sensor/op_setting columns
    responses:
      200:
        description: Predictions returned
      400:
        description: Validation error
      404:
        description: Model not found
    """
    data = request.get_json(force=True, silent=True) or {}
    records, errors = validate_predict_input(data)
    if errors:
        return jsonify({"errors": errors}), 400

    model_id = data.get("model_id")
    conn = get_db()
    try:
        result = prediction_service.predict(conn, records, model_id=model_id)
        return jsonify(_sanitize(result)), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404


@v1_bp.route("/predict/simulate", methods=["POST"])
def simulate():
    """
    Simulate predictions using stored CMAPSS test data and compare against ground truth.
    ---
    tags:
      - Predictions
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required:
            - dataset_id
          properties:
            dataset_id:
              type: integer
              description: CMAPSS dataset id (1-4)
            unit_numbers:
              type: array
              items:
                type: integer
              description: Engine unit numbers to simulate (all if omitted)
            model_id:
              type: integer
              description: Model to use (uses active model if omitted)
    responses:
      200:
        description: Simulation results with predictions and metrics
      400:
        description: Validation error
      404:
        description: Model or data not found
    """
    data = request.get_json(force=True, silent=True) or {}
    dataset_id = data.get("dataset_id")
    if not isinstance(dataset_id, int) or dataset_id not in (1, 2, 3, 4):
        return jsonify({"error": "dataset_id must be an integer between 1 and 4."}), 400

    unit_numbers = data.get("unit_numbers")
    model_id = data.get("model_id")
    conn = get_db()
    try:
        result = prediction_service.simulate(conn, dataset_id, unit_numbers, model_id=model_id)
        return jsonify(_sanitize(result)), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404


@v1_bp.route("/predict/window", methods=["POST"])
def predict_window():
    """
    Predict RUL for engines at a specific cycle within a chosen window, with auto-computed GT RUL.
    ---
    tags:
      - Predictions
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required:
            - dataset_id
            - split
            - cycle_start
            - cycle_end
          properties:
            dataset_id:
              type: integer
              description: CMAPSS dataset id (1-4)
            split:
              type: string
              enum: [train, test]
              description: Data split to query
            cycle_start:
              type: integer
              description: start of the window (inclusive, for context)
            cycle_end:
              type: integer
              description: end of the window; prediction is made at this cycle
            unit_numbers:
              type: array
              items:
                type: integer
              description: engine unit numbers (all if omitted)
            model_id:
              type: integer
              description: model to use (uses active model if omitted)
    responses:
      200:
        description: window predictions with auto-computed GT RUL and metrics
      400:
        description: validation error
      404:
        description: model or data not found
    """
    data = request.get_json(force=True, silent=True) or {}
    cleaned, errors = validate_predict_window_input(data)
    if errors:
        return jsonify({"errors": errors}), 400

    conn = get_db()
    try:
        result = prediction_service.predict_window(
            conn,
            dataset_id=cleaned["dataset_id"],
            split=cleaned["split"],
            cycle_start=cleaned["cycle_start"],
            cycle_end=cleaned["cycle_end"],
            unit_numbers=cleaned.get("unit_numbers"),
            model_id=cleaned.get("model_id"),
        )
        return jsonify(_sanitize(result)), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
