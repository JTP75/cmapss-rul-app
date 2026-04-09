"""POST /api/v1/predict and POST /api/v1/predict/simulate"""

from flask import request, jsonify

from backend.api.v1 import v1_bp
from backend.database.connection import get_db
from backend.validation.validators import validate_predict_input
from backend.services import prediction_service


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
        return jsonify(result), 200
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
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
