"""POST /api/v1/train"""

from flask import request, jsonify, current_app

from backend.api.v1 import v1_bp
from backend.database.connection import get_db
from backend.database.dao import job_dao
from backend.validation.validators import validate_train_input
from backend.services import training_service


@v1_bp.route("/train", methods=["POST"])
def train():
    """
    Start a model training job.
    ---
    tags:
      - Training
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required:
            - model_type
            - model_name
          properties:
            model_type:
              type: string
              description: One of naive, linear_regression, svr, random_forest
            model_name:
              type: string
              description: Name for the model version
            dataset_ids:
              type: array
              items:
                type: integer
              description: Dataset ids to train on (1-4, defaults to all)
            unit_numbers:
              type: array
              items:
                type: integer
              description: Specific engine units to train on (all if omitted)
            hyperparams:
              type: object
              description: Optional model-type-specific hyperparameters
    responses:
      202:
        description: Training job created
      400:
        description: Validation error
    """
    data = request.get_json(force=True, silent=True) or {}
    cleaned, errors = validate_train_input(data)
    if errors:
        return jsonify({"errors": errors}), 400

    model_type = cleaned["model_type"]
    model_name = cleaned["model_name"]
    dataset_ids = cleaned.get("dataset_ids") or [1, 2, 3, 4]
    unit_numbers = cleaned.get("unit_numbers")
    hyperparams = cleaned.get("hyperparams") or {}
    n_folds = max(2, int(data.get("n_folds", 5)))

    conn = get_db()
    job_id = job_dao.create_job(
        conn,
        job_type="train",
        params={
            "model_type": model_type,
            "model_name": model_name,
            "dataset_ids": dataset_ids,
            "unit_numbers": unit_numbers,
            "n_folds": n_folds,
        },
    )

    db_path = current_app.config["DATABASE"]
    training_service.start_training_job(
        db_path=db_path,
        job_id=job_id,
        model_type=model_type,
        model_name=model_name,
        dataset_ids=dataset_ids,
        unit_numbers=unit_numbers,
        hyperparams=hyperparams,
        n_folds=n_folds,
    )

    return jsonify({"job_id": job_id, "status": "PENDING", "message": "Training job created."}), 202
