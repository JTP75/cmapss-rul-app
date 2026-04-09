"""Model registry endpoints."""

from flask import request, jsonify

from backend.api.v1 import v1_bp
from backend.database.connection import get_db
from backend.database.dao import model_dao
from backend.services import model_service


@v1_bp.route("/models", methods=["GET"])
def list_models():
    """
    List all registered models.
    ---
    tags:
      - Models
    responses:
      200:
        description: List of models
    """
    conn = get_db()
    return jsonify({"models": model_dao.list_models(conn)}), 200


@v1_bp.route("/models/<int:model_id>", methods=["GET"])
def get_model(model_id):
    """
    Get a model by id.
    ---
    tags:
      - Models
    parameters:
      - name: model_id
        in: path
        type: integer
        required: true
    responses:
      200:
        description: Model record
      404:
        description: Not found
    """
    conn = get_db()
    record = model_dao.get_model(conn, model_id)
    if record is None:
        return jsonify({"error": f"Model {model_id} not found."}), 404
    return jsonify(record), 200


@v1_bp.route("/models/<int:model_id>/activate", methods=["POST"])
def activate_model(model_id):
    """
    Set a model as the active default model.
    ---
    tags:
      - Models
    parameters:
      - name: model_id
        in: path
        type: integer
        required: true
    responses:
      200:
        description: Model activated
      404:
        description: Not found
    """
    conn = get_db()
    try:
        model_service.activate_model(conn, model_id)
        return jsonify({"message": f"Model {model_id} is now active."}), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404


@v1_bp.route("/models/<int:model_id>", methods=["DELETE"])
def delete_model(model_id):
    """
    Delete a model and its artifact.
    ---
    tags:
      - Models
    parameters:
      - name: model_id
        in: path
        type: integer
        required: true
    responses:
      200:
        description: Model deleted
      404:
        description: Not found
    """
    conn = get_db()
    try:
        model_service.delete_model(conn, model_id)
        return jsonify({"message": f"Model {model_id} deleted."}), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
