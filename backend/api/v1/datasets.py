"""Dataset metadata and sensor data endpoints."""

from flask import request, jsonify

from backend.api.v1 import v1_bp
from backend.database.connection import get_db
from backend.services import dataset_service


@v1_bp.route("/datasets", methods=["GET"])
def list_datasets():
    """
    List all CMAPSS datasets.
    ---
    tags:
      - Datasets
    responses:
      200:
        description: List of dataset metadata records
    """
    conn = get_db()
    return jsonify({"datasets": dataset_service.list_datasets(conn)}), 200


@v1_bp.route("/datasets/<int:dataset_id>", methods=["GET"])
def get_dataset(dataset_id):
    """
    Get metadata for a specific dataset.
    ---
    tags:
      - Datasets
    parameters:
      - name: dataset_id
        in: path
        type: integer
        required: true
    responses:
      200:
        description: Dataset metadata
      404:
        description: Not found
    """
    conn = get_db()
    record = dataset_service.get_dataset(conn, dataset_id)
    if record is None:
        return jsonify({"error": f"Dataset {dataset_id} not found."}), 404
    return jsonify(record), 200


@v1_bp.route("/datasets/<int:dataset_id>/engines", methods=["GET"])
def get_engines(dataset_id):
    """
    List engine units in a dataset.
    ---
    tags:
      - Datasets
    parameters:
      - name: dataset_id
        in: path
        type: integer
        required: true
      - name: split
        in: query
        type: string
        default: train
        description: train or test
    responses:
      200:
        description: List of engine unit numbers with cycle counts
      404:
        description: Dataset not found
    """
    split = request.args.get("split", "train")
    if split not in ("train", "test"):
        return jsonify({"error": "split must be 'train' or 'test'."}), 400
    conn = get_db()
    if dataset_service.get_dataset(conn, dataset_id) is None:
        return jsonify({"error": f"Dataset {dataset_id} not found."}), 404
    engines = dataset_service.get_engines(conn, dataset_id, split=split)
    return jsonify({"dataset_id": dataset_id, "split": split, "engines": engines}), 200


@v1_bp.route("/datasets/<int:dataset_id>/engines/<int:unit_number>/sensors", methods=["GET"])
def get_sensor_data(dataset_id, unit_number):
    """
    Get all sensor readings for a specific engine.
    ---
    tags:
      - Datasets
    parameters:
      - name: dataset_id
        in: path
        type: integer
        required: true
      - name: unit_number
        in: path
        type: integer
        required: true
      - name: split
        in: query
        type: string
        default: test
        description: train or test
    responses:
      200:
        description: Sensor time series for the engine
      404:
        description: Dataset or engine not found
    """
    from backend.database.dao.dataset_dao import get_sensor_data as dao_get
    split = request.args.get("split", "test")
    if split not in ("train", "test"):
        return jsonify({"error": "split must be 'train' or 'test'."}), 400
    conn = get_db()
    rows = dao_get(conn, dataset_id, unit_number, split=split)
    if not rows:
        return jsonify({"error": f"No data found for dataset {dataset_id}, unit {unit_number}, split {split}."}), 404
    return jsonify({"dataset_id": dataset_id, "unit_number": unit_number, "split": split, "sensor_data": rows}), 200
