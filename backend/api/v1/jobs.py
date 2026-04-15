"""Job status endpoints."""

from flask import jsonify

from backend.api.v1 import v1_bp
from backend.database.connection import get_db
from backend.database.dao import job_dao
from backend.services import training_metrics


@v1_bp.route("/jobs", methods=["GET"])
def list_jobs():
    """
    List all training jobs.
    ---
    tags:
      - Jobs
    responses:
      200:
        description: List of jobs
    """
    conn = get_db()
    return jsonify({"jobs": job_dao.list_jobs(conn)}), 200


@v1_bp.route("/jobs/<int:job_id>", methods=["GET"])
def get_job(job_id):
    """
    Get a specific job by id.
    ---
    tags:
      - Jobs
    parameters:
      - name: job_id
        in: path
        type: integer
        required: true
    responses:
      200:
        description: Job record
      404:
        description: Not found
    """
    conn = get_db()
    job = job_dao.get_job(conn, job_id)
    if job is None:
        return jsonify({"error": f"Job {job_id} not found."}), 404
    return jsonify(job), 200


@v1_bp.route("/jobs/<int:job_id>/metrics", methods=["GET"])
def get_job_metrics(job_id):
    return jsonify({"job_id": job_id, "points": training_metrics.get(job_id)}), 200
