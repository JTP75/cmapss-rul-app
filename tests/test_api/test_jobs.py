"""Tests for GET /api/v1/jobs endpoints."""
import pytest
from backend.database.dao.job_dao import create_job


def test_list_jobs_empty(client, db):
    resp = client.get("/api/v1/jobs")
    assert resp.status_code == 200
    assert resp.get_json()["jobs"] == []


def test_get_job_not_found(client):
    resp = client.get("/api/v1/jobs/999")
    assert resp.status_code == 404


def test_list_jobs_with_entries(client, db):
    create_job(db, "train", {"model_type": "naive"})
    create_job(db, "train", {"model_type": "random_forest"})
    resp = client.get("/api/v1/jobs")
    assert resp.status_code == 200
    assert len(resp.get_json()["jobs"]) == 2


def test_get_job_by_id(client, db):
    jid = create_job(db, "train", {"model_type": "naive"})
    resp = client.get(f"/api/v1/jobs/{jid}")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["id"] == jid
    assert data["status"] == "PENDING"
