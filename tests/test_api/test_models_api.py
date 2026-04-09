"""Tests for /api/v1/models endpoints."""
import pytest
from backend.database.dao.model_dao import insert_model, set_active


def _make_model(db, name="test_model", mtype="naive"):
    from backend.database.dao.model_dao import next_version_for_name
    version = next_version_for_name(db, name)
    return insert_model(db, name=name, model_type=mtype, version=version,
                        artifact_path=None, dataset_ids=[1], unit_numbers=None, metrics=None)


def test_list_models_empty(client):
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    assert resp.get_json()["models"] == []


def test_get_model_not_found(client):
    resp = client.get("/api/v1/models/999")
    assert resp.status_code == 404


def test_list_and_get_model(client, db):
    mid = _make_model(db)
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    assert len(resp.get_json()["models"]) == 1

    resp2 = client.get(f"/api/v1/models/{mid}")
    assert resp2.status_code == 200
    assert resp2.get_json()["name"] == "test_model"


def test_activate_model(client, db):
    mid = _make_model(db)
    resp = client.post(f"/api/v1/models/{mid}/activate")
    assert resp.status_code == 200
    assert "active" in resp.get_json()["message"]


def test_activate_nonexistent_model(client):
    resp = client.post("/api/v1/models/999/activate")
    assert resp.status_code == 404


def test_delete_model(client, db):
    mid = _make_model(db)
    resp = client.delete(f"/api/v1/models/{mid}")
    assert resp.status_code == 200
    resp2 = client.get(f"/api/v1/models/{mid}")
    assert resp2.status_code == 404


def test_delete_nonexistent_model(client):
    resp = client.delete("/api/v1/models/999")
    assert resp.status_code == 404
