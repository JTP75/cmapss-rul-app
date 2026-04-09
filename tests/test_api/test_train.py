"""Tests for POST /api/v1/train."""
import pytest


def test_train_returns_202(client):
    resp = client.post("/api/v1/train", json={
        "model_type": "naive",
        "model_name": "test_naive",
        "dataset_ids": [1],
    })
    assert resp.status_code == 202
    data = resp.get_json()
    assert "job_id" in data
    assert data["status"] == "PENDING"


def test_train_missing_model_type(client):
    resp = client.post("/api/v1/train", json={"model_name": "foo"})
    assert resp.status_code == 400
    assert "errors" in resp.get_json()


def test_train_missing_model_name(client):
    resp = client.post("/api/v1/train", json={"model_type": "naive"})
    assert resp.status_code == 400


def test_train_invalid_model_type(client):
    resp = client.post("/api/v1/train", json={
        "model_type": "does_not_exist",
        "model_name": "foo",
    })
    assert resp.status_code == 400


def test_train_invalid_dataset_ids(client):
    resp = client.post("/api/v1/train", json={
        "model_type": "naive",
        "model_name": "foo",
        "dataset_ids": [99],
    })
    assert resp.status_code == 400


def test_train_no_body(client):
    resp = client.post("/api/v1/train")
    assert resp.status_code == 400
