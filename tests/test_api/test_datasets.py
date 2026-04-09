"""Tests for GET /api/v1/datasets endpoints."""
import pytest


def test_list_datasets_returns_four(client):
    resp = client.get("/api/v1/datasets")
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data["datasets"]) == 4
    names = {d["name"] for d in data["datasets"]}
    assert names == {"FD001", "FD002", "FD003", "FD004"}


def test_get_dataset_fd001(client):
    resp = client.get("/api/v1/datasets/1")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["name"] == "FD001"
    assert data["train_engines"] == 100


def test_get_nonexistent_dataset(client):
    resp = client.get("/api/v1/datasets/99")
    assert resp.status_code == 404


def test_get_engines_requires_valid_split(client):
    resp = client.get("/api/v1/datasets/1/engines?split=invalid")
    assert resp.status_code == 400


def test_get_engines_nonexistent_dataset(client):
    resp = client.get("/api/v1/datasets/99/engines")
    assert resp.status_code == 404
