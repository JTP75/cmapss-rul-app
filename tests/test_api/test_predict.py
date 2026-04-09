"""Tests for POST /api/v1/predict and POST /api/v1/predict/simulate."""
import json
import os
import pytest
import numpy as np
from config.ConfigConst import FEATURE_COLUMNS


def _sensor_record():
    return {col: 1.0 for col in FEATURE_COLUMNS}


def _setup_active_naive_model(app, db, tmp_path):
    """Train a NaiveForecaster, save it, register + activate it in the test DB."""
    from backend.models.naive_forecaster import NaiveForecaster
    from backend.database.dao.model_dao import insert_model, set_active

    model = NaiveForecaster()
    X = np.zeros((5, len(FEATURE_COLUMNS)))
    y = np.array([50.0, 60.0, 40.0, 55.0, 45.0])
    model.train(X, y)

    artifact_path = str(tmp_path / "naive_test.json")
    model.save(artifact_path)

    from backend.database.dao.model_dao import next_version_for_name
    version = next_version_for_name(db, "test_naive")
    mid = insert_model(
        db,
        name="test_naive", model_type="naive", version=version,
        artifact_path=artifact_path,
        dataset_ids=[1], unit_numbers=None, metrics={"rmse": 5.0},
    )
    set_active(db, mid)

    # Evict module-level model cache
    import backend.services.model_service as ms
    ms._loaded = None

    return mid


@pytest.fixture
def active_model(app, db, tmp_path):
    return _setup_active_naive_model(app, db, tmp_path)


def test_predict_valid_payload(client, active_model):
    resp = client.post("/api/v1/predict", json={
        "sensor_data": [_sensor_record()],
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1
    assert "predicted_rul" in data["predictions"][0]


def test_predict_missing_sensor_data(client):
    resp = client.post("/api/v1/predict", json={})
    assert resp.status_code == 400


def test_predict_empty_sensor_data(client):
    resp = client.post("/api/v1/predict", json={"sensor_data": []})
    assert resp.status_code == 400


def test_predict_missing_columns(client):
    resp = client.post("/api/v1/predict", json={
        "sensor_data": [{"sensor_01": 1.0}]  # missing all other columns
    })
    assert resp.status_code == 400


def test_predict_no_active_model(client, db):
    import backend.services.model_service as ms
    ms._loaded = None
    # Deactivate all models in the test DB so get_active_model returns None
    db.execute("UPDATE models SET is_active = 0")
    db.commit()
    resp = client.post("/api/v1/predict", json={
        "sensor_data": [_sensor_record()],
    })
    assert resp.status_code == 404


def test_predict_multiple_records(client, active_model):
    resp = client.post("/api/v1/predict", json={
        "sensor_data": [_sensor_record() for _ in range(5)],
    })
    assert resp.status_code == 200
    assert len(resp.get_json()["predictions"]) == 5


def test_simulate_invalid_dataset_id(client):
    resp = client.post("/api/v1/predict/simulate", json={"dataset_id": 99})
    assert resp.status_code == 400


def test_simulate_no_body(client):
    resp = client.post("/api/v1/predict/simulate", json={})
    assert resp.status_code == 400
