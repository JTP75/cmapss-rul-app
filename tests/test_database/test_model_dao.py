"""Tests for backend/database/dao/model_dao.py"""
import pytest
from backend.database.dao.model_dao import (
    insert_model, get_model, list_models, get_active_model,
    set_active, delete_model, next_version_for_name,
)


@pytest.fixture
def migrated_db(tmp_path):
    import sqlite3
    from backend.database.migrate import run_migrations
    conn = sqlite3.connect(str(tmp_path / "test.db"))
    conn.row_factory = sqlite3.Row
    run_migrations(conn)
    yield conn
    conn.close()


def test_insert_and_get_model(migrated_db):
    mid = insert_model(
        migrated_db, name="test_model", model_type="naive", version=1,
        artifact_path="/tmp/naive.json", dataset_ids=[1], unit_numbers=None,
        metrics={"rmse": 30.0},
    )
    assert mid == 1
    record = get_model(migrated_db, mid)
    assert record["name"] == "test_model"
    assert record["model_type"] == "naive"
    assert record["metrics"]["rmse"] == 30.0
    assert record["dataset_ids"] == [1]
    assert record["is_active"] is False


def test_get_nonexistent_model_returns_none(migrated_db):
    assert get_model(migrated_db, 999) is None


def test_list_models_empty(migrated_db):
    assert list_models(migrated_db) == []


def test_list_models(migrated_db):
    insert_model(migrated_db, "a", "naive", 1, None, [1], None, None)
    insert_model(migrated_db, "b", "random_forest", 1, None, [2], None, None)
    models = list_models(migrated_db)
    assert len(models) == 2


def test_set_active_deactivates_others(migrated_db):
    id1 = insert_model(migrated_db, "m1", "naive", 1, None, [1], None, None)
    id2 = insert_model(migrated_db, "m2", "naive", 1, None, [1], None, None)
    set_active(migrated_db, id1)
    assert get_model(migrated_db, id1)["is_active"] is True
    assert get_model(migrated_db, id2)["is_active"] is False
    set_active(migrated_db, id2)
    assert get_model(migrated_db, id1)["is_active"] is False
    assert get_model(migrated_db, id2)["is_active"] is True


def test_get_active_model(migrated_db):
    assert get_active_model(migrated_db) is None
    mid = insert_model(migrated_db, "m", "naive", 1, None, [1], None, None)
    set_active(migrated_db, mid)
    active = get_active_model(migrated_db)
    assert active is not None
    assert active["id"] == mid


def test_delete_model(migrated_db):
    mid = insert_model(migrated_db, "m", "naive", 1, None, [1], None, None)
    assert delete_model(migrated_db, mid) is True
    assert get_model(migrated_db, mid) is None


def test_delete_nonexistent_returns_false(migrated_db):
    assert delete_model(migrated_db, 999) is False


def test_next_version_for_name(migrated_db):
    assert next_version_for_name(migrated_db, "foo") == 1
    insert_model(migrated_db, "foo", "naive", 1, None, [1], None, None)
    assert next_version_for_name(migrated_db, "foo") == 2
    insert_model(migrated_db, "foo", "naive", 2, None, [1], None, None)
    assert next_version_for_name(migrated_db, "foo") == 3
