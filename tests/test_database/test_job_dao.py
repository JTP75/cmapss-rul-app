"""Tests for backend/database/dao/job_dao.py"""
import pytest
from backend.database.dao.job_dao import create_job, get_job, update_job_status, list_jobs


@pytest.fixture
def migrated_db(tmp_path):
    import sqlite3
    from backend.database.migrate import run_migrations
    conn = sqlite3.connect(str(tmp_path / "test.db"))
    conn.row_factory = sqlite3.Row
    run_migrations(conn)
    yield conn
    conn.close()


def test_create_and_get_job(migrated_db):
    jid = create_job(migrated_db, "train", params={"model_type": "naive"})
    assert jid == 1
    job = get_job(migrated_db, jid)
    assert job["job_type"] == "train"
    assert job["status"] == "PENDING"
    assert job["params"]["model_type"] == "naive"


def test_get_nonexistent_job_returns_none(migrated_db):
    assert get_job(migrated_db, 999) is None


def test_update_job_to_running(migrated_db):
    jid = create_job(migrated_db, "train")
    update_job_status(migrated_db, jid, "RUNNING")
    assert get_job(migrated_db, jid)["status"] == "RUNNING"


def test_update_job_to_completed(migrated_db):
    jid = create_job(migrated_db, "train")
    update_job_status(migrated_db, jid, "COMPLETED", result={"model_id": 1, "rmse": 21.5})
    job = get_job(migrated_db, jid)
    assert job["status"] == "COMPLETED"
    assert job["result"]["model_id"] == 1


def test_update_job_to_failed(migrated_db):
    jid = create_job(migrated_db, "train")
    update_job_status(migrated_db, jid, "FAILED", error_message="out of memory")
    job = get_job(migrated_db, jid)
    assert job["status"] == "FAILED"
    assert "out of memory" in job["error_message"]


def test_list_jobs(migrated_db):
    create_job(migrated_db, "train")
    create_job(migrated_db, "train")
    jobs = list_jobs(migrated_db)
    assert len(jobs) == 2


def test_list_jobs_empty(migrated_db):
    assert list_jobs(migrated_db) == []
