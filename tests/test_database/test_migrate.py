"""Tests for backend/database/migrate.py"""
import sqlite3
import pytest
from backend.database.migrate import run_migrations, _current_version


@pytest.fixture
def fresh_conn(tmp_path):
    db_path = str(tmp_path / "test.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


def test_migrations_run_on_empty_db(fresh_conn):
    run_migrations(fresh_conn)
    version = _current_version(fresh_conn)
    assert version >= 2  # at least 001 and 002 applied


def test_migrations_create_tables(fresh_conn):
    run_migrations(fresh_conn)
    tables = {
        row[0] for row in
        fresh_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    expected = {"schema_version", "models", "jobs", "predictions_log",
                "dataset_metadata", "sensor_data", "rul_ground_truth"}
    assert expected.issubset(tables)


def test_migrations_are_idempotent(fresh_conn):
    run_migrations(fresh_conn)
    first_version = _current_version(fresh_conn)
    run_migrations(fresh_conn)  # second run — should be a no-op
    second_version = _current_version(fresh_conn)
    assert first_version == second_version


def test_schema_version_increments(fresh_conn):
    run_migrations(fresh_conn)
    count = fresh_conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0]
    assert count >= 2  # one entry per migration file applied


def test_dataset_metadata_seeded(fresh_conn):
    run_migrations(fresh_conn)
    rows = fresh_conn.execute("SELECT * FROM dataset_metadata").fetchall()
    assert len(rows) == 4
    names = {row["name"] for row in rows}
    assert names == {"FD001", "FD002", "FD003", "FD004"}
