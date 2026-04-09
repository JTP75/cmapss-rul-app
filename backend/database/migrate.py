"""
migrate.py — Lightweight numbered SQL migration runner.

On startup, checks the schema_version table and applies any SQL scripts in
backend/migrations/ whose version number exceeds the current version, in order.

Migration files must be named NNN_description.sql (e.g. 001_initial_schema.sql).
"""

import os
import re
import logging
import sqlite3

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = os.path.join(os.path.dirname(__file__), "..", "migrations")


def _ensure_schema_version_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            version    INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()


def _current_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
    return row[0] if row[0] is not None else 0


def _get_migration_files() -> list[tuple[int, str]]:
    """Return [(version_int, filepath), ...] sorted ascending."""
    files = []
    for fname in os.listdir(MIGRATIONS_DIR):
        match = re.match(r"^(\d+)_.+\.sql$", fname)
        if match:
            version = int(match.group(1))
            files.append((version, os.path.join(MIGRATIONS_DIR, fname)))
    return sorted(files, key=lambda x: x[0])


def run_migrations(conn: sqlite3.Connection) -> None:
    """Apply all pending migrations to the given connection."""
    _ensure_schema_version_table(conn)
    current = _current_version(conn)
    pending = [(v, p) for v, p in _get_migration_files() if v > current]

    if not pending:
        logger.info("Database is up to date (version %d).", current)
        return

    for version, path in pending:
        fname = os.path.basename(path)
        logger.info("Applying migration %s ...", fname)
        with open(path, "r") as f:
            sql = f.read()
        conn.executescript(sql)
        conn.execute(
            "INSERT INTO schema_version (version) VALUES (?)", (version,)
        )
        conn.commit()
        logger.info("Migration %s applied (schema version now %d).", fname, version)

    logger.info("All migrations applied. Schema version: %d.", _current_version(conn))
