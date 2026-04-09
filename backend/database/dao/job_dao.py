"""
job_dao.py -- Data access object for the jobs table.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Optional

JOB_STATUSES = ("PENDING", "RUNNING", "COMPLETED", "FAILED")


def create_job(
    conn: sqlite3.Connection,
    job_type: str,
    params: Optional[dict] = None,
) -> int:
    cursor = conn.execute(
        "INSERT INTO jobs (job_type, params) VALUES (?, ?)",
        (job_type, json.dumps(params) if params is not None else None),
    )
    conn.commit()
    return cursor.lastrowid


def update_job_status(
    conn: sqlite3.Connection,
    job_id: int,
    status: str,
    result: Optional[dict] = None,
    error_message: Optional[str] = None,
) -> None:
    conn.execute(
        """
        UPDATE jobs
        SET status = ?, result = ?, error_message = ?, updated_at = datetime('now')
        WHERE id = ?
        """,
        (
            status,
            json.dumps(result) if result is not None else None,
            error_message,
            job_id,
        ),
    )
    conn.commit()


def get_job(conn: sqlite3.Connection, job_id: int) -> Optional[dict]:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_jobs(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for field in ("params", "result"):
        if d.get(field) is not None:
            try:
                d[field] = json.loads(d[field])
            except (json.JSONDecodeError, TypeError):
                pass
    return d
