"""
model_dao.py -- Data access object for the models table.
"""

from __future__ import annotations

import json
import sqlite3
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def insert_model(
    conn: sqlite3.Connection,
    name: str,
    model_type: str,
    version: int,
    artifact_path: Optional[str],
    dataset_ids: Optional[list[int]],
    unit_numbers: Optional[list[int]],
    metrics: Optional[dict],
) -> int:
    """Insert a new model record. Returns the new row id."""
    cursor = conn.execute(
        """
        INSERT INTO models
            (name, model_type, version, artifact_path, dataset_ids, unit_numbers, metrics)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            name,
            model_type,
            version,
            artifact_path,
            json.dumps(dataset_ids) if dataset_ids is not None else None,
            json.dumps(unit_numbers) if unit_numbers is not None else None,
            json.dumps(metrics) if metrics is not None else None,
        ),
    )
    conn.commit()
    return cursor.lastrowid


def get_model(conn: sqlite3.Connection, model_id: int) -> Optional[dict]:
    row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_models(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


def get_active_model(conn: sqlite3.Connection) -> Optional[dict]:
    row = conn.execute("SELECT * FROM models WHERE is_active = 1").fetchone()
    return _row_to_dict(row) if row else None


def set_active(conn: sqlite3.Connection, model_id: int) -> None:
    """Deactivate all models, then activate the specified one."""
    conn.execute("UPDATE models SET is_active = 0")
    conn.execute("UPDATE models SET is_active = 1 WHERE id = ?", (model_id,))
    conn.commit()


def delete_model(conn: sqlite3.Connection, model_id: int) -> bool:
    cursor = conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
    conn.commit()
    return cursor.rowcount > 0


def next_version_for_name(conn: sqlite3.Connection, name: str) -> int:
    row = conn.execute(
        "SELECT MAX(version) FROM models WHERE name = ?", (name,)
    ).fetchone()
    return (row[0] or 0) + 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for field in ("dataset_ids", "unit_numbers", "metrics"):
        if d.get(field) is not None:
            try:
                d[field] = json.loads(d[field])
            except (json.JSONDecodeError, TypeError):
                pass
    d["is_active"] = bool(d.get("is_active", 0))
    return d
