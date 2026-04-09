"""
prediction_dao.py -- Data access object for the predictions_log table.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Optional


def log_prediction(
    conn: sqlite3.Connection,
    model_id: int,
    predicted_rul: float,
    dataset_id: Optional[int] = None,
    unit_number: Optional[int] = None,
    input_summary: Optional[dict] = None,
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO predictions_log
            (model_id, dataset_id, unit_number, predicted_rul, input_summary)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            model_id,
            dataset_id,
            unit_number,
            predicted_rul,
            json.dumps(input_summary) if input_summary is not None else None,
        ),
    )
    conn.commit()
    return cursor.lastrowid


def get_predictions(
    conn: sqlite3.Connection,
    model_id: Optional[int] = None,
    limit: int = 100,
) -> list[dict]:
    if model_id is not None:
        rows = conn.execute(
            "SELECT * FROM predictions_log WHERE model_id = ? ORDER BY created_at DESC LIMIT ?",
            (model_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM predictions_log ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    if d.get("input_summary") is not None:
        try:
            d["input_summary"] = json.loads(d["input_summary"])
        except (json.JSONDecodeError, TypeError):
            pass
    return d
