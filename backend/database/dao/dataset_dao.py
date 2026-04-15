"""
dataset_dao.py -- Read-only queries for dataset_metadata and sensor_data tables.
"""

from __future__ import annotations

import sqlite3
from typing import Optional


def list_datasets(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM dataset_metadata ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def get_dataset(conn: sqlite3.Connection, dataset_id: int) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM dataset_metadata WHERE id = ?", (dataset_id,)
    ).fetchone()
    return dict(row) if row else None


def get_engines(
    conn: sqlite3.Connection,
    dataset_id: int,
    split: str = "train",
) -> list[dict]:
    """Return each engine's unit_number and total cycle count for the given split."""
    rows = conn.execute(
        """
        SELECT unit_number, MAX(n_cycles) AS cycle_count
        FROM sensor_data
        WHERE dataset_id = ? AND split = ?
        GROUP BY unit_number
        ORDER BY unit_number
        """,
        (dataset_id, split),
    ).fetchall()
    return [dict(r) for r in rows]


def get_sensor_data(
    conn: sqlite3.Connection,
    dataset_id: int,
    unit_number: int,
    split: str = "test",
) -> list[dict]:
    """Return all sensor rows for a specific engine in order of n_cycles."""
    rows = conn.execute(
        """
        SELECT * FROM sensor_data
        WHERE dataset_id = ? AND unit_number = ? AND split = ?
        ORDER BY n_cycles
        """,
        (dataset_id, unit_number, split),
    ).fetchall()
    return [dict(r) for r in rows]


def get_sensor_data_for_units(
    conn: sqlite3.Connection,
    dataset_id: int,
    unit_numbers: list[int],
    split: str = "train",
) -> list[dict]:
    """Return sensor rows for multiple engine units."""
    placeholders = ",".join("?" * len(unit_numbers))
    rows = conn.execute(
        f"""
        SELECT * FROM sensor_data
        WHERE dataset_id = ? AND split = ? AND unit_number IN ({placeholders})
        ORDER BY unit_number, n_cycles
        """,
        (dataset_id, split, *unit_numbers),
    ).fetchall()
    return [dict(r) for r in rows]


def get_sensor_data_by_cycle_range(
    conn: sqlite3.Connection,
    dataset_id: int,
    unit_numbers: Optional[list[int]],
    split: str,
    cycle_start: int,
    cycle_end: int,
) -> list[dict]:
    """Return sensor rows within [cycle_start, cycle_end] for the given units and split."""
    if unit_numbers:
        placeholders = ",".join("?" * len(unit_numbers))
        rows = conn.execute(
            f"""
            SELECT * FROM sensor_data
            WHERE dataset_id = ?
              AND split = ?
              AND unit_number IN ({placeholders})
              AND n_cycles >= ?
              AND n_cycles <= ?
            ORDER BY unit_number, n_cycles
            """,
            (dataset_id, split, *unit_numbers, cycle_start, cycle_end),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT * FROM sensor_data
            WHERE dataset_id = ?
              AND split = ?
              AND n_cycles >= ?
              AND n_cycles <= ?
            ORDER BY unit_number, n_cycles
            """,
            (dataset_id, split, cycle_start, cycle_end),
        ).fetchall()
    return [dict(r) for r in rows]


def get_rul_ground_truth(
    conn: sqlite3.Connection,
    dataset_id: int,
    unit_numbers: Optional[list[int]] = None,
) -> dict[int, int]:
    """Return {unit_number: rul} mapping for the test set ground truth."""
    if unit_numbers:
        placeholders = ",".join("?" * len(unit_numbers))
        rows = conn.execute(
            f"""
            SELECT unit_number, rul FROM rul_ground_truth
            WHERE dataset_id = ? AND unit_number IN ({placeholders})
            """,
            (dataset_id, *unit_numbers),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT unit_number, rul FROM rul_ground_truth WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchall()
    return {row["unit_number"]: row["rul"] for row in rows}
