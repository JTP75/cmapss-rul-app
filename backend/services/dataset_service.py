"""
dataset_service.py -- Thin service layer over dataset_dao.
"""

from __future__ import annotations

import sqlite3
from typing import Optional
import pandas as pd

from backend.database.dao import dataset_dao
from config.ConfigConst import CMAPSS_COLUMNS


def list_datasets(conn: sqlite3.Connection) -> list[dict]:
    return dataset_dao.list_datasets(conn)


def get_dataset(conn: sqlite3.Connection, dataset_id: int) -> Optional[dict]:
    return dataset_dao.get_dataset(conn, dataset_id)


def get_engines(conn: sqlite3.Connection, dataset_id: int, split: str = "train") -> list[dict]:
    return dataset_dao.get_engines(conn, dataset_id, split)


def get_sensor_data_as_df(
    conn: sqlite3.Connection,
    dataset_id: int,
    unit_numbers: Optional[list[int]],
    split: str = "train",
) -> pd.DataFrame:
    """Return sensor data for the given units as a pandas DataFrame."""
    if unit_numbers:
        rows = dataset_dao.get_sensor_data_for_units(conn, dataset_id, unit_numbers, split)
    else:
        # All units
        rows = conn.execute(
            "SELECT * FROM sensor_data WHERE dataset_id = ? AND split = ? ORDER BY unit_number, n_cycles",
            (dataset_id, split),
        ).fetchall()
        rows = [dict(r) for r in rows]

    if not rows:
        return pd.DataFrame(columns=CMAPSS_COLUMNS)

    df = pd.DataFrame(rows)
    # Drop the internal DB id column
    df = df.drop(columns=["id", "dataset_id", "split"], errors="ignore")
    return df


def get_rul_ground_truth(
    conn: sqlite3.Connection,
    dataset_id: int,
    unit_numbers: Optional[list[int]] = None,
) -> dict[int, int]:
    return dataset_dao.get_rul_ground_truth(conn, dataset_id, unit_numbers)
