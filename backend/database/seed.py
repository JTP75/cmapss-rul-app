"""
seed.py — Seeds the sensor_data and rul_ground_truth tables from CMAPSS .txt files.

Only runs if the tables are empty. Safe to call on every startup — it is idempotent.
"""

import os
import logging
import sqlite3

import pandas as pd

from config.ConfigConst import CMAPSS_DATA_PATH, CMAPSS_COLUMNS, CMAPSS_DATASETS

logger = logging.getLogger(__name__)

_SENSOR_DATA_COLS = (
    "dataset_id, split, unit_number, n_cycles, "
    "op_setting_01, op_setting_02, op_setting_03, "
    + ", ".join(f"sensor_{i:02d}" for i in range(1, 22))
)
_SENSOR_DATA_PLACEHOLDERS = ", ".join(["?"] * (4 + 3 + 21))  # 28 columns


def _is_seeded(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT COUNT(*) FROM sensor_data").fetchone()
    return row[0] > 0


def _load_txt(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    return df


def seed_cmapss_data(conn: sqlite3.Connection) -> None:
    """Insert CMAPSS sensor data and RUL ground truth into readonly tables."""
    if _is_seeded(conn):
        logger.info("CMAPSS data already seeded — skipping.")
        return

    logger.info("Seeding CMAPSS data from %s ...", CMAPSS_DATA_PATH)

    for dataset_id, prefix in CMAPSS_DATASETS.items():
        for split in ("train", "test"):
            fname = f"{split}_{prefix}.txt"
            fpath = os.path.join(CMAPSS_DATA_PATH, fname)
            if not os.path.exists(fpath):
                logger.warning("CMAPSS file not found, skipping: %s", fpath)
                continue

            df = _load_txt(fpath)
            rows = [
                (
                    dataset_id, split,
                    int(row.unit_number), int(row.n_cycles),
                    float(row.op_setting_01), float(row.op_setting_02), float(row.op_setting_03),
                    *[float(getattr(row, f"sensor_{i:02d}")) for i in range(1, 22)],
                )
                for row in df.itertuples(index=False)
            ]
            conn.executemany(
                f"INSERT INTO sensor_data ({_SENSOR_DATA_COLS}) VALUES ({_SENSOR_DATA_PLACEHOLDERS})",
                rows,
            )
            logger.info("  Seeded %d rows for %s/%s.", len(rows), prefix, split)

        # RUL ground truth for test set
        rul_fname = f"RUL_{prefix}.txt"
        rul_path = os.path.join(CMAPSS_DATA_PATH, rul_fname)
        if os.path.exists(rul_path):
            rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul"])
            rul_rows = [
                (dataset_id, unit_number + 1, int(rul))
                for unit_number, rul in enumerate(rul_df["rul"])
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO rul_ground_truth (dataset_id, unit_number, rul) VALUES (?, ?, ?)",
                rul_rows,
            )
            logger.info("  Seeded %d RUL ground truth entries for %s.", len(rul_rows), prefix)

    conn.commit()
    logger.info("CMAPSS seeding complete.")
