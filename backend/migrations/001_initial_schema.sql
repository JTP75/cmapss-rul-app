-- 001_initial_schema.sql
-- Creates all application tables.

-- Model registry
CREATE TABLE IF NOT EXISTS models (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    model_type    TEXT    NOT NULL,
    version       INTEGER NOT NULL,
    artifact_path TEXT,
    dataset_ids   TEXT,       -- JSON array e.g. '[1, 2]'
    unit_numbers  TEXT,       -- JSON array or NULL (NULL means all units)
    metrics       TEXT,       -- JSON e.g. '{"rmse": 21.9, "mape": 0.34, "smape": 0.28}'
    is_active     INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(name, version)
);

-- Async training / task jobs
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type      TEXT    NOT NULL,
    status        TEXT    NOT NULL DEFAULT 'PENDING',   -- PENDING | RUNNING | COMPLETED | FAILED
    params        TEXT,       -- JSON request params that triggered the job
    result        TEXT,       -- JSON summary on completion
    error_message TEXT,       -- detail on failure
    created_at    TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Prediction audit log
CREATE TABLE IF NOT EXISTS predictions_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id      INTEGER NOT NULL,
    dataset_id    INTEGER,
    unit_number   INTEGER,
    predicted_rul REAL    NOT NULL,
    input_summary TEXT,       -- JSON: abbreviated input (cycle count, sensor means, etc.)
    created_at    TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (model_id) REFERENCES models(id)
);

-- Dataset metadata (readonly, seeded once from CMAPSS files)
CREATE TABLE IF NOT EXISTS dataset_metadata (
    id                   INTEGER PRIMARY KEY,
    name                 TEXT NOT NULL,
    operating_conditions TEXT NOT NULL,
    fault_modes          TEXT NOT NULL,
    train_engines        INTEGER NOT NULL,
    test_engines         INTEGER NOT NULL,
    train_rows           INTEGER NOT NULL,
    test_rows            INTEGER NOT NULL
);

-- Raw sensor data (readonly, seeded from CMAPSS .txt files)
CREATE TABLE IF NOT EXISTS sensor_data (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id    INTEGER NOT NULL,
    split         TEXT    NOT NULL,    -- 'train' or 'test'
    unit_number   INTEGER NOT NULL,
    n_cycles      INTEGER NOT NULL,
    op_setting_01 REAL,
    op_setting_02 REAL,
    op_setting_03 REAL,
    sensor_01     REAL,
    sensor_02     REAL,
    sensor_03     REAL,
    sensor_04     REAL,
    sensor_05     REAL,
    sensor_06     REAL,
    sensor_07     REAL,
    sensor_08     REAL,
    sensor_09     REAL,
    sensor_10     REAL,
    sensor_11     REAL,
    sensor_12     REAL,
    sensor_13     REAL,
    sensor_14     REAL,
    sensor_15     REAL,
    sensor_16     REAL,
    sensor_17     REAL,
    sensor_18     REAL,
    sensor_19     REAL,
    sensor_20     REAL,
    sensor_21     REAL,
    FOREIGN KEY (dataset_id) REFERENCES dataset_metadata(id)
);

CREATE INDEX IF NOT EXISTS idx_sensor_data_lookup
    ON sensor_data(dataset_id, split, unit_number);

-- Ground truth RUL for test sets (readonly, seeded)
CREATE TABLE IF NOT EXISTS rul_ground_truth (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id  INTEGER NOT NULL,
    unit_number INTEGER NOT NULL,
    rul         INTEGER NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES dataset_metadata(id),
    UNIQUE(dataset_id, unit_number)
);
