"""
ConfigConst.py — Typed constants loaded from config/config.props at import time.

All application code should import constants from here rather than reading
config.props directly.
"""

import configparser
import os

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.props")

_config = configparser.ConfigParser()
if not _config.read(_CONFIG_PATH):
    raise FileNotFoundError(f"Configuration file not found: {_CONFIG_PATH}")

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
DB_PATH: str = _config.get("Database", "dbPath")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
DEFAULT_MODEL_VERSION: int = _config.getint("Model", "defaultVersion")
MODEL_ARTIFACT_DIR: str = _config.get("Model", "artifactDir")
RUL_CLIP: int = _config.getint("Model", "rulClip")

# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------
SCATTER_TRAIL_DEPTH: int = _config.getint("Window", "scatterTrailDepth")

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
LOW_VAR_THRESHOLD: float = _config.getfloat("Preprocessing", "lowVarThreshold")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
CMAPSS_DATA_PATH: str = os.path.expanduser(_config.get("Data", "cmapssPath"))

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
PHM_A1: float = _config.getfloat("Metrics", "phmA1")
PHM_A2: float = _config.getfloat("Metrics", "phmA2")

# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
SERVER_HOST: str = _config.get("Server", "host")
SERVER_PORT: int = _config.getint("Server", "port")
DEBUG: bool = _config.getboolean("Server", "debug")

# ---------------------------------------------------------------------------
# Derived / convenience constants
# ---------------------------------------------------------------------------

# Column names used when loading raw CMAPSS .txt files (no header row)
CMAPSS_COLUMNS: list[str] = [
    "unit_number", "n_cycles",
    "op_setting_01", "op_setting_02", "op_setting_03",
    "sensor_01", "sensor_02", "sensor_03", "sensor_04", "sensor_05",
    "sensor_06", "sensor_07", "sensor_08", "sensor_09", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21",
]

SENSOR_COLUMNS: list[str] = [c for c in CMAPSS_COLUMNS if c.startswith("sensor_")]
OP_SETTING_COLUMNS: list[str] = [c for c in CMAPSS_COLUMNS if c.startswith("op_setting_")]
FEATURE_COLUMNS: list[str] = OP_SETTING_COLUMNS + SENSOR_COLUMNS

# CMAPSS dataset file prefixes
CMAPSS_DATASETS: dict[int, str] = {1: "FD001", 2: "FD002", 3: "FD003", 4: "FD004"}
