"""
schemas.py -- Expected shapes for API request payloads.

Each schema is a dict describing required fields and their types.
Used by validators.py to validate incoming request data.
"""

from config.ConfigConst import CMAPSS_COLUMNS, FEATURE_COLUMNS
from backend.models.factory import ModelFactory

# Columns required in each sensor record for a predict request
PREDICT_REQUIRED_COLUMNS: list[str] = FEATURE_COLUMNS  # 24 columns (3 op + 21 sensors)

# Valid model type strings
VALID_MODEL_TYPES: set[str] = set(ModelFactory.registered_types())

# Valid dataset IDs
VALID_DATASET_IDS: set[int] = {1, 2, 3, 4}
