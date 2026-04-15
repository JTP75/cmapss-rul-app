"""
model_service.py -- Model registry and lazy loading.

Keeps at most one model loaded in memory at a time. When a different model is
requested, the current one is released before the new one is loaded.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from typing import Optional

from backend.models.base import ModelWrapper
from backend.models.factory import ModelFactory
from backend.database.dao import model_dao

logger = logging.getLogger(__name__)

# Module-level cache: (model_id, ModelWrapper) or None
_loaded: Optional[tuple[int, ModelWrapper]] = None


def get_model(conn: sqlite3.Connection, model_id: Optional[int] = None) -> ModelWrapper:
    """
    Return the requested model (or the active model if model_id is None).
    Loads from disk if not already in memory.
    """
    global _loaded

    record = (
        model_dao.get_model(conn, model_id)
        if model_id is not None
        else model_dao.get_active_model(conn)
    )
    if record is None:
        raise ValueError(
            f"Model {model_id!r} not found." if model_id else "No active model set."
        )

    mid = record["id"]
    if _loaded is not None and _loaded[0] == mid:
        return _loaded[1]

    # Unload current model to free memory
    if _loaded is not None:
        logger.info("Unloading model %d from memory.", _loaded[0])
        if hasattr(_loaded[1], "release"):
            _loaded[1].release()
        _loaded = None

    wrapper = ModelFactory.create(record["model_type"])
    artifact_path = record.get("artifact_path")
    if artifact_path and os.path.exists(artifact_path):
        wrapper.load(artifact_path)
        logger.info("Loaded model %d (%s) from %s.", mid, record["model_type"], artifact_path)
    else:
        raise FileNotFoundError(
            f"Artifact for model {mid} not found at path: {artifact_path}"
        )

    _loaded = (mid, wrapper)
    return wrapper


def register_model(
    conn: sqlite3.Connection,
    name: str,
    model_type: str,
    artifact_path: str,
    dataset_ids: list[int],
    unit_numbers: Optional[list[int]],
    metrics: dict,
) -> int:
    """Register a newly trained model in the database. Returns the new model id."""
    version = model_dao.next_version_for_name(conn, name)
    model_id = model_dao.insert_model(
        conn=conn,
        name=name,
        model_type=model_type,
        version=version,
        artifact_path=artifact_path,
        dataset_ids=dataset_ids,
        unit_numbers=unit_numbers,
        metrics=metrics,
    )
    logger.info("Registered model '%s' v%d (id=%d).", name, version, model_id)
    return model_id


def activate_model(conn: sqlite3.Connection, model_id: int) -> None:
    global _loaded
    record = model_dao.get_model(conn, model_id)
    if record is None:
        raise ValueError(f"Model {model_id} not found.")
    model_dao.set_active(conn, model_id)
    # Evict cache so next request loads the newly active model
    if _loaded is not None and _loaded[0] != model_id:
        _loaded = None
    logger.info("Model %d is now active.", model_id)


def delete_model(conn: sqlite3.Connection, model_id: int) -> None:
    global _loaded
    record = model_dao.get_model(conn, model_id)
    if record is None:
        raise ValueError(f"Model {model_id} not found.")

    # Remove artifact from filesystem
    artifact_path = record.get("artifact_path")
    if artifact_path and os.path.exists(artifact_path):
        os.remove(artifact_path)
        logger.info("Deleted artifact %s.", artifact_path)

    model_dao.delete_model(conn, model_id)
    if _loaded is not None and _loaded[0] == model_id:
        _loaded = None
    logger.info("Model %d deleted.", model_id)
