"""
training_service.py -- Orchestrates the full model training flow.

Runs in a background thread started by the train API endpoint. The job table
is updated throughout so the frontend can poll for status.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import sqlite3
from typing import Optional

import numpy as np
import pandas as pd

from backend.models.factory import ModelFactory
from backend.preprocessing.pipeline import PreprocessingPipeline
from backend.preprocessing.rul_labeling import RulLabeler
from backend.preprocessing.feature_selection import LowVarianceFilter
from backend.preprocessing.normalization import ZScoreNormalizer
from backend.database.dao import job_dao
from backend.database.connection import get_db_standalone
from backend.services import model_service, training_metrics
from config.ConfigConst import MODEL_ARTIFACT_DIR, FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def start_training_job(
    db_path: str,
    job_id: int,
    model_type: str,
    model_name: str,
    dataset_ids: list[int],
    unit_numbers: Optional[list[int]],
    hyperparams: Optional[dict],
) -> None:
    """
    Spawn a background thread to run the training job.
    Returns immediately; the thread updates the job table.
    """
    thread = threading.Thread(
        target=_run_training,
        kwargs=dict(
            db_path=db_path,
            job_id=job_id,
            model_type=model_type,
            model_name=model_name,
            dataset_ids=dataset_ids,
            unit_numbers=unit_numbers,
            hyperparams=hyperparams or {},
        ),
        daemon=True,
    )
    thread.start()
    logger.info("Training job %d started in background thread.", job_id)


def _run_training(
    db_path: str,
    job_id: int,
    model_type: str,
    model_name: str,
    dataset_ids: list[int],
    unit_numbers: Optional[list[int]],
    hyperparams: dict,
) -> None:
    conn = get_db_standalone(db_path)
    try:
        job_dao.update_job_status(conn, job_id, "RUNNING")
        logger.info("Job %d: loading training data (datasets=%s, units=%s).", job_id, dataset_ids, unit_numbers)

        # Load training data from DB
        df = _load_training_data(conn, dataset_ids, unit_numbers)
        if df.empty:
            raise ValueError("No training data found for the specified datasets/units.")

        logger.info("Job %d: %d rows loaded. Building pipeline.", job_id, len(df))

        # Build and fit preprocessing pipeline
        pipeline = PreprocessingPipeline([
            RulLabeler(),
            LowVarianceFilter(),
            ZScoreNormalizer(),
        ])
        df_processed = pipeline.fit_transform(df)

        feature_cols = [c for c in FEATURE_COLUMNS if c in df_processed.columns]

        # Train the model
        training_metrics.clear(job_id)
        model = ModelFactory.create(model_type, **hyperparams)

        adapter = model.default_input_adapter()
        adapter.fit(df_processed, feature_cols)
        X, y = adapter.transform_train(df_processed, feature_cols)
        logger.info(
            "Job %d: training %s — adapter: %s, X shape: %s.",
            job_id, model_type, type(adapter).__name__, X.shape,
        )

        def on_progress(epoch, loss, rmse):
            training_metrics.append(job_id, epoch, loss, rmse)

        metrics = model.train(X, y, progress_callback=on_progress)

        logger.info("Job %d: training complete. Metrics: %s", job_id, metrics)

        # Save model artifact
        artifact_dir = os.path.join(MODEL_ARTIFACT_DIR, model_name)
        os.makedirs(artifact_dir, exist_ok=True)
        ext = "json" if model_type == "naive" else "pt" if "pytorch" in model_type else "pkl"
        artifact_path = os.path.join(artifact_dir, f"model.{ext}")
        model.save(artifact_path)

        # Save inference-only pipeline alongside the model (RulLabeler is training-only)
        inference_pipeline = PreprocessingPipeline([
            step for step in pipeline.steps
            if not isinstance(step, RulLabeler)
        ])
        pipeline_path = os.path.join(artifact_dir, "pipeline.pkl")
        inference_pipeline.save_state(pipeline_path)

        # Save the input adapter (encodes window_size / flat for inference)
        adapter.save(os.path.join(artifact_dir, "input_adapter.pkl"))

        # Register in DB
        model_id = model_service.register_model(
            conn=conn,
            name=model_name,
            model_type=model_type,
            artifact_path=artifact_path,
            dataset_ids=dataset_ids,
            unit_numbers=unit_numbers,
            metrics=metrics,
        )

        job_dao.update_job_status(
            conn, job_id, "COMPLETED",
            result={"model_id": model_id, "metrics": metrics},
        )
        logger.info("Job %d: completed. Model id=%d.", job_id, model_id)

    except Exception as exc:
        logger.exception("Job %d: FAILED with error: %s", job_id, exc)
        job_dao.update_job_status(conn, job_id, "FAILED", error_message=str(exc))
    finally:
        conn.close()


def _load_training_data(
    conn: sqlite3.Connection,
    dataset_ids: list[int],
    unit_numbers: Optional[list[int]],
) -> pd.DataFrame:
    from backend.services.dataset_service import get_sensor_data_as_df
    frames = []
    for did in dataset_ids:
        df = get_sensor_data_as_df(conn, did, unit_numbers, split="train")
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
