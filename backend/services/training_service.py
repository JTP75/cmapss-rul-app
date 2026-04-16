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
    n_folds: int = 5,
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
            n_folds=max(2, int(n_folds)),
        ),
        daemon=True,
    )
    thread.start()
    logger.info("Training job %d started in background thread (n_folds=%d).", job_id, n_folds)


_PYTORCH_MODEL_TYPES = {"simple_lstm", "stack_lstm"}


def _run_training(
    db_path: str,
    job_id: int,
    model_type: str,
    model_name: str,
    dataset_ids: list[int],
    unit_numbers: Optional[list[int]],
    hyperparams: dict,
    n_folds: int = 5,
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

        training_metrics.clear(job_id)

        _current_phase = ["cv"]  # mutable so the closure can see updates

        def on_progress(fold, epoch, train_loss, train_rmse, val_loss=None, val_rmse=None):
            training_metrics.append(
                job_id, fold, epoch, train_loss, train_rmse,
                val_loss, val_rmse, phase=_current_phase[0],
            )

        # Engine-level k-fold cross-validation
        unit_ids = sorted(df_processed["unit_number"].unique())
        n_engines = len(unit_ids)
        actual_folds = min(n_folds, n_engines // 2)
        if actual_folds < n_folds:
            logger.warning(
                "Job %d: only %d engines — clamping n_folds from %d to %d.",
                job_id, n_engines, n_folds, actual_folds,
            )

        rng = np.random.default_rng(42)
        shuffled = rng.permutation(unit_ids).tolist()
        folds = [arr.tolist() for arr in np.array_split(shuffled, actual_folds)]

        logger.info(
            "Job %d: running %d-fold engine-level CV on %d engines.",
            job_id, actual_folds, n_engines,
        )

        fold_val_metrics: list[dict] = []

        for fold_idx, val_units in enumerate(folds):
            val_set = set(val_units)
            train_units = [u for u in unit_ids if u not in val_set]

            df_train = df_processed[df_processed["unit_number"].isin(train_units)]
            df_val = df_processed[df_processed["unit_number"].isin(val_units)]

            fold_model = ModelFactory.create(model_type, **hyperparams)
            fold_adapter = fold_model.default_input_adapter()
            fold_adapter.fit(df_train, feature_cols)
            X_train, y_train = fold_adapter.transform_train(df_train, feature_cols)
            X_val, y_val = fold_adapter.transform_train(df_val, feature_cols)

            logger.info(
                "Job %d: fold %d/%d — train engines: %d (%d windows), "
                "val engines: %d (%d windows).",
                job_id, fold_idx + 1, actual_folds,
                len(train_units), len(X_train),
                len(val_units), len(X_val),
            )

            fold_metrics = fold_model.train(
                X_train, y_train,
                X_val=X_val, y_val=y_val,
                progress_callback=on_progress,
                fold=fold_idx,
            )
            fold_val_metrics.append(fold_metrics)

        # Average CV val metrics
        val_keys = [k for k in fold_val_metrics[0] if k.startswith("val_")]
        cv_metrics = {
            f"cv_{k}": round(float(np.mean([m.get(k, float("nan")) for m in fold_val_metrics])), 4)
            for k in val_keys
        }
        logger.info("Job %d: CV complete — %s", job_id, cv_metrics)

        # Final retrain on all data
        _current_phase[0] = "final"
        logger.info("Job %d: retraining final model on all %d engines.", job_id, n_engines)
        model = ModelFactory.create(model_type, **hyperparams)
        adapter = model.default_input_adapter()
        adapter.fit(df_processed, feature_cols)
        X_all, y_all = adapter.transform_train(df_processed, feature_cols)
        logger.info(
            "Job %d: final retrain — adapter: %s, X shape: %s.",
            job_id, type(adapter).__name__, X_all.shape,
        )
        train_metrics = model.train(
            X_all, y_all,
            progress_callback=on_progress,
            fold=actual_folds,
        )
        metrics = {**train_metrics, **cv_metrics}

        logger.info("Job %d: training complete. Metrics: %s", job_id, metrics)

        # Save model artifact
        artifact_dir = os.path.join(MODEL_ARTIFACT_DIR, model_name)
        os.makedirs(artifact_dir, exist_ok=True)
        ext = "json" if model_type == "naive" else "pt" if model_type in _PYTORCH_MODEL_TYPES else "pkl"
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
