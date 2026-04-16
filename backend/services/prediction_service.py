"""
prediction_service.py -- Orchestrates the predict and simulate flows.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Optional

import os

import numpy as np
import pandas as pd

from backend.services import model_service, dataset_service
from backend.database.dao import prediction_dao
from backend.metrics.scoring import rmse, mape, smape, phm_score
from backend.preprocessing.pipeline import PreprocessingPipeline
from config.ConfigConst import FEATURE_COLUMNS, RUL_CLIP

logger = logging.getLogger(__name__)


def predict(
    conn: sqlite3.Connection,
    sensor_records: list[dict],
    model_id: Optional[int] = None,
) -> dict:
    """
    Predict RUL from a list of sensor record dicts.

    Returns:
        {"predictions": [...], "model_id": int, "model_name": str}
    """
    model = model_service.get_model(conn, model_id)
    model_record = _get_model_record(conn, model_id)

    df = pd.DataFrame(sensor_records)
    df = _load_pipeline(model_record).transform(df)

    adapter = _load_adapter(model_record)
    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = adapter.transform_predict(df, feature_cols)
    units = adapter.engines_ordered(df)

    y_pred = model.predict(X)

    results = []
    for i, unit in enumerate(units):
        pred_val = float(y_pred[i])
        results.append({"unit_number": unit, "predicted_rul": round(pred_val, 2)})
        prediction_dao.log_prediction(
            conn=conn,
            model_id=model_record["id"],
            predicted_rul=pred_val,
            unit_number=unit,
            input_summary={"sensor_mean": float(X[i].mean())},
        )

    return {
        "predictions": results,
        "model_id": model_record["id"],
        "model_name": model_record["name"],
    }


def simulate(
    conn: sqlite3.Connection,
    dataset_id: int,
    unit_numbers: Optional[list[int]],
    model_id: Optional[int] = None,
) -> dict:
    """
    Simulate predictions using stored test data and compare with ground truth.

    Returns:
        {"predictions": [...], "metrics": {...}, "model_id": int}
    """
    model = model_service.get_model(conn, model_id)
    model_record = _get_model_record(conn, model_id)

    # Load test sensor data
    df = dataset_service.get_sensor_data_as_df(conn, dataset_id, unit_numbers, split="test")
    if df.empty:
        raise ValueError(f"No test data found for dataset {dataset_id}, units {unit_numbers}.")

    # Run pipeline and adapter (adapter handles last-N-cycles per engine internally)
    df = _load_pipeline(model_record).transform(df)
    adapter = _load_adapter(model_record)
    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = adapter.transform_predict(df, feature_cols)
    units_in_data = adapter.engines_ordered(df)
    y_pred = model.predict(X)

    # Ground truth RUL
    ground_truth = dataset_service.get_rul_ground_truth(conn, dataset_id, units_in_data)

    results = []
    y_true_list = []
    y_pred_list = []

    for i, unit in enumerate(units_in_data):
        pred_val = float(y_pred[i])
        true_val = ground_truth.get(unit)
        results.append({
            "unit_number": unit,
            "predicted_rul": round(pred_val, 2),
            "true_rul": true_val,
        })
        if true_val is not None:
            y_true_list.append(float(true_val))
            y_pred_list.append(pred_val)

        prediction_dao.log_prediction(
            conn=conn,
            model_id=model_record["id"],
            predicted_rul=pred_val,
            dataset_id=dataset_id,
            unit_number=unit,
        )

    metrics = {}
    if y_true_list:
        y_true_arr = np.clip(np.array(y_true_list), 0, RUL_CLIP)
        y_pred_arr = np.array(y_pred_list)
        metrics = {
            "rmse": round(rmse(y_true_arr, y_pred_arr), 4),
            "mape": round(mape(y_true_arr, y_pred_arr), 4),
            "smape": round(smape(y_true_arr, y_pred_arr), 4),
            "phm_score": round(phm_score(y_true_arr, y_pred_arr), 4),
        }

    return {
        "predictions": results,
        "metrics": metrics,
        "model_id": model_record["id"],
    }


def predict_window(
    conn: sqlite3.Connection,
    dataset_id: int,
    split: str,
    cycle_start: int,
    cycle_end: int,
    unit_numbers: Optional[list[int]] = None,
    model_id: Optional[int] = None,
) -> dict:
    """
    Predict RUL at cycle_end for engines within [cycle_start, cycle_end].
    Computes ground truth RUL automatically based on the split.

    Train split: GT_RUL = max_cycle_in_train - cycle_end, clipped at RUL_CLIP
    Test split:  GT_RUL = gt_rul_from_file + (max_test_cycle - cycle_end), clipped at RUL_CLIP

    Engines whose max cycle < cycle_end are silently excluded.

    Returns:
        {"predictions": [...], "metrics": {...}, "model_id": int}
    """
    model = model_service.get_model(conn, model_id)
    model_record = _get_model_record(conn, model_id)

    # fetch full series for selected engines (need max_cycle and the end-cycle row)
    df = dataset_service.get_sensor_data_as_df(conn, dataset_id, unit_numbers, split)
    if df.empty:
        raise ValueError(f"No {split} data found for dataset {dataset_id}.")

    # per-engine max cycle
    max_cycles = df.groupby("unit_number")["n_cycles"].max().to_dict()

    # engine clamping: drop engines that don't reach cycle_end
    valid_units = [u for u, mx in max_cycles.items() if mx >= cycle_end]
    clamped = set(max_cycles.keys()) - set(valid_units)
    if clamped:
        logger.debug(
            "predict_window: excluding engines %s (max_cycle < cycle_end=%d)", clamped, cycle_end
        )

    if not valid_units:
        raise ValueError(
            f"No engines reach cycle_end={cycle_end}. "
            "Reduce cycle_end or select engines with longer lifecycles."
        )

    # sanity check for train: assert the end-cycle row actually exists per engine
    if split == "train":
        df_valid = df[df["unit_number"].isin(valid_units)]
        present_at_end = set(df_valid[df_valid["n_cycles"] == cycle_end]["unit_number"].unique())
        missing = set(valid_units) - present_at_end
        if missing:
            raise ValueError(
                f"Training data is incomplete: engines {missing} are missing cycle {cycle_end} "
                "despite having a higher max cycle. Check data ingestion."
            )

    # load adapter to know how much history is needed per engine
    adapter = _load_adapter(model_record)
    history = adapter.required_history()

    # take the last `history` cycles up to cycle_end per valid engine, then run pipeline + adapter
    df_window = df[
        (df["unit_number"].isin(valid_units)) &
        (df["n_cycles"] <= cycle_end) &
        (df["n_cycles"] > cycle_end - history)
    ].copy()

    df_window = _load_pipeline(model_record).transform(df_window)
    feature_cols = [c for c in FEATURE_COLUMNS if c in df_window.columns]
    X = adapter.transform_predict(df_window, feature_cols)
    y_pred = model.predict(X)

    # ground truth computation
    ground_truth_map: dict[int, Optional[int]] = {}
    if split == "train":
        for u in valid_units:
            raw_gt = max_cycles[u] - cycle_end
            ground_truth_map[u] = int(np.clip(raw_gt, 0, RUL_CLIP))
    else:
        # test: GT = file_rul + (max_test_cycle - cycle_end), clipped
        file_gt = dataset_service.get_rul_ground_truth(conn, dataset_id, valid_units)
        for u in valid_units:
            file_rul = file_gt.get(u)
            max_test = max_cycles.get(u)
            if file_rul is not None and max_test is not None:
                raw_gt = file_rul + (max_test - cycle_end)
                ground_truth_map[u] = int(np.clip(raw_gt, 0, RUL_CLIP))
            else:
                ground_truth_map[u] = None

    units_in_data = adapter.engines_ordered(df_window)
    results = []
    y_true_list = []
    y_pred_list = []

    for i, unit in enumerate(units_in_data):
        pred_val = float(y_pred[i])
        true_val = ground_truth_map.get(unit)
        results.append({
            "unit_number": unit,
            "predicted_rul": round(pred_val, 2),
            "true_rul": true_val,
            "cycle_start": cycle_start,
            "cycle_end": cycle_end,
        })
        if true_val is not None:
            y_true_list.append(float(true_val))
            y_pred_list.append(pred_val)

        prediction_dao.log_prediction(
            conn=conn,
            model_id=model_record["id"],
            predicted_rul=pred_val,
            dataset_id=dataset_id,
            unit_number=unit,
        )

    metrics = {}
    if y_true_list:
        y_true_arr = np.array(y_true_list)
        y_pred_arr = np.array(y_pred_list)
        metrics = {
            "rmse": round(rmse(y_true_arr, y_pred_arr), 4),
            "mape": round(mape(y_true_arr, y_pred_arr), 4),
            "smape": round(smape(y_true_arr, y_pred_arr), 4),
            "phm_score": round(phm_score(y_true_arr, y_pred_arr), 4),
        }

    return {
        "predictions": results,
        "metrics": metrics,
        "model_id": model_record["id"],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_pipeline(model_record: dict) -> PreprocessingPipeline:
    """Load the saved inference pipeline for the given model."""
    artifact_path = model_record.get("artifact_path", "")
    pipeline_path = os.path.join(os.path.dirname(artifact_path), "pipeline.pkl")
    return PreprocessingPipeline.load_state(pipeline_path)


def _load_adapter(model_record: dict):
    """Load the saved InputAdapter, falling back to FlatAdapter for old artifacts."""
    from backend.preprocessing.input_adapter import InputAdapter, FlatAdapter
    artifact_path = model_record.get("artifact_path", "")
    adapter_path = os.path.join(os.path.dirname(artifact_path), "input_adapter.pkl")
    if os.path.exists(adapter_path):
        return InputAdapter.load(adapter_path)
    return FlatAdapter()


def _extract_features(df: pd.DataFrame) -> np.ndarray:
    """Extract the feature columns present in the DataFrame as a numpy array."""
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    return df[available].values.astype(np.float64)


def _get_model_record(conn: sqlite3.Connection, model_id: Optional[int]) -> dict:
    from backend.database.dao import model_dao
    record = (
        model_dao.get_model(conn, model_id)
        if model_id is not None
        else model_dao.get_active_model(conn)
    )
    if record is None:
        raise ValueError("No model found.")
    return record
