"""
scoring.py — Evaluation metrics for RUL prediction.

All functions accept numpy arrays and return a single float.
"""

from __future__ import annotations

import numpy as np

from config.ConfigConst import PHM_A1, PHM_A2


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error. Clips denominator to avoid div-by-zero."""
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return float(np.mean(2.0 * np.abs(y_true - y_pred) / denom))


def phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Asymmetric PHM scoring function for RUL prediction (eq. 11).

    Penalizes late predictions (d >= 0) more steeply than early predictions
    (d < 0), reflecting that overestimating remaining life is the more
    safety-critical error in aerospace prognostics.

        s = sum( exp(-d / a1) - 1 )  for d < 0,  a1 = 13
          = sum( exp( d / a2) - 1 )  for d >= 0, a2 = 10

    where d = y_pred - y_true (estimated RUL minus true RUL).

    Source: Saxena et al., "Damage Propagation Modeling for Aircraft Engine
    Run-to-Failure Simulation", 2008 International Conference on Prognostics
    and Health Management (PHM08), IEEE. https://ieeexplore.ieee.org/document/4711414
    """
    a1, a2 = PHM_A1, PHM_A2
    d = y_pred - y_true
    # np.where evaluates both branches before masking, so clip exponent args to
    # avoid overflow (float64 overflows above ~709); the unselected branch values
    # are discarded, so clamping does not affect the result.
    _MAX_EXP = 709.0
    scores = np.where(
        d < 0,
        np.exp(np.minimum(-d / a1, _MAX_EXP)) - 1,
        np.exp(np.minimum( d / a2, _MAX_EXP)) - 1,
    )
    # the paper defines this as a sum over a fixed test set; we normalize by n
    # so scores remain comparable across datasets with different numbers of engines
    return float(np.sum(scores) / len(scores))
