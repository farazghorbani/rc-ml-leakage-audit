"""Evaluation metrics for RC/CTS dynamic soil property prediction and physical consistency."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

TargetType = Literal["g_gmax", "damping", "g_mpa"]


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute R^2, MAE, RMSE, and a20 (% within +-20% relative tolerance)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(yt), 1e-12)
    rel_err = np.abs(yp - yt) / denom
    a20_pct = float(100.0 * np.mean(rel_err <= 0.20))
    return {
        "r2": float(r2_score(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "a20_pct": a20_pct,
    }


def curve_level_mean_r2(
    specimen_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_points: int = 3,
) -> float:
    """Compute arithmetic mean of specimen-wise R^2 across curves with >= min_points."""
    sids = np.asarray(specimen_ids)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    r2_list: list[float] = []
    for sid in np.unique(sids):
        mask = sids == sid
        if int(mask.sum()) < min_points:
            continue
        yt_c = yt[mask]
        if np.var(yt_c) <= 1e-12:
            continue
        r2_list.append(float(r2_score(yt_c, yp[mask])))
    if not r2_list:
        return float("nan")
    return float(np.mean(r2_list))


def monotonicity_violation_rate(
    specimen_ids: np.ndarray,
    gamma_pct: np.ndarray,
    preds: np.ndarray,
    target_type: TargetType,
    tol: float = 1e-9,
) -> dict[str, float]:
    """Quantify adjacent-pair and curve-level monotonicity violations across specimens."""
    sids = np.asarray(specimen_ids)
    gamma = np.asarray(gamma_pct, dtype=float)
    yp = np.asarray(preds, dtype=float)

    total_pairs = 0
    violated_pairs = 0
    total_curves = 0
    violated_curves = 0
    is_decreasing = target_type in ("g_gmax", "g_mpa")

    for sid in np.unique(sids):
        mask = sids == sid
        g_c = gamma[mask]
        y_c = yp[mask]
        if len(g_c) < 2:
            continue
        total_curves += 1
        order = np.argsort(g_c, kind="mergesort")
        diffs = np.diff(y_c[order])
        bad = diffs > tol if is_decreasing else diffs < -tol
        n_bad = int(np.sum(bad))
        total_pairs += len(diffs)
        violated_pairs += n_bad
        if n_bad > 0:
            violated_curves += 1

    pair_pct = 100.0 * violated_pairs / total_pairs if total_pairs > 0 else 0.0
    curve_pct = 100.0 * violated_curves / total_curves if total_curves > 0 else 0.0
    return {
        "pair_violation_pct": float(pair_pct),
        "curve_violation_pct": float(curve_pct),
        "violated_pairs": int(violated_pairs),
        "total_pairs": int(total_pairs),
        "violated_curves": int(violated_curves),
        "total_curves": int(total_curves),
    }


def evaluate_predictions(
    specimen_ids: np.ndarray,
    gamma_pct: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_type: TargetType,
) -> dict[str, float]:
    """Compute complete evaluation dictionary combining point metrics, curve R^2, and monotonicity."""
    metrics = compute_regression_metrics(y_true, y_pred)
    metrics["curve_mean_r2"] = curve_level_mean_r2(specimen_ids, y_true, y_pred)
    mono = monotonicity_violation_rate(specimen_ids, gamma_pct, y_pred, target_type)
    metrics["mono_pair_violation_pct"] = mono["pair_violation_pct"]
    metrics["mono_curve_violation_pct"] = mono["curve_violation_pct"]
    metrics["n_points"] = int(len(y_true))
    metrics["n_curves"] = int(len(np.unique(specimen_ids)))
    return metrics
