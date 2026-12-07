"""Lightweight operational monitoring diagnostic for restaurant rating inference batches.

Note: This module provides a lightweight diagnostic baseline (summary shifts, missingness rates,
categorical/numeric PSI, and optional JSONL logging) rather than a full production alerting platform.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MONITORED_NUMERIC_INPUTS = ("Longitude", "Latitude", "Average Cost for two", "Price range", "Votes")
MONITORED_CATEGORICAL_INPUTS = ("Country Code", "City", "Currency", "Has Table booking", "Has Online delivery", "Is delivering now")
PSI_BINS = 10
PSI_ALERT_THRESHOLD = 0.2  # PSI > 0.2 indicates significant drift


def _summarize_categorical_series(series: pd.Series) -> dict[str, Any]:
    """Compute category frequencies and true missingness without stringifying NaNs."""
    n_total = int(len(series))
    if n_total == 0:
        return {
            "categories": [],
            "proportions": [],
            "n_categories": 0,
            "missing_rate": 0.0,
            "n_valid": 0,
        }

    non_null = series.dropna()
    if pd.api.types.is_numeric_dtype(series) and len(non_null) > 0:
        # Preserve integer-like category formatting (e.g. Country Code 1.0 -> "1") when NaN upcasts int to float
        formatted = non_null.map(
            lambda v: str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer() else str(v)
        )
        cleaned = formatted.astype(str).str.strip()
    else:
        cleaned = non_null.astype(str).str.strip()

    valid = cleaned[cleaned != ""]
    n_valid = int(len(valid))
    missing_rate = float(1.0 - (n_valid / n_total))
    if n_valid == 0:
        return {
            "categories": [],
            "proportions": [],
            "n_categories": 0,
            "missing_rate": missing_rate,
            "n_valid": 0,
        }

    freq = valid.value_counts(normalize=True)
    return {
        "categories": freq.index.tolist(),
        "proportions": freq.values.tolist(),
        "n_categories": int(len(freq)),
        "missing_rate": missing_rate,
        "n_valid": n_valid,
    }


def _compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = PSI_BINS,
    alert_threshold: float = PSI_ALERT_THRESHOLD,
) -> tuple[float | None, str]:
    """Compute Population Stability Index between two numeric distributions using quantile bins.

    Returns (psi_value, status). Never masks calculation failures or constant-reference shifts as 0.0.
    """
    try:
        if len(expected) == 0 or len(actual) == 0:
            return None, "empty_input"
        quantiles = np.percentile(expected, np.linspace(0, 100, bins + 1))
        quantiles = np.unique(quantiles)
        if len(quantiles) < 2:
            if np.any(actual != quantiles[0]):
                return None, "constant_reference_shifted"
            return 0.0, "ok"

        if len(quantiles) == 2:
            # A binary reference feature has one meaningful split. Using only
            # [-inf, inf] would put every value in one bin and hide all drift.
            midpoint = quantiles[0] + (quantiles[1] - quantiles[0]) / 2.0
            edges = np.array([-np.inf, midpoint, np.inf])
        else:
            edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
        expected_counts, _ = np.histogram(expected, bins=edges)
        actual_counts, _ = np.histogram(actual, bins=edges)

        expected_pct = np.maximum(expected_counts / len(expected), 1e-6)
        actual_pct = np.maximum(actual_counts / len(actual), 1e-6)

        psi = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
        if not np.isfinite(psi):
            return None, "non_finite_psi"
        return psi, "drift" if psi >= alert_threshold else "ok"
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"


def _compute_categorical_psi(
    expected_props: dict[str, float],
    actual_props: dict[str, float],
    alert_threshold: float = PSI_ALERT_THRESHOLD,
    min_expected_share: float = 0.01,
) -> tuple[float | None, str]:
    """Compute categorical PSI while pooling sparse reference categories.

    Categories below the minimum reference share are pooled into one tail
    bucket. Actual categories absent from the reference, and known-but-rare
    categories, enter that same bucket. This prevents ordinary sampling
    variation across a long categorical tail from dominating PSI, while a
    material increase in tail/unseen-category mass remains detectable.

    A genuinely constant reference that changes to another category is still
    reported as constant_reference_shifted rather than being smoothed to zero.
    """
    try:
        if not expected_props or not actual_props:
            return None, "empty_input"
        if not 0.0 <= min_expected_share < 1.0:
            raise ValueError("min_expected_share must be in [0, 1).")
        if len(expected_props) == 1 and set(actual_props.keys()) != set(expected_props.keys()):
            return None, "constant_reference_shifted"

        tail_key = "__OTHER_RARE_OR_UNSEEN__"
        if tail_key in expected_props or tail_key in actual_props:
            raise ValueError(f"Reserved categorical PSI bucket {tail_key!r} is present in input.")

        retained = {
            str(cat): float(prop)
            for cat, prop in expected_props.items()
            if float(prop) >= min_expected_share
        }
        rare_expected = sum(
            float(prop) for prop in expected_props.values()
            if float(prop) < min_expected_share
        )
        grouped_expected = dict(retained)
        if rare_expected > 0.0:
            grouped_expected[tail_key] = rare_expected

        grouped_actual: dict[str, float] = {}
        for cat, prop in actual_props.items():
            key = str(cat) if str(cat) in retained else tail_key
            grouped_actual[key] = grouped_actual.get(key, 0.0) + float(prop)

        all_cats = set(grouped_expected) | set(grouped_actual)
        psi = 0.0
        for cat in all_cats:
            exp_pct = max(float(grouped_expected.get(cat, 0.0)), 1e-6)
            act_pct = max(float(grouped_actual.get(cat, 0.0)), 1e-6)
            psi += (act_pct - exp_pct) * np.log(act_pct / exp_pct)

        if not np.isfinite(psi):
            return None, "non_finite_psi"
        return float(psi), "drift" if psi >= alert_threshold else "ok"
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"


def build_reference_profile(
    df_train: pd.DataFrame, 
    preds_train: np.ndarray,
    df_heldout: pd.DataFrame | None = None,
    preds_heldout: np.ndarray | None = None
) -> dict[str, Any]:
    """Build a compact JSON-serializable baseline profile from training data and predictions.
    
    If held-out data is provided, use its predictions as the reference distribution
    for prediction drift detection (more robust than training predictions).
    """
    numeric_stats: dict[str, dict[str, float]] = {}
    numeric_arrays: dict[str, np.ndarray] = {}
    
    for col in MONITORED_NUMERIC_INPUTS:
        if col not in df_train.columns:
            continue
        s = pd.to_numeric(df_train[col], errors="coerce")
        valid = s.dropna().to_numpy(dtype=float)
        if col == "Average Cost for two":
            valid = valid[valid > 0]
        elif col in ("Latitude", "Longitude"):
            valid = valid[valid != 0]
        if len(valid) == 0:
            continue
        numeric_arrays[col] = valid
        numeric_stats[col] = {
            "mean": float(np.mean(valid)),
            "std": float(max(np.std(valid), 1e-6)),
            "p50": float(np.median(valid)),
            "p95": float(np.percentile(valid, 95)),
            "missing_or_sentinel_rate": float((s.isna() | (s == 0 if col in ("Latitude", "Longitude", "Average Cost for two") else False)).mean()),
        }

    # Categorical baselines
    categorical_stats: dict[str, dict[str, Any]] = {}
    for col in MONITORED_CATEGORICAL_INPUTS:
        if col not in df_train.columns:
            continue
        cat_stats = _summarize_categorical_series(df_train[col])
        categorical_stats[col] = {
            "categories": cat_stats["categories"],
            "proportions": cat_stats["proportions"],
            "n_categories": cat_stats["n_categories"],
            "missing_rate": cat_stats["missing_rate"],
        }

    # Use held-out predictions for reference if available (more robust)
    pred_ref = preds_heldout if preds_heldout is not None else preds_train
    preds = np.asarray(pred_ref, dtype=float)
    pred_stats = {
        "mean": float(np.mean(preds)),
        "std": float(max(np.std(preds), 1e-6)),
        "min": float(np.min(preds)),
        "p50": float(np.median(preds)),
        "p95": float(np.percentile(preds, 95)),
        "max": float(np.max(preds)),
        "unrated_rate_lt_1": float(np.mean(preds < 1.0)),
    }
    pred_array = preds

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_reference_rows": int(len(df_train)),
        "numeric_inputs": numeric_stats,
        "categorical_inputs": categorical_stats,
        "predictions": pred_stats,
        "_numeric_arrays": {k: v.tolist() for k, v in numeric_arrays.items()},
        "_pred_array": pred_array.tolist(),
    }


def monitor_inference_batch(
    df_raw: pd.DataFrame,
    preds: np.ndarray,
    latency_ms: float,
    baseline: dict[str, Any] | None = None,
    log_path: str | Path | None = None,
    z_alert_threshold: float = 2.0,
    missing_delta_threshold: float = 0.20,
    psi_alert_threshold: float = PSI_ALERT_THRESHOLD,
    min_batch_size: int = 20,
) -> dict[str, Any]:
    """Compute batch input/prediction telemetry, detect drift signals, and optionally log JSONL.
    
    Drift detection includes:
    - Z-score based mean shift for numeric features
    - Missingness rate changes
    - Population Stability Index (PSI) for numeric and categorical features
    - Prediction distribution drift (mean shift + PSI)
    """
    if not isinstance(df_raw, pd.DataFrame):
        raise TypeError("df_raw must be a pandas DataFrame.")
    if df_raw.empty:
        raise ValueError("Cannot monitor an empty inference batch.")

    preds_arr = np.asarray(preds, dtype=float).ravel()
    n_rows = int(len(df_raw))
    if preds_arr.size != n_rows:
        raise ValueError(
            f"Prediction count must match the inference batch size; got {preds_arr.size} "
            f"predictions for {n_rows} rows."
        )
    if not np.isfinite(preds_arr).all():
        raise ValueError("Inference predictions must contain only finite values.")
    if ((preds_arr < 0.0) | (preds_arr > 4.9)).any():
        raise ValueError("Inference predictions must lie within [0.0, 4.9].")
    if isinstance(latency_ms, bool) or not np.isfinite(latency_ms) or latency_ms < 0.0:
        raise ValueError("latency_ms must be a finite non-negative number.")
    if isinstance(min_batch_size, bool) or not isinstance(min_batch_size, int) or min_batch_size < 1:
        raise ValueError("min_batch_size must be a positive integer.")
    for threshold_name, threshold_value in (
        ("z_alert_threshold", z_alert_threshold),
        ("missing_delta_threshold", missing_delta_threshold),
        ("psi_alert_threshold", psi_alert_threshold),
    ):
        if (
            isinstance(threshold_value, bool)
            or not np.isfinite(threshold_value)
            or threshold_value < 0.0
        ):
            raise ValueError(f"{threshold_name} must be a finite non-negative number.")

    numeric_summary: dict[str, dict[str, float]] = {}
    categorical_summary: dict[str, dict[str, Any]] = {}
    drift_alerts: list[str] = []

    ref_num = (baseline or {}).get("numeric_inputs", {})
    ref_num_arrays = {k: np.array(v) for k, v in (baseline or {}).get("_numeric_arrays", {}).items()}
    ref_cat = (baseline or {}).get("categorical_inputs", {})
    ref_pred = (baseline or {}).get("predictions", {})
    ref_pred_array = np.array((baseline or {}).get("_pred_array", []))

    # Numeric feature drift
    for col in MONITORED_NUMERIC_INPUTS:
        if col not in df_raw.columns:
            continue
        s = pd.to_numeric(df_raw[col], errors="coerce")
        valid = s.dropna().to_numpy(dtype=float)
        if col == "Average Cost for two":
            valid = valid[valid > 0]
        elif col in ("Latitude", "Longitude"):
            valid = valid[valid != 0]
        miss_rate = float(
            (s.isna() | (s == 0 if col in ("Latitude", "Longitude", "Average Cost for two") else False)).mean()
        )
        col_mean = float(np.mean(valid)) if len(valid) > 0 else float("nan")
        col_std = float(np.std(valid)) if len(valid) > 0 else float("nan")
        numeric_summary[col] = {
            "mean": col_mean,
            "std": col_std,
            "missing_or_sentinel_rate": miss_rate,
        }

        if col in ref_num:
            ref = ref_num[col]
            # Z-score mean shift
            if len(valid) > 0 and ref.get("std", 0) > 0:
                z_shift = abs(col_mean - ref["mean"]) / ref["std"]
                if z_shift >= z_alert_threshold:
                    drift_alerts.append(
                        f"Input drift on '{col}': batch_mean={col_mean:.3f} vs ref_mean={ref['mean']:.3f} ({z_shift:.2f} std)"
                    )
            # Missingness spike
            miss_delta = miss_rate - ref.get("missing_or_sentinel_rate", 0.0)
            if miss_delta >= missing_delta_threshold:
                drift_alerts.append(
                    f"Missingness spike on '{col}': batch_rate={miss_rate:.2%} vs ref={ref.get('missing_or_sentinel_rate', 0.0):.2%}"
                )
            # PSI for numeric
            if col in ref_num_arrays:
                psi, psi_status = _compute_psi(ref_num_arrays[col], valid, alert_threshold=psi_alert_threshold)
                numeric_summary[col]["psi"] = psi
                numeric_summary[col]["psi_status"] = psi_status
                if psi is None:
                    drift_alerts.append(f"Numeric PSI unavailable/shifted on '{col}' ({psi_status})")
                elif psi >= psi_alert_threshold:
                    drift_alerts.append(
                        f"PSI drift on '{col}': PSI={psi:.3f} (threshold={psi_alert_threshold})"
                    )

    # Categorical feature drift
    for col in MONITORED_CATEGORICAL_INPUTS:
        if col not in df_raw.columns:
            continue
        cat_stats = _summarize_categorical_series(df_raw[col])
        categorical_summary[col] = {
            "categories": cat_stats["categories"],
            "proportions": cat_stats["proportions"],
            "n_categories": cat_stats["n_categories"],
            "missing_rate": cat_stats["missing_rate"],
        }

        if col in ref_cat:
            ref = ref_cat[col]
            miss_delta = cat_stats["missing_rate"] - ref.get("missing_rate", 0.0)
            if miss_delta >= missing_delta_threshold:
                drift_alerts.append(
                    f"Missingness spike on '{col}': batch_rate={cat_stats['missing_rate']:.2%} vs ref={ref.get('missing_rate', 0.0):.2%}"
                )

            ref_props = dict(zip(ref.get("categories", []), ref.get("proportions", [])))
            act_props = {
                str(k): float(v)
                for k, v in zip(cat_stats["categories"], cat_stats["proportions"])
            }
            psi, psi_status = _compute_categorical_psi(ref_props, act_props, alert_threshold=psi_alert_threshold)
            categorical_summary[col]["psi"] = psi
            categorical_summary[col]["psi_status"] = psi_status
            if psi is None:
                drift_alerts.append(f"Categorical PSI unavailable/shifted on '{col}' ({psi_status})")
            elif psi >= psi_alert_threshold:
                drift_alerts.append(
                    f"Categorical PSI drift on '{col}': PSI={psi:.3f} (threshold={psi_alert_threshold})"
                )

    # Prediction drift
    pred_summary = {
        "mean": float(np.mean(preds_arr)),
        "std": float(np.std(preds_arr)),
        "min": float(np.min(preds_arr)),
        "p50": float(np.median(preds_arr)),
        "max": float(np.max(preds_arr)),
        "unrated_rate_lt_1": float(np.mean(preds_arr < 1.0)),
    }

    if ref_pred and ref_pred.get("std", 0) > 0:
        pred_z = abs(pred_summary["mean"] - ref_pred["mean"]) / ref_pred["std"]
        if pred_z >= z_alert_threshold:
            drift_alerts.append(
                f"Prediction drift: batch_mean={pred_summary['mean']:.3f} vs ref_mean={ref_pred['mean']:.3f} ({pred_z:.2f} std)"
            )
    
    if len(ref_pred_array) > 0:
        pred_psi, pred_psi_status = _compute_psi(ref_pred_array, preds_arr, alert_threshold=psi_alert_threshold)
        pred_summary["psi"] = pred_psi
        pred_summary["psi_status"] = pred_psi_status
        if pred_psi is None:
            drift_alerts.append(f"Prediction PSI unavailable/shifted ({pred_psi_status})")
        elif pred_psi >= psi_alert_threshold:
            drift_alerts.append(
                f"Prediction PSI drift: PSI={pred_psi:.3f} (threshold={psi_alert_threshold})"
            )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "batch_size": n_rows,
        "small_batch_warning": n_rows < min_batch_size,
        "latency_ms": float(latency_ms),
        "latency_ms_per_row": float(latency_ms / max(1, n_rows)),
        "numeric_inputs": numeric_summary,
        "categorical_inputs": categorical_summary,
        "predictions": pred_summary,
        "drift_alerts": drift_alerts,
    }

    if log_path is not None:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(report) + "\n")

    return report

def _coerce_rating_array(values: np.ndarray | pd.Series, name: str) -> np.ndarray:
    """Validate non-boolean, finite numeric rating values in [0.0, 4.9]."""
    raw_obj = np.asarray(values, dtype=object).ravel()
    if any(isinstance(v, (bool, np.bool_)) for v in raw_obj):
        raise ValueError(f"{name} must contain numeric ratings, not boolean values.")
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only finite values.") from exc
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values.")
    if ((arr < 0.0) | (arr > 4.9)).any():
        raise ValueError(f"{name} must lie within [0.0, 4.9].")
    return arr


def evaluate_labeled_batch(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    *,
    max_mae: float | None = None,
    max_rmse: float | None = None,
    min_within_0_50_pct: float | None = None,
    min_batch_size: int = 20,
) -> dict[str, Any]:
    """Evaluate predictions after matching ground-truth labels become available.

    This is a retrospective quality check, separate from feature/prediction drift.
    Callers must join labels to the original predictions using a stable prediction
    or record ID before passing aligned arrays. This function does not collect,
    join, persist, or authenticate labels.

    Optional thresholds add simple operational alerts. They are policy inputs,
    not learned thresholds; choose them from business requirements and a stable
    validation baseline rather than tuning them on the batch being monitored.
    """
    raw_true = np.asarray(y_true, dtype=object).ravel()
    raw_pred = np.asarray(y_pred, dtype=object).ravel()

    if raw_true.size == 0:
        raise ValueError("A labeled batch must contain at least one row.")
    if raw_true.size != raw_pred.size:
        raise ValueError(
            f"Ground-truth and prediction arrays must have identical row counts; "
            f"got {raw_true.size} and {raw_pred.size}."
        )
    actual = _coerce_rating_array(y_true, "Ground-truth restaurant ratings")
    predicted = _coerce_rating_array(y_pred, "Predicted restaurant ratings")
    if isinstance(min_batch_size, bool) or not isinstance(min_batch_size, int) or min_batch_size < 1:
        raise ValueError("min_batch_size must be a positive integer.")

    for name, value in (("max_mae", max_mae), ("max_rmse", max_rmse)):
        if value is not None and (
            isinstance(value, bool) or not np.isfinite(value) or value < 0.0
        ):
            raise ValueError(f"{name} must be a finite non-negative number or None.")
    if min_within_0_50_pct is not None and (
        isinstance(min_within_0_50_pct, bool)
        or not np.isfinite(min_within_0_50_pct)
        or not 0.0 <= min_within_0_50_pct <= 100.0
    ):
        raise ValueError("min_within_0_50_pct must be within [0, 100] or None.")

    residual = predicted - actual
    abs_error = np.abs(residual)
    mse = float(np.mean(np.square(residual)))
    mae = float(np.mean(abs_error))
    rmse = float(np.sqrt(mse))
    target_ss = float(np.sum(np.square(actual - np.mean(actual))))
    r2 = (
        float(1.0 - np.sum(np.square(residual)) / target_ss)
        if actual.size >= 2 and target_ss > 0.0
        else None
    )
    within_025 = float(np.mean(abs_error <= 0.25) * 100.0)
    within_050 = float(np.mean(abs_error <= 0.50) * 100.0)

    alerts: list[str] = []
    if max_mae is not None and mae > max_mae:
        alerts.append(f"MAE {mae:.4f} exceeds configured maximum {max_mae:.4f}.")
    if max_rmse is not None and rmse > max_rmse:
        alerts.append(f"RMSE {rmse:.4f} exceeds configured maximum {max_rmse:.4f}.")
    if min_within_0_50_pct is not None and within_050 < min_within_0_50_pct:
        alerts.append(
            f"Within-0.50 accuracy {within_050:.2f}% is below configured minimum "
            f"{min_within_0_50_pct:.2f}%."
        )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "retrospective_labeled_batch",
        "batch_size": int(actual.size),
        "small_batch_warning": bool(actual.size < min_batch_size),
        "metrics": {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "bias_pred_minus_actual": float(np.mean(residual)),
            "median_absolute_error": float(np.median(abs_error)),
            "p90_absolute_error": float(np.quantile(abs_error, 0.90)),
            "p95_absolute_error": float(np.quantile(abs_error, 0.95)),
            "within_0_25_pct": within_025,
            "within_0_50_pct": within_050,
        },
        "configured_thresholds": {
            "max_mae": max_mae,
            "max_rmse": max_rmse,
            "min_within_0_50_pct": min_within_0_50_pct,
        },
        "alerts": alerts,
    }

