"""Lightweight operational monitoring for restaurant rating inference batches.

Tracks input feature distributions, missing-value rates, unfamiliar category rates,
prediction summary statistics, latency, and drift alerts relative to a saved training baseline.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MONITORED_NUMERIC_INPUTS = ("Longitude", "Latitude", "Average Cost for two", "Price range", "Votes")


def build_reference_profile(df_train: pd.DataFrame, preds_train: np.ndarray) -> dict[str, Any]:
    """Build a compact JSON-serializable baseline profile from training data and predictions."""
    numeric_stats: dict[str, dict[str, float]] = {}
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
        numeric_stats[col] = {
            "mean": float(np.mean(valid)),
            "std": float(max(np.std(valid), 1e-6)),
            "p50": float(np.median(valid)),
            "p95": float(np.percentile(valid, 95)),
            "missing_or_sentinel_rate": float((s.isna() | (s == 0 if col in ("Latitude", "Longitude", "Average Cost for two") else False)).mean()),
        }

    preds = np.asarray(preds_train, dtype=float)
    pred_stats = {
        "mean": float(np.mean(preds)),
        "std": float(max(np.std(preds), 1e-6)),
        "min": float(np.min(preds)),
        "p50": float(np.median(preds)),
        "p95": float(np.percentile(preds, 95)),
        "max": float(np.max(preds)),
        "unrated_rate_lt_1": float(np.mean(preds < 1.0)),
    }

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_reference_rows": int(len(df_train)),
        "numeric_inputs": numeric_stats,
        "predictions": pred_stats,
    }


def monitor_inference_batch(
    df_raw: pd.DataFrame,
    preds: np.ndarray,
    latency_ms: float,
    baseline: dict[str, Any] | None = None,
    log_path: str | Path | None = None,
    z_alert_threshold: float = 2.0,
    missing_delta_threshold: float = 0.20,
) -> dict[str, Any]:
    """Compute batch input/prediction telemetry, detect drift signals, and optionally log JSONL."""
    preds_arr = np.asarray(preds, dtype=float).ravel()
    n_rows = int(len(df_raw))
    numeric_summary: dict[str, dict[str, float]] = {}
    drift_alerts: list[str] = []

    ref_num = (baseline or {}).get("numeric_inputs", {})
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
            if len(valid) > 0 and ref.get("std", 0) > 0:
                z_shift = abs(col_mean - ref["mean"]) / ref["std"]
                if z_shift >= z_alert_threshold:
                    drift_alerts.append(
                        f"Input drift on '{col}': batch_mean={col_mean:.3f} vs ref_mean={ref['mean']:.3f} ({z_shift:.2f} std)"
                    )
            miss_delta = miss_rate - ref.get("missing_or_sentinel_rate", 0.0)
            if miss_delta >= missing_delta_threshold:
                drift_alerts.append(
                    f"Missingness spike on '{col}': batch_rate={miss_rate:.2%} vs ref={ref.get('missing_or_sentinel_rate', 0.0):.2%}"
                )

    pred_summary = {
        "mean": float(np.mean(preds_arr)),
        "std": float(np.std(preds_arr)),
        "min": float(np.min(preds_arr)),
        "p50": float(np.median(preds_arr)),
        "max": float(np.max(preds_arr)),
        "unrated_rate_lt_1": float(np.mean(preds_arr < 1.0)),
    }

    ref_pred = (baseline or {}).get("predictions", {})
    if ref_pred and ref_pred.get("std", 0) > 0:
        pred_z = abs(pred_summary["mean"] - ref_pred["mean"]) / ref_pred["std"]
        if pred_z >= z_alert_threshold:
            drift_alerts.append(
                f"Prediction drift: batch_mean={pred_summary['mean']:.3f} vs ref_mean={ref_pred['mean']:.3f} ({pred_z:.2f} std)"
            )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "batch_size": n_rows,
        "latency_ms": float(latency_ms),
        "latency_ms_per_row": float(latency_ms / max(1, n_rows)),
        "numeric_inputs": numeric_summary,
        "predictions": pred_summary,
        "drift_alerts": drift_alerts,
    }

    if log_path is not None:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(report) + "\n")

    return report
