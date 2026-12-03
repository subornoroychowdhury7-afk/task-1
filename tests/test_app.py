"""Comprehensive automated tests for the Streamlit application (app.py)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _sample_row(with_votes: bool = True) -> dict:
    row = {
        "Restaurant Name": "Bistro Meridian",
        "Country Code": 1,
        "City": "New Delhi",
        "Locality": "Khan Market",
        "Address": "14 Khan Market, New Delhi",
        "Longitude": 77.2270,
        "Latitude": 28.6000,
        "Cuisines": "Continental, Italian",
        "Average Cost for two": 1800.0,
        "Currency": "Indian Rupees(Rs.)",
        "Has Table booking": "Yes",
        "Has Online delivery": "No",
        "Is delivering now": "No",
        "Price range": 3,
    }
    if with_votes:
        row["Votes"] = 240
    return row


def test_app_all_three_tracks_switching_and_benchmarks():
    """Verify Track B, Track C, Track A track switching, predictions, uncertainty notes, and benchmarks tab."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    # Track B (default): submit prediction
    at.button[0].click()
    at.run()
    assert not at.exception
    md_b = " ".join(m.value for m in at.markdown)
    assert "Predicted Aggregate Rating" in md_b
    assert "LightGBM" in md_b
    captions_b = " ".join(c.value for c in at.caption)
    assert "typical prediction error" in captions_b

    # Benchmarks & SHAP tab renders Track A, B, C and SHAP headings
    assert "Track B — Primary Rated Quality Benchmark" in md_b
    assert "Track C — Pre-Launch Cold-Start Benchmark" in md_b
    assert "Track A — Full-Dataset Benchmark" in md_b
    assert "Top 15 Feature Associations (SHAP" in md_b

    # Switch to Track C (Cold-Start, No Votes)
    at.sidebar.radio[0].set_value("Track C — Pre-Launch Cold-Start (XGBoost, No Votes)").run()
    assert not at.exception
    at.button[0].click()
    at.run()
    assert not at.exception
    md_c = " ".join(m.value for m in at.markdown)
    assert "XGBoost" in md_c
    info_c = " ".join(i.value for i in at.info)
    assert "unseen cities are less reliable" in info_c

    # Switch to Track A (Full Dataset)
    at.sidebar.radio[0].set_value("Track A — Full Dataset Hurdle/Regime (XGBoost)").run()
    assert not at.exception
    at.button[0].click()
    at.run()
    assert not at.exception
    md_a = " ".join(m.value for m in at.markdown)
    assert "0.0 – 4.9" in md_a


def test_validated_prediction_helper_and_batch_limits():
    """Verify single/batch validation, upload resource limits, invalid/empty CSVs, and drift alerts."""
    from app import (
        MAX_BATCH_COLUMNS,
        MAX_BATCH_ROWS,
        MAX_UPLOAD_BYTES,
        _run_validated_prediction,
        load_all_pipelines,
        validate_batch_upload_limits,
    )

    pipelines = load_all_pipelines()
    rated_pipe = pipelines["Track B — Rated Restaurant Quality (LightGBM)"]

    # 1. Invalid coordinates rejected gracefully
    bad_df = pd.DataFrame([_sample_row(with_votes=True)])
    bad_df.loc[0, "Longitude"] = 999.0
    preds, report, warns, err = _run_validated_prediction(rated_pipe, bad_df)
    assert preds is None and report is None
    assert err is not None and "Longitude" in err

    # 2. Unfamiliar currency/city succeeds with captured warnings
    unseen_df = pd.DataFrame([_sample_row(with_votes=True)])
    unseen_df.loc[0, "Longitude"] = 139.7016
    unseen_df.loc[0, "Latitude"] = 35.6595
    unseen_df.loc[0, "Country Code"] = 392
    unseen_df.loc[0, "City"] = "Tokyo"
    unseen_df.loc[0, "Currency"] = "Japanese Yen(JPY)"
    preds_ok, report_ok, warns_ok, err_ok = _run_validated_prediction(rated_pipe, unseen_df)
    assert err_ok is None and preds_ok is not None and len(preds_ok) == 1
    assert len(warns_ok) >= 1

    # 3. Resource limits: empty CSV, oversized file, oversized rows, oversized columns
    assert "0 rows" in (validate_batch_upload_limits(pd.DataFrame()) or "")
    ok_df = pd.DataFrame([_sample_row(with_votes=True)])
    assert validate_batch_upload_limits(ok_df, file_size_bytes=1024) is None
    assert "exceeds" in (validate_batch_upload_limits(ok_df, file_size_bytes=MAX_UPLOAD_BYTES + 1) or "")

    too_many_rows = pd.concat([ok_df] * (MAX_BATCH_ROWS + 1), ignore_index=True)
    assert "exceeding the maximum batch limit" in (validate_batch_upload_limits(too_many_rows) or "")

    too_many_cols = ok_df.copy()
    for idx in range(MAX_BATCH_COLUMNS + 5):
        too_many_cols[f"extra_{idx}"] = 1
    assert "columns" in (validate_batch_upload_limits(too_many_cols) or "")

    # 4. Invalid CSV schema rejected cleanly
    invalid_schema_df = pd.DataFrame([{"foo": 1, "bar": 2}])
    preds_bad, _, _, err_schema = _run_validated_prediction(rated_pipe, invalid_schema_df)
    assert preds_bad is None and err_schema is not None

    # 5. End-to-end batch drift detection with shifted Votes and City
    drifted_batch = pd.concat([ok_df] * 25, ignore_index=True)
    drifted_batch["Votes"] = 99999
    drifted_batch["City"] = "CompletelyNewCity"
    preds_drift, rep_drift, _, err_drift = _run_validated_prediction(rated_pipe, drifted_batch)
    assert err_drift is None and preds_drift is not None and rep_drift is not None
    assert len(rep_drift["drift_alerts"]) > 0
    assert rep_drift["small_batch_warning"] is False


def test_sidebar_renders_compatibility_and_integrity_status():
    """Verify sidebar displays SHA-256 integrity status and compatibility details expander."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception
    sidebar_text = " ".join(
        [el.value for el in at.sidebar.success]
        + [el.value for el in at.sidebar.info]
        + [el.value for el in at.sidebar.caption]
    )
    assert "SHA-256 Checksum Integrity: Verified" in sidebar_text
    assert "integrity check only" in sidebar_text
