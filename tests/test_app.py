"""Comprehensive automated tests for the Streamlit application (app.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture(autouse=True)
def _isolate_event_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Streamlit AppTest runs from writing test rows into the repo's local SQLite file."""
    import src.event_store as event_store_mod

    monkeypatch.setattr(event_store_mod, "DEFAULT_SQLITE_PATH", tmp_path / "prediction_events.sqlite3")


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


def test_batch_csv_upload_ui_formula_sanitization_and_duplicate_headers():
    """Simulate real Streamlit file_uploader interactions: valid CSV, formula sanitization, duplicate headers, empty & invalid schema."""
    from app import _run_validated_prediction, sanitize_csv_export_df, validate_raw_csv_headers

    # 1. End-to-end UI upload of valid batch with formula-injection strings & drift trigger
    rows = [_sample_row(with_votes=True) for _ in range(25)]
    rows[0]["Restaurant Name"] = "=HYPERLINK(\"http://evil.example\",\"Click\")"
    rows[1]["Address"] = "+SUM(1,1)"
    rows[2]["Locality"] = "-cmd"
    rows[3]["Cuisines"] = "@evil"
    for r in rows:
        r["Votes"] = 99999
        r["City"] = "CompletelyUnseenCity"
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    at.file_uploader[0].upload("batch_test.csv", csv_bytes, "text/csv").run()
    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "Rows Scored" in metric_labels
    assert "Drift Alerts" in metric_labels
    warning_text = " ".join(w.value for w in at.warning)
    assert "drift" in warning_text.lower() or "psi" in warning_text.lower()

    # Verify sanitize_csv_export_df escapes formula-leading text cells without mutating input or numeric cols
    df_orig = pd.DataFrame(rows)
    df_safe = sanitize_csv_export_df(df_orig)
    assert df_orig.loc[0, "Restaurant Name"].startswith("=")
    assert df_safe.loc[0, "Restaurant Name"].startswith("'=")
    assert df_safe.loc[1, "Address"].startswith("'+")
    assert df_safe.loc[2, "Locality"].startswith("'-")
    assert df_safe.loc[3, "Cuisines"].startswith("'@")
    assert pd.api.types.is_float_dtype(df_safe["Longitude"])

    # 2. Duplicate CSV headers rejected before pandas renames to City.1
    dup_csv = b"Restaurant Name,City,City,Country Code\nA,Delhi,Mumbai,1\n"
    assert "duplicate column header(s): ['City']" in (validate_raw_csv_headers(dup_csv) or "")
    at_dup = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at_dup.run()
    at_dup.file_uploader[0].upload("dup.csv", dup_csv, "text/csv").run()
    assert not at_dup.exception
    assert any("duplicate column header" in e.value.lower() for e in at_dup.error)

    # 3. Empty CSV rejected via UI
    at_empty = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at_empty.run()
    at_empty.file_uploader[0].upload("empty.csv", b"", "text/csv").run()
    assert not at_empty.exception
    assert any("empty" in e.value.lower() for e in at_empty.error)

    # 4. Invalid schema CSV rejected via UI
    bad_schema_csv = b"foo,bar\n1,2\n"
    at_bad = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at_bad.run()
    at_bad.file_uploader[0].upload("bad_schema.csv", bad_schema_csv, "text/csv").run()
    assert not at_bad.exception
    assert any("batch validation error" in e.value.lower() for e in at_bad.error)

    # 5. Generic exception fallback hides internal details
    class _BrokenPipeline:
        def predict_and_monitor(self, df, warn_unseen=True):
            raise KeyError("internal_secret_column_key")

    preds, rep, _, err_msg = _run_validated_prediction(_BrokenPipeline(), pd.DataFrame([_sample_row()]))
    assert preds is None and rep is None
    assert err_msg == "An unexpected error occurred during prediction. Please verify your input data and try again."
    assert "internal_secret_column_key" not in err_msg

    # 6. Ground-truth closeness summary displayed when Aggregate rating column is provided
    eval_df = pd.DataFrame([_sample_row(with_votes=True), _sample_row(with_votes=True)])
    eval_df["Aggregate rating"] = [3.8, 3.9]
    at_eval = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at_eval.run()
    at_eval.file_uploader[0].upload("eval.csv", eval_df.to_csv(index=False).encode("utf-8"), "text/csv").run()
    assert not at_eval.exception
    assert any("ground-truth accuracy check" in s.value.lower() for s in at_eval.success)
