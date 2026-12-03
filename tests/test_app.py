"""Automated tests for the Streamlit application (app.py)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_renders_and_predicts():
    """Verify app.py loads verified pipelines, renders without exceptions, and scores a restaurant."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"App raised unexpected exception on load: {at.exception}"

    # Submit the single-prediction form
    at.button[0].click()
    at.run()
    assert not at.exception, f"App raised unexpected exception on predict: {at.exception}"
    # Verify predicted rating output is rendered
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Predicted Aggregate Rating" in markdown_text


def test_validated_prediction_helper_handles_errors_and_warnings():
    """Verify _run_validated_prediction catches validation errors and unfamiliar-category warnings."""
    from app import _run_validated_prediction, load_all_pipelines

    pipelines = load_all_pipelines()
    rated_pipe = next(iter(pipelines.values()))

    # Invalid coordinates should return clean error string instead of crashing
    bad_df = pd.DataFrame([{
        "Restaurant Name": "Bad Coords",
        "Country Code": 1,
        "City": "New Delhi",
        "Locality": "CP",
        "Address": "CP",
        "Longitude": 999.0,
        "Latitude": 28.6,
        "Cuisines": "Indian",
        "Average Cost for two": 500.0,
        "Currency": "Indian Rupees(Rs.)",
        "Has Table booking": "No",
        "Has Online delivery": "No",
        "Is delivering now": "No",
        "Price range": 2,
        "Votes": 50,
    }])
    preds, report, warns, err = _run_validated_prediction(rated_pipe, bad_df)
    assert preds is None
    assert report is None
    assert err is not None and "Longitude" in err

    # Unfamiliar currency/city should succeed with warnings captured
    unseen_df = bad_df.copy()
    unseen_df.loc[0, "Longitude"] = 139.7016
    unseen_df.loc[0, "Latitude"] = 35.6595
    unseen_df.loc[0, "Country Code"] = 392
    unseen_df.loc[0, "City"] = "Tokyo"
    unseen_df.loc[0, "Currency"] = "Japanese Yen(JPY)"
    preds_ok, report_ok, warns_ok, err_ok = _run_validated_prediction(rated_pipe, unseen_df)
    assert err_ok is None
    assert preds_ok is not None and len(preds_ok) == 1
    assert report_ok is not None
    assert len(warns_ok) >= 1
