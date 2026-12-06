from __future__ import annotations

import pandas as pd
import pytest

from src.event_store import PredictionEventStore


def test_prediction_events_attach_delayed_labels_and_evaluate(tmp_path):
    store = PredictionEventStore(sqlite_path=tmp_path / "events.sqlite3")
    ids = store.record_predictions(
        [3.8, 4.1, 2.9],
        model_name="LightGBM",
        track="track_b_rated",
        model_version="sha256:abc123",
        support_diagnostics=[
            {"support_status": "supported"},
            {"support_status": "unseen_categories", "unseen_city": True},
            {"support_status": "supported"},
        ],
    )

    labels = pd.DataFrame({
        "Prediction ID": ids,
        "Aggregate rating": [4.0, 3.9, 3.0],
    })
    assert store.attach_labels(labels) == 3

    events = store.get_labeled_events()
    assert len(events) == 3
    assert set(events["prediction_id"]) == set(ids)
    assert events["actual_rating"].notna().all()
    report = store.evaluate_labeled_events()
    assert report["source"] == "prediction_event_store"
    assert report["batch_size"] == 3
    assert report["metrics"]["mae"] == pytest.approx((0.2 + 0.2 + 0.1) / 3)
    assert report["grouping"]["model_versions"] == ["sha256:abc123"]


def test_event_store_rejects_unknown_duplicate_and_invalid_labels(tmp_path):
    store = PredictionEventStore(sqlite_path=tmp_path / "events.sqlite3")
    prediction_id = store.record_predictions(
        [3.5], model_name="XGBoost", track="track_c", model_version="test"
    )[0]

    with pytest.raises(ValueError, match="Unknown Prediction ID"):
        store.attach_labels(pd.DataFrame({
            "Prediction ID": ["not-recorded"], "Aggregate rating": [3.5]
        }))

    with pytest.raises(ValueError, match="unique"):
        store.attach_labels(pd.DataFrame({
            "Prediction ID": [prediction_id, prediction_id],
            "Aggregate rating": [3.5, 3.6],
        }))

    with pytest.raises(ValueError, match="within"):
        store.attach_labels(pd.DataFrame({
            "Prediction ID": [prediction_id], "Aggregate rating": [5.0]
        }))

    store.attach_labels(pd.DataFrame({
        "Prediction ID": [prediction_id], "Aggregate rating": [3.5]
    }))
    with pytest.raises(ValueError, match="already has an attached label"):
        store.attach_labels(pd.DataFrame({
            "Prediction ID": [prediction_id], "Aggregate rating": [3.7]
        }))


def test_event_store_does_not_persist_raw_inputs(tmp_path):
    store = PredictionEventStore(sqlite_path=tmp_path / "events.sqlite3")
    prediction_id = store.record_predictions(
        [3.2],
        model_name="Ridge",
        track="track_b",
        support_diagnostics=[{"support_status": "supported"}],
    )[0]
    events = store.get_labeled_events()
    assert events.empty

    import sqlite3
    with sqlite3.connect(tmp_path / "events.sqlite3") as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_events)")}
    assert "restaurant_name" not in columns
    assert "address" not in columns
    assert prediction_id
