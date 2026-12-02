"""Automated test suite covering data loading, cleaning, leakage protection,
train/test isolation, Country+City grouping, currency-independent fallback,
reproducibility, model serialization, and inference validation."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.inference import RestaurantRatingPipeline, load_pipeline, validate_inference_dataframe
from src.models import compute_regression_metrics
from src.preprocessing import (
    EXPECTED_RAW_COLUMNS,
    LEAKAGE_COLUMNS,
    RestaurantFeatureEngineer,
    clean_raw_dataset,
    load_raw_dataset,
)
from src.train_evaluate import create_stratified_splits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "Dataset .csv"


def _make_synthetic_df(n: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_us = i % 2 == 0
        cc = 216 if is_us else 1
        curr = "Dollar($)" if is_us else "Indian Rupees(Rs.)"
        pr = int((i % 4) + 1)
        cost = (12 * pr) if is_us else (300 * pr)
        rows.append({
            "Restaurant ID": 100000 + i,
            "Restaurant Name": f"Place {i % 10}",
            "Country Code": cc,
            "City": "Springfield" if i < 20 else ("New Delhi" if not is_us else "Austin"),
            "Address": f"{i} Main Plaza",
            "Locality": "Downtown",
            "Locality Verbose": "Downtown, City",
            "Longitude": -89.65 + rng.normal(0, 0.01) if is_us else 77.21 + rng.normal(0, 0.01),
            "Latitude": 39.78 + rng.normal(0, 0.01) if is_us else 28.61 + rng.normal(0, 0.01),
            "Cuisines": "Italian, Pizza" if i % 3 else "North Indian, Chinese",
            "Average Cost for two": cost,
            "Currency": curr,
            "Has Table booking": "Yes" if pr >= 3 else "No",
            "Has Online delivery": "No" if is_us else "Yes",
            "Is delivering now": "No",
            "Switch to order menu": "No",
            "Price range": pr,
            "Aggregate rating": round(float(np.clip(2.4 + 0.4 * pr + rng.normal(0, 0.2), 1.8, 4.9)), 1),
            "Rating color": "Yellow",
            "Rating text": "Good",
            "Votes": int(10 + i * 5),
        })
    return pd.DataFrame(rows)


def test_dataset_loading_schema():
    df = load_raw_dataset(DATASET_PATH)
    assert len(df) == 9551
    assert tuple(df.columns) == EXPECTED_RAW_COLUMNS


def test_qa_record_removal_only_targeted():
    df = load_raw_dataset(DATASET_PATH)
    clean_df, summary = clean_raw_dataset(df, drop_qa_rows=True)
    assert summary.qa_rows_removed == 1
    assert summary.clean_rows == 9550
    assert 18419884 not in set(clean_df["Restaurant ID"])
    # Ensure legitimate "The Test" restaurant is NOT dropped
    assert 311229 in set(clean_df["Restaurant ID"])


def test_missing_value_handling_and_zero_sentinels():
    df = _make_synthetic_df(30)
    df.loc[0, "Cuisines"] = np.nan
    df.loc[1, "Longitude"] = 0.0
    df.loc[1, "Latitude"] = 0.0
    df.loc[2, "Average Cost for two"] = 0

    clean_df, summary = clean_raw_dataset(df, drop_qa_rows=False)
    assert summary.missing_cuisine_rows == 1
    assert summary.zero_coord_rows == 1
    assert summary.zero_cost_rows == 1

    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])
    assert not np.isnan(X_tr.to_numpy(dtype=float)).any()
    assert np.isfinite(X_tr.to_numpy(dtype=float)).all()


def test_leakage_protection():
    df = _make_synthetic_df(30)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])
    forbidden = set(LEAKAGE_COLUMNS) | {"Restaurant ID", "Switch to order menu", "Locality Verbose", "Address"}
    assert forbidden.isdisjoint(set(X_tr.columns))
    assert not any("Rating" in col for col in X_tr.columns)


def test_train_test_isolation():
    df = _make_synthetic_df(40)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    train_df = clean_df.iloc[:30].reset_index(drop=True)
    test_a = clean_df.iloc[30:].reset_index(drop=True)
    test_b = test_a.copy()
    test_b["Average Cost for two"] = 9999999.0
    test_b["Votes"] = 999999
    test_b["Latitude"] = -45.0

    fe1 = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2)
    X_tr1 = fe1.fit_transform(train_df, train_df["Aggregate rating"])
    _ = fe1.transform(test_a)

    fe2 = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2)
    X_tr2 = fe2.fit_transform(train_df, train_df["Aggregate rating"])
    _ = fe2.transform(test_b)

    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    assert np.allclose(fe1.scaler_.mean_, fe2.scaler_.mean_)


def test_city_stats_keyed_by_country_and_city():
    # Two countries sharing the exact same city name "Springfield" with distinct scales
    df = _make_synthetic_df(30)
    df.loc[df["Country Code"] == 1, "City"] = "Springfield"
    df.loc[df["Country Code"] == 216, "City"] = "Springfield"
    df.loc[df["Country Code"] == 1, "Votes"] = 1000
    df.loc[df["Country Code"] == 216, "Votes"] = 10
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)

    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True, scale_numeric=False)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])

    assert "1::Springfield" in fe.city_log_votes_mean_.index
    assert "216::Springfield" in fe.city_log_votes_mean_.index
    assert fe.city_log_votes_mean_["1::Springfield"] > fe.city_log_votes_mean_["216::Springfield"]
    # Each restaurant compared to its own (Country Code, City) peer baseline should average ~0
    assert abs(float(X_tr.loc[clean_df["Country Code"] == 1, "votes_rel_to_city"].mean())) < 1e-9
    assert abs(float(X_tr.loc[clean_df["Country Code"] == 216, "votes_rel_to_city"].mean())) < 1e-9


def test_unseen_currency_cost_fallback_is_currency_independent():
    df = _make_synthetic_df(30)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2)
    fe.fit_transform(clean_df, clean_df["Aggregate rating"])

    unseen = pd.DataFrame([
        {
            "Restaurant Name": "Shibuya Test",
            "Country Code": 392,
            "City": "Tokyo",
            "Locality": "Shibuya",
            "Address": "Shibuya",
            "Longitude": 139.70,
            "Latitude": 35.66,
            "Cuisines": "Ramen",
            "Average Cost for two": 0,
            "Currency": "Japanese Yen(JPY)",
            "Has Table booking": "No",
            "Has Online delivery": "No",
            "Is delivering now": "No",
            "Price range": 4,
            "Votes": 50,
        },
        {
            "Restaurant Name": "Shibuya Budget",
            "Country Code": 392,
            "City": "Tokyo",
            "Locality": "Shibuya",
            "Address": "Shibuya",
            "Longitude": 139.70,
            "Latitude": 35.66,
            "Cuisines": "Ramen",
            "Average Cost for two": 1500,
            "Currency": "Japanese Yen(JPY)",
            "Has Table booking": "No",
            "Has Online delivery": "No",
            "Is delivering now": "No",
            "Price range": 1,
            "Votes": 50,
        },
    ])
    unseen_clean, _ = clean_raw_dataset(unseen, drop_qa_rows=False)
    X_unseen = fe.transform(unseen_clean)
    assert not np.isnan(X_unseen.to_numpy(dtype=float)).any()
    assert (X_unseen["cost_unavailable"] == 1.0).all()
    assert np.allclose(X_unseen["log_cost"], 0.0)
    # Price range 4 fallback z-score must exceed Price range 1 fallback z-score
    assert X_unseen["cost_z_within_currency"].iloc[0] > X_unseen["cost_z_within_currency"].iloc[1]


def test_reproducibility_stratified_splits():
    df = _make_synthetic_df(120)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    tr1, va1, te1 = create_stratified_splits(clean_df, random_state=42)
    tr2, va2, te2 = create_stratified_splits(clean_df, random_state=42)
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(va1, va2)
    pd.testing.assert_frame_equal(te1, te2)


def test_inference_validation_and_roundtrip_serialization(tmp_path: Path):
    df = _make_synthetic_df(35)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])
    mdl = Ridge(alpha=1.0).fit(X_tr, clean_df["Aggregate rating"])

    pipe = RestaurantRatingPipeline(
        feature_engineer=fe, model=mdl, model_name="Ridge", clip_min=0.0, clip_max=4.9
    )
    artifact_path = tmp_path / "test_pipe.joblib"
    joblib.dump(pipe, artifact_path)
    loaded = load_pipeline(artifact_path)

    unseen = pd.DataFrame([{
        "Country Code": 999,
        "City": "Atlantis",
        "Longitude": 10.0,
        "Latitude": 20.0,
        "Cuisines": "Martian Fusion",
        "Average Cost for two": 100,
        "Currency": "Atlantian Credit",
        "Has Table booking": "No",
        "Has Online delivery": "No",
        "Is delivering now": "No",
        "Price range": 2,
        "Votes": 12,
    }])
    preds = loaded.predict(unseen)
    assert preds.shape == (1,)
    assert np.isfinite(preds).all()
    assert 0.0 <= preds[0] <= 4.9

    # Validation checks on bad inputs
    with pytest.raises(ValueError, match="Missing required inference column"):
        validate_inference_dataframe(unseen.drop(columns=["City"]), require_votes=True)
    with pytest.raises(ValueError, match="Votes"):
        bad_votes = unseen.copy()
        bad_votes["Votes"] = np.nan
        loaded.predict(bad_votes)
    with pytest.raises(ValueError, match="Price range"):
        bad_pr = unseen.copy()
        bad_pr["Price range"] = 99
        loaded.predict(bad_pr)


def test_adjusted_r2_restricted_to_linear_flag():
    y_true = np.array([2.0, 3.0, 4.0, 4.5, 3.5])
    y_pred = np.array([2.1, 2.9, 3.8, 4.4, 3.6])
    m_nonlinear = compute_regression_metrics(y_true, y_pred, n_features=2, include_adj_r2=False)
    m_linear = compute_regression_metrics(y_true, y_pred, n_features=2, include_adj_r2=True)
    assert np.isnan(m_nonlinear["adj_r2"])
    assert np.isfinite(m_linear["adj_r2"])


def test_saved_production_artifacts_exist_and_predict():
    full_path = PROJECT_ROOT / "models" / "best_full_pipeline.joblib"
    rated_path = PROJECT_ROOT / "models" / "best_rated_pipeline.joblib"
    cold_path = PROJECT_ROOT / "models" / "best_coldstart_pipeline.joblib"
    if not (full_path.exists() and rated_path.exists() and cold_path.exists()):
        pytest.skip("Saved model artifacts not yet generated.")

    sample = pd.DataFrame([
        {
            "Restaurant Name": "Unseen Cafe",
            "Country Code": 1,
            "City": "New Delhi",
            "Locality": "Hauz Khas Village",
            "Address": "Shop 5, Hauz Khas Village, New Delhi",
            "Longitude": 77.194,
            "Latitude": 28.553,
            "Cuisines": "Cafe, Continental",
            "Average Cost for two": 900,
            "Currency": "Indian Rupees(Rs.)",
            "Has Table booking": "No",
            "Has Online delivery": "Yes",
            "Is delivering now": "No",
            "Price range": 2,
            "Votes": 140,
        },
        {
            "Restaurant Name": "Unseen Unrated Spot",
            "Country Code": 1,
            "City": "Noida",
            "Locality": "Sector 18",
            "Address": "Sector 18 Market",
            "Longitude": 0.0,
            "Latitude": 0.0,
            "Cuisines": np.nan,
            "Average Cost for two": 0,
            "Currency": "Indian Rupees(Rs.)",
            "Has Table booking": "No",
            "Has Online delivery": "No",
            "Is delivering now": "No",
            "Price range": 1,
            "Votes": 1,
        },
    ])

    p_full = load_pipeline(full_path).predict(sample)
    p_rated = load_pipeline(rated_path).predict(sample)
    p_cold = load_pipeline(cold_path).predict(sample.drop(columns=["Votes"]))

    assert np.all(np.isfinite(p_full)) and np.all((p_full >= 0.0) & (p_full <= 4.9))
    assert np.all(np.isfinite(p_rated)) and np.all((p_rated >= 1.8) & (p_rated <= 4.9))
    assert np.all(np.isfinite(p_cold)) and np.all((p_cold >= 1.8) & (p_cold <= 4.9))
    # Unrated spot (Votes=1) should be predicted near 0.0 by full hurdle model
    assert p_full[1] < 0.5
