"""Automated test suite covering data loading, cleaning, leakage protection,
train/test isolation, Country+City grouping, currency-independent fallback,
reproducibility, model serialization, and inference validation."""

from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.inference import (
    ARTIFACT_SCHEMA_VERSION,
    FEATURE_SCHEMA_VERSION,
    RestaurantRatingPipeline,
    collect_environment_metadata,
    load_pipeline,
    validate_inference_dataframe,
    compute_feature_schema_fingerprint,
)
from src.models import (
    HAS_TENSORFLOW,
    HAS_TORCH,
    KerasTabularRegressor,
    PyTorchTabularRegressor,
    bootstrap_metric_ci,
    build_model_zoo,
    compute_regression_metrics,
    get_available_frameworks,
)
from src.preprocessing import (
    EXPECTED_RAW_COLUMNS,
    LEAKAGE_COLUMNS,
    RestaurantFeatureEngineer,
    clean_raw_dataset,
    load_raw_dataset,
)
from src.train_evaluate import (
    create_stratified_splits,
    run_chain_group_sensitivity,
    run_group_cv_by_brand,
)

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
        feature_engineer=fe, model=mdl, model_name="Ridge", clip_min=0.0, clip_max=4.9,
        metadata={
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_schema_fingerprint": compute_feature_schema_fingerprint(fe.feature_names_out_),
            "environment": collect_environment_metadata(mdl),
        },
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

    # Verify deployment retraining & compatibility metadata
    full_pipe = load_pipeline(full_path)
    assert full_pipe.compatibility_report()["compatible"] is True
    assert full_pipe.metadata.get("fitted_on") == "train+val"
    assert full_pipe.metadata.get("artifact_schema_version") == ARTIFACT_SCHEMA_VERSION
    assert full_pipe.metadata.get("environment", {}).get("packages")


def test_optional_ml_frameworks_graceful_fallback(monkeypatch):
    import src.models as models_mod

    avail = get_available_frameworks()
    assert avail["scikit-learn"] is True

    # Core zoo without optional packages must always build cleanly
    core_zoo = build_model_zoo(
        include_xgb=False,
        include_lgbm=False,
        include_torch=False,
        include_keras=False,
        include_hurdle=False,
    )
    assert "Ridge Regression (CV)" in core_zoo
    assert "HistGradientBoosting" in core_zoo
    assert "PyTorch Residual MLP" not in core_zoo

    # Explicitly requesting an unavailable framework must fail with a clear ImportError
    monkeypatch.setattr(models_mod, "HAS_TORCH", False)
    with pytest.raises(ImportError, match="torch"):
        build_model_zoo(include_xgb=False, include_lgbm=False, include_torch=True, include_keras=False, include_hurdle=False)
    with pytest.raises(ImportError, match="PyTorch"):
        PyTorchTabularRegressor().fit(np.zeros((10, 3)), np.zeros(10))


def test_group_bootstrap_confidence_intervals():
    rng = np.random.default_rng(7)
    groups = np.repeat([f"Brand_{i}" for i in range(15)], 6)
    y_true = rng.uniform(2.5, 4.5, size=len(groups))
    y_pred = y_true + rng.normal(0, 0.25, size=len(groups))

    row_cis = bootstrap_metric_ci(y_true, y_pred, n_boot=200, seed=42)
    grp_cis = bootstrap_metric_ci(y_true, y_pred, n_boot=200, seed=42, groups=groups)

    for cis in (row_cis, grp_cis):
        assert cis["rmse_ci95"][0] < cis["rmse_ci95"][1]
        assert cis["mae_ci95"][0] < cis["mae_ci95"][1]
        assert cis["r2_ci95"][0] < cis["r2_ci95"][1]


def test_pytorch_reproducibility_with_deterministic_dataloader():
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed in lightweight CI environment.")
    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(60, 8)).astype(np.float32)
    y_tr = (2.5 + 0.5 * X_tr[:, 0] - 0.3 * X_tr[:, 1]).astype(np.float32)
    X_val = rng.normal(size=(20, 8)).astype(np.float32)
    y_val = (2.5 + 0.5 * X_val[:, 0] - 0.3 * X_val[:, 1]).astype(np.float32)

    m1 = PyTorchTabularRegressor(hidden_dim=32, max_epochs=8, patience=5, random_state=42).fit(
        X_tr, y_tr, eval_set=(X_val, y_val)
    )
    m2 = PyTorchTabularRegressor(hidden_dim=32, max_epochs=8, patience=5, random_state=42).fit(
        X_tr, y_tr, eval_set=(X_val, y_val)
    )
    assert m1.reproducibility_info_["dataloader_generator_seeded"] is True
    assert np.allclose(m1.predict(X_val), m2.predict(X_val), atol=1e-6)


def test_keras_reproducibility_if_installed(tmp_path: Path, monkeypatch):
    if not HAS_TENSORFLOW:
        pytest.skip("TensorFlow/Keras not installed.")
    monkeypatch.setenv("KERAS_HOME", str(tmp_path / "keras_home"))
    rng = np.random.default_rng(99)
    X_tr = rng.normal(size=(50, 6)).astype(np.float32)
    y_tr = (3.0 + 0.4 * X_tr[:, 0]).astype(np.float32)
    X_val = rng.normal(size=(15, 6)).astype(np.float32)
    y_val = (3.0 + 0.4 * X_val[:, 0]).astype(np.float32)

    k1 = KerasTabularRegressor(hidden_units=(16, 8), max_epochs=5, patience=4, random_state=42).fit(
        X_tr, y_tr, eval_set=(X_val, y_val)
    )
    k2 = KerasTabularRegressor(hidden_units=(16, 8), max_epochs=5, patience=4, random_state=42).fit(
        X_tr, y_tr, eval_set=(X_val, y_val)
    )
    assert k1.reproducibility_info_["keras_random_seed_set"] is True
    assert np.allclose(k1.predict(X_val), k2.predict(X_val), atol=1e-5)


def test_inference_strict_validation_and_unfamiliar_warnings(tmp_path: Path):
    df = _make_synthetic_df(35)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])
    mdl = Ridge(alpha=1.0).fit(X_tr, clean_df["Aggregate rating"])
    pipe = RestaurantRatingPipeline(
        feature_engineer=fe,
        model=mdl,
        model_name="Ridge",
        metadata={
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "environment": collect_environment_metadata(mdl),
        },
    )

    valid_row = pd.DataFrame([{
        "Country Code": 1,
        "City": "New Delhi",
        "Longitude": 77.2,
        "Latitude": 28.6,
        "Cuisines": "Italian",
        "Average Cost for two": 500,
        "Currency": "Indian Rupees(Rs.)",
        "Has Table booking": "No",
        "Has Online delivery": "Yes",
        "Is delivering now": "No",
        "Price range": 2,
        "Votes": 10,
    }])

    # Duplicate columns rejected
    dup_df = pd.concat([valid_row, valid_row[["City"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate column"):
        validate_inference_dataframe(dup_df, require_votes=True)

    # Geographic bounds
    bad_lat = valid_row.copy()
    bad_lat["Latitude"] = 95.0
    with pytest.raises(ValueError, match="Latitude"):
        validate_inference_dataframe(bad_lat, require_votes=True)

    bad_lon = valid_row.copy()
    bad_lon["Longitude"] = -185.0
    with pytest.raises(ValueError, match="Longitude"):
        validate_inference_dataframe(bad_lon, require_votes=True)

    # Non-negative integer checks for Country Code and Votes
    frac_cc = valid_row.copy()
    frac_cc["Country Code"] = 1.5
    with pytest.raises(ValueError, match="integer"):
        validate_inference_dataframe(frac_cc, require_votes=True)

    frac_votes = valid_row.copy()
    frac_votes["Votes"] = 12.5
    with pytest.raises(ValueError, match="integer"):
        validate_inference_dataframe(frac_votes, require_votes=True)

    bool_votes = valid_row.copy()
    bool_votes["Votes"] = True
    with pytest.raises(ValueError, match="boolean"):
        validate_inference_dataframe(bool_votes, require_votes=True)

    # Negative cost rejected
    neg_cost = valid_row.copy()
    neg_cost["Average Cost for two"] = -100
    with pytest.raises(ValueError, match="negative"):
        validate_inference_dataframe(neg_cost, require_votes=True)

    # Unfamiliar currency, city, and cuisine trigger clear UserWarnings without failing prediction
    unfamiliar = valid_row.copy()
    unfamiliar["Country Code"] = 999
    unfamiliar["City"] = "Atlantis"
    unfamiliar["Currency"] = "Atlantian Gold"
    unfamiliar["Cuisines"] = "Martian Fusion"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preds = pipe.predict(unfamiliar)
    messages = " | ".join(str(w.message) for w in caught)
    assert "Unfamiliar Currency" in messages
    assert "Unfamiliar (Country Code, City)" in messages
    assert "Unfamiliar cuisine" in messages
    assert np.isfinite(preds).all()


def test_artifact_compatibility_metadata_and_strict_checks(tmp_path: Path):
    df = _make_synthetic_df(35)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])
    mdl = Ridge(alpha=1.0).fit(X_tr, clean_df["Aggregate rating"])

    # Good artifact passes strict compatibility check
    good_pipe = RestaurantRatingPipeline(
        feature_engineer=fe,
        model=mdl,
        model_name="Ridge",
        metadata={
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_schema_fingerprint": compute_feature_schema_fingerprint(fe.feature_names_out_),
            "environment": collect_environment_metadata(mdl),
        },
    )
    good_path = tmp_path / "good.joblib"
    joblib.dump(good_pipe, good_path)
    loaded = load_pipeline(good_path, strict_compatibility=True)
    assert loaded.compatibility_report()["compatible"] is True

    # Mismatched major library version triggers critical mismatch under strict mode
    bad_env = collect_environment_metadata(mdl)
    bad_env["packages"]["scikit-learn"] = "99.0.0"
    bad_pipe = RestaurantRatingPipeline(
        feature_engineer=fe,
        model=mdl,
        model_name="Ridge",
        metadata={
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_schema_fingerprint": compute_feature_schema_fingerprint(fe.feature_names_out_),
            "environment": bad_env,
        },
    )
    bad_path = tmp_path / "bad_sklearn.joblib"
    joblib.dump(bad_pipe, bad_path)
    with pytest.raises(RuntimeError, match="strict compatibility"):
        load_pipeline(bad_path, strict_compatibility=True)


def test_group_cv_and_repeated_brand_sensitivity():
    df = _make_synthetic_df(120)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    grp_cv = run_group_cv_by_brand(clean_df, include_votes=True, n_splits=5)
    assert not grp_cv.empty
    assert {"group_cv_rmse_mean", "group_cv_r2_mean"}.issubset(grp_cv.columns)
    assert np.isfinite(grp_cv["group_cv_rmse_mean"]).all()

    rep_sens = run_chain_group_sensitivity(clean_df, n_splits=3, random_state=42)
    assert rep_sens["n_splits"] == 3
    assert np.isfinite(rep_sens["group_rated_rmse_mean"])
    assert np.isfinite(rep_sens["group_rated_rmse_std"])
