"""Tests for new functionality added after audit."""

from __future__ import annotations

from pathlib import Path
import json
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
    compute_feature_schema_fingerprint,
    compute_file_sha256,
    verify_artifact_checksum,
)
from src.monitoring import build_reference_profile, monitor_inference_batch
from src.models import compute_regression_metrics
from src.preprocessing import (
    RestaurantFeatureEngineer,
    clean_raw_dataset,
    load_raw_dataset,
    normalize_restaurant_name,
    validate_raw_training_dataframe,
)
from src.train_evaluate import (
    run_repeated_group_kfold_cv,
    run_geographic_holdout_cv,
    run_chain_group_sensitivity,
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


def test_repeated_group_kfold_cv_different_splits():
    """Verify that repeated GroupKFold produces genuinely different group partitions across repeats."""
    from sklearn.model_selection import GroupKFold
    from src.train_evaluate import run_repeated_group_kfold_cv
    from src.preprocessing import normalize_restaurant_name

    df = _make_synthetic_df(120)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    groups = normalize_restaurant_name(clean_df["Restaurant Name"])

    # Verify GroupKFold(shuffle=True) actually produces different partitions across repeats
    gkf_r0 = list(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(clean_df, groups=groups))
    gkf_r1 = list(GroupKFold(n_splits=5, shuffle=True, random_state=43).split(clean_df, groups=groups))
    test_sets_r0 = {frozenset(te.tolist()) for _, te in gkf_r0}
    test_sets_r1 = {frozenset(te.tolist()) for _, te in gkf_r1}
    assert test_sets_r0 != test_sets_r1, "Repeated GroupKFold repeats must produce distinct group partitions"

    cv_result, fold_details = run_repeated_group_kfold_cv(
        clean_df, include_votes=True, n_splits=5, n_repeats=3, return_fold_details=True
    )

    assert not cv_result.empty
    assert {
        "repeated_group_cv_rmse_mean",
        "fold_dispersion_rmse_std",
        "repeat_level_rmse_mean",
        "repeat_level_rmse_std",
        "repeated_group_cv_r2_mean",
    }.issubset(cv_result.columns)
    assert {
        "repeat",
        "fold",
        "model",
        "n_train_rows",
        "n_test_rows",
        "n_test_groups",
        "test_rated_fraction",
        "test_unrated_fraction",
    }.issubset(fold_details.columns)

    cv_result2 = run_repeated_group_kfold_cv(clean_df, include_votes=True, n_splits=5, n_repeats=3)
    pd.testing.assert_frame_equal(cv_result.round(6), cv_result2.round(6))

    assert groups.nunique() <= clean_df["Restaurant Name"].nunique()


def test_validate_raw_training_dataframe_malformed_inputs():
    """Test that validate_raw_training_dataframe rejects malformed inputs."""
    from src.preprocessing import validate_raw_training_dataframe, load_raw_dataset
    
    df = load_raw_dataset(DATASET_PATH)
    
    # Test malformed cost strings - create DataFrame with object dtype column
    bad_cost = df.copy()
    bad_cost["Average Cost for two"] = bad_cost["Average Cost for two"].astype(object)
    bad_cost.loc[0, "Average Cost for two"] = "not_a_number"
    with pytest.raises(ValueError, match="non-numeric"):
        validate_raw_training_dataframe(bad_cost, require_target=True)
    
    # Test infinite cost
    inf_cost = df.copy()
    inf_cost["Average Cost for two"] = inf_cost["Average Cost for two"].astype(float)
    inf_cost.loc[0, "Average Cost for two"] = float("inf")
    with pytest.raises(ValueError, match="infinite"):
        validate_raw_training_dataframe(inf_cost, require_target=True)
    
    # Test rating out of bounds (> 4.9)
    bad_rating = df.copy()
    bad_rating.loc[0, "Aggregate rating"] = 5.0
    with pytest.raises(ValueError, match="4.9"):
        validate_raw_training_dataframe(bad_rating, require_target=True)
    
    # Test negative rating
    neg_rating = df.copy()
    neg_rating.loc[0, "Aggregate rating"] = -0.5
    with pytest.raises(ValueError, match="0.0"):
        validate_raw_training_dataframe(neg_rating, require_target=True)


def test_manifest_verification_and_tampering(tmp_path: Path):
    """Test SHA-256 manifest verification and tampering detection."""
    from src.inference import load_pipeline, compute_file_sha256, verify_artifact_checksum
    from src.preprocessing import RestaurantFeatureEngineer
    from sklearn.linear_model import Ridge
    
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
    
    manifest = {
        "created_utc": "2024-01-01T00:00:00Z",
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "artifacts": {
            "test_pipe.joblib": {"sha256": compute_file_sha256(artifact_path)},
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    
    loaded = load_pipeline(artifact_path, manifest_path=manifest_path, require_trusted_manifest=True)
    assert loaded is not None
    
    artifact_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_pipeline(artifact_path, manifest_path=manifest_path, require_trusted_manifest=True)
    
    # Missing manifest entry - artifact name not in manifest
    artifact_path2 = tmp_path / "test_pipe2.joblib"
    joblib.dump(pipe, artifact_path2)
    manifest2 = {"artifacts": {"test_pipe.joblib": {"sha256": compute_file_sha256(artifact_path)}}}
    manifest_path2 = tmp_path / "manifest2.json"
    manifest_path2.write_text(json.dumps(manifest2))
    with pytest.raises(RuntimeError, match="Trusted checksum verification required"):
        load_pipeline(artifact_path2, manifest_path=manifest_path2, require_trusted_manifest=True)


def test_monitoring_drift_detection():
    """Test that monitoring detects drift in numeric and categorical features."""
    from src.monitoring import build_reference_profile, monitor_inference_batch
    from src.preprocessing import RestaurantFeatureEngineer
    from sklearn.linear_model import Ridge
    
    df = _make_synthetic_df(100)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    train_df = clean_df.iloc[:80].reset_index(drop=True)
    test_df = clean_df.iloc[80:].reset_index(drop=True)
    
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(train_df, train_df["Aggregate rating"])
    mdl = Ridge(alpha=1.0).fit(X_tr, train_df["Aggregate rating"])
    
    X_te = fe.transform(test_df)
    preds = mdl.predict(X_te)
    
    baseline = build_reference_profile(train_df, preds, df_heldout=test_df, preds_heldout=preds)

    report = monitor_inference_batch(test_df, preds, latency_ms=10.0, baseline=baseline)
    assert "drift_alerts" in report

    drifted = test_df.copy()
    drifted["Votes"] = drifted["Votes"] * 10
    drifted["City"] = "NewCity"

    preds_drifted = mdl.predict(fe.transform(clean_raw_dataset(drifted, drop_qa_rows=False)[0]))
    report_drifted = monitor_inference_batch(drifted, preds_drifted, latency_ms=10.0, baseline=baseline)

    assert len(report_drifted["drift_alerts"]) > 0
    assert any("Categorical PSI drift on 'City'" in a for a in report_drifted["drift_alerts"])
    assert any("psi" in a.lower() for a in report_drifted["drift_alerts"])

    # Constant reference distribution that shifts must NOT silently report PSI=0.0
    const_df = train_df.copy()
    const_df["Votes"] = 10
    const_df["City"] = "OnlyCity"
    const_baseline = build_reference_profile(const_df, np.full(len(const_df), 3.5))
    shifted_df = test_df.copy()
    shifted_df["Votes"] = 25
    shifted_df["City"] = "DifferentCity"
    const_report = monitor_inference_batch(shifted_df, np.full(len(shifted_df), 4.0), latency_ms=5.0, baseline=const_baseline)
    assert const_report["numeric_inputs"]["Votes"]["psi"] is None
    assert const_report["numeric_inputs"]["Votes"]["psi_status"] == "constant_reference_shifted"
    assert const_report["categorical_inputs"]["City"]["psi"] is None
    assert const_report["categorical_inputs"]["City"]["psi_status"] == "constant_reference_shifted"
    assert any("constant_reference_shifted" in a for a in const_report["drift_alerts"])


def test_clean_raw_dataset_normalizes_numeric_strings():
    """Verify numeric strings validated by validate_raw_training_dataframe are coerced to numeric dtypes."""
    df = _make_synthetic_df(10)
    df["Aggregate rating"] = df["Aggregate rating"].astype(str)
    df["Price range"] = df["Price range"].astype(str)
    df["Votes"] = df["Votes"].astype(str)
    validate_raw_training_dataframe(df, require_target=True)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    assert pd.api.types.is_float_dtype(clean_df["Aggregate rating"])
    assert pd.api.types.is_integer_dtype(clean_df["Price range"])
    assert pd.api.types.is_integer_dtype(clean_df["Votes"])


def test_track_c_grouped_cv():
    """Test that Track C (no Votes) grouped CV runs correctly."""
    from src.train_evaluate import run_repeated_group_kfold_cv
    from src.preprocessing import RestaurantFeatureEngineer
    from sklearn.linear_model import Ridge
    
    df = _make_synthetic_df(120)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    rated_df = clean_df[clean_df["Aggregate rating"] > 0].reset_index(drop=True)
    
    cv_result = run_repeated_group_kfold_cv(rated_df, include_votes=False, n_splits=3, n_repeats=2)
    
    assert not cv_result.empty
    assert {"repeated_group_cv_rmse_mean", "repeated_group_cv_r2_mean"}.issubset(cv_result.columns)
    assert np.isfinite(cv_result["repeated_group_cv_rmse_mean"]).all()


def test_geographic_holdout_cv():
    """Test geographic holdout CV (unseen cities)."""
    from src.train_evaluate import run_geographic_holdout_cv
    
    df = _make_synthetic_df(120)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    rated_df = clean_df[clean_df["Aggregate rating"] > 0].reset_index(drop=True)
    
    cv_result = run_geographic_holdout_cv(rated_df, include_votes=True, n_splits=3)
    
    assert not cv_result.empty
    assert {"geo_cv_rmse_mean", "geo_cv_r2_mean"}.issubset(cv_result.columns)
    assert np.isfinite(cv_result["geo_cv_rmse_mean"]).all()


def test_normalize_restaurant_name_unicode():
    """Test that normalize_restaurant_name handles ASCII punctuation and Unicode scripts safely."""
    from src.preprocessing import normalize_restaurant_name

    series = pd.Series(["Cafe ABC", "CAFE ABC", "Cafe-ABC", "cafe abc"])
    normalized = normalize_restaurant_name(series)
    assert (normalized == "cafe abc").all()

    unicode_series = pd.Series(["カフェ東京", "cafe tokyo", "CAFE TOKYO", "---", np.nan])
    unicode_norm = normalize_restaurant_name(unicode_series)
    assert unicode_norm.iloc[:3].tolist() == ["カフェ東京", "cafe tokyo", "cafe tokyo"]
    assert unicode_norm.iloc[3] != unicode_norm.iloc[4]
    assert unicode_norm.iloc[3].startswith("__unknown_row_")
    assert unicode_norm.iloc[4].startswith("__unknown_row_")


def test_empty_city_currency_normalization():
    """Test that empty City and Currency values are normalized to fallback."""
    from src.preprocessing import clean_raw_dataset
    
    df = _make_synthetic_df(5)
    df.loc[0, "City"] = ""
    df.loc[1, "City"] = np.nan
    df.loc[2, "Currency"] = ""
    df.loc[3, "Currency"] = np.nan
    
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    
    assert (clean_df["City"] != "").all()
    assert (clean_df["Currency"] != "").all()
    assert clean_df.loc[0, "City"] == "Unknown City"
    assert clean_df.loc[1, "City"] == "Unknown City"
    assert clean_df.loc[2, "Currency"] == "Unknown Currency"
    assert clean_df.loc[3, "Currency"] == "Unknown Currency"


def test_strict_compatibility_missing_metadata_fields(tmp_path: Path):
    """Strict mode must reject artifacts missing essential metadata while warn mode allows them."""
    df = _make_synthetic_df(35)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])
    mdl = Ridge(alpha=1.0).fit(X_tr, clean_df["Aggregate rating"])

    env_incomplete = collect_environment_metadata(mdl)
    env_incomplete.pop("model_class", None)
    pipe = RestaurantRatingPipeline(
        feature_engineer=fe,
        model=mdl,
        model_name="Ridge",
        metadata={
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "feature_schema_fingerprint": compute_feature_schema_fingerprint(fe.feature_names_out_),
            "environment": env_incomplete,
        },
    )
    path = tmp_path / "missing_meta.joblib"
    joblib.dump(pipe, path)

    with pytest.raises(RuntimeError, match="strict compatibility"):
        load_pipeline(path, strict_compatibility=True)

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        loaded_warn = load_pipeline(path, compatibility_policy="warn")
        assert loaded_warn.compatibility_report()["compatible"] is False


def test_neural_retrain_uses_full_train_val():
    """Verify neural Train+Val retraining uses 100% of Train+Val rows when use_validation=False."""
    from src.models import HAS_TORCH, PyTorchTabularRegressor
    from src.train_evaluate import retrain_winner_on_train_val

    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")

    df = _make_synthetic_df(60)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    df_train = clean_df.iloc[:40].reset_index(drop=True)
    df_val = clean_df.iloc[40:].reset_index(drop=True)

    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(df_train, df_train["Aggregate rating"])
    X_va = fe.transform(df_val)

    val_model = PyTorchTabularRegressor(hidden_dim=16, max_epochs=3, patience=2, random_state=42)
    val_model.fit(X_tr, df_train["Aggregate rating"], eval_set=(X_va, df_val["Aggregate rating"]))

    retrained_pipe = retrain_winner_on_train_val(
        model_name="PyTorch MLP",
        val_fitted_model=val_model,
        df_train=df_train,
        df_val=df_val,
        include_votes=True,
        clip_min=0.0,
        clip_max=4.9,
        track="track_b_rated",
        frozen_metrics={"val_rmse": 0.5, "test_rmse": 0.5, "test_mae": 0.4, "test_r2": 0.5},
        val_predictions=val_model.predict(X_va),
    )
    assert retrained_pipe.model.reproducibility_info_["n_train_rows"] == len(df_train) + len(df_val)