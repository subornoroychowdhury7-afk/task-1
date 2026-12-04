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
    run_group_cv_by_brand,
    run_repeated_group_kfold_cv,
    run_geographic_holdout_cv,
    run_chain_group_sensitivity,
    compute_residual_diagnostics,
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
    assert {
        "repeated_group_oof_rows_mean",
        "repeated_group_oof_rmse_mean",
        "repeated_group_oof_rmse_std",
        "repeated_group_oof_mae_mean",
        "repeated_group_oof_r2_mean",
    }.issubset(cv_result.columns)
    assert np.allclose(cv_result["repeated_group_oof_rows_mean"], len(clean_df))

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

    # PSI status must distinguish a successful calculation from a threshold breach.
    assert report_drifted["numeric_inputs"]["Votes"]["psi_status"] == "drift"
    assert report_drifted["categorical_inputs"]["City"]["psi_status"] == "drift"
    assert report_drifted["predictions"]["psi_status"] == "drift"

    stable_report = monitor_inference_batch(
        test_df, preds, latency_ms=10.0, baseline=baseline, psi_alert_threshold=1e9
    )
    assert stable_report["numeric_inputs"]["Votes"]["psi_status"] == "ok"
    assert stable_report["categorical_inputs"]["City"]["psi_status"] == "ok"
    assert stable_report["predictions"]["psi_status"] == "ok"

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



def test_monitoring_500_row_reference_and_controlled_shift():
    """Exercise PSI on a non-small 500-row batch and a deterministic shifted batch."""
    from src.monitoring import build_reference_profile, monitor_inference_batch

    clean_df, _ = clean_raw_dataset(_make_synthetic_df(500), drop_qa_rows=False)
    preds = clean_df["Aggregate rating"].to_numpy(dtype=float)
    baseline = build_reference_profile(clean_df, preds)

    stable = monitor_inference_batch(
        clean_df, preds, latency_ms=25.0, baseline=baseline, min_batch_size=20
    )
    assert stable["batch_size"] == 500
    assert stable["small_batch_warning"] is False
    assert stable["numeric_inputs"]["Votes"]["psi_status"] == "ok"
    assert stable["categorical_inputs"]["City"]["psi_status"] == "ok"
    assert stable["predictions"]["psi_status"] == "ok"

    shifted = clean_df.copy()
    shifted["Votes"] = shifted["Votes"] * 10
    shifted["City"] = "ControlledShiftCity"
    shifted_preds = np.clip(preds + 0.5, 1.8, 4.9)
    drift = monitor_inference_batch(
        shifted, shifted_preds, latency_ms=25.0, baseline=baseline, min_batch_size=20
    )
    assert drift["batch_size"] == 500
    assert drift["small_batch_warning"] is False
    assert drift["numeric_inputs"]["Votes"]["psi_status"] == "drift"
    assert drift["categorical_inputs"]["City"]["psi_status"] == "drift"
    assert drift["predictions"]["psi_status"] == "drift"



def test_demo_batch_generator_writes_inference_only_csvs(tmp_path: Path):
    """Verify the evaluator demo generator creates schema-safe stable and shifted CSVs."""
    from scripts.create_demo_batches import create_demo_batches

    stable_path, shifted_path = create_demo_batches(
        csv_path=PROJECT_ROOT / "Dataset .csv",
        output_dir=tmp_path,
        rows=30,
        random_state=7,
    )
    stable = pd.read_csv(stable_path)
    shifted = pd.read_csv(shifted_path)

    assert len(stable) == len(shifted) == 30
    assert "Aggregate rating" not in stable.columns
    assert "Rating text" not in stable.columns
    assert "Rating color" not in stable.columns
    assert (shifted["City"] == "Synthetic Drift City").all()
    assert np.array_equal(shifted["Votes"].to_numpy(), stable["Votes"].to_numpy() * 10)

def test_geographic_cv_reports_pooled_out_of_fold_metrics(monkeypatch):
    """Ensure geographic CV reports pooled OOF metrics alongside macro fold summaries."""
    from sklearn.dummy import DummyRegressor
    from src import train_evaluate

    monkeypatch.setattr(
        train_evaluate,
        "_build_cv_candidates",
        lambda random_state=42: {"Dummy": DummyRegressor(strategy="mean")},
    )
    clean_df, _ = clean_raw_dataset(_make_synthetic_df(120), drop_qa_rows=False)
    summary, folds = train_evaluate.run_geographic_holdout_cv(
        clean_df, n_splits=3, random_state=42, return_fold_details=True
    )

    assert len(summary) == 1
    assert summary.loc[0, "model"] == "Dummy"
    assert summary.loc[0, "geo_oof_rows"] == len(clean_df)
    expected_cities = clean_df[["Country Code", "City"]].drop_duplicates().shape[0]
    assert summary.loc[0, "geo_oof_cities"] == expected_cities
    assert np.isfinite(summary.loc[0, "geo_oof_rmse"])
    assert np.isfinite(summary.loc[0, "geo_oof_mae"])
    assert np.isfinite(summary.loc[0, "geo_oof_r2"])
    assert len(folds) == 3



def test_categorical_psi_pools_sparse_reference_tail():
    """Rare/unseen category sampling noise is pooled, while material tail growth remains detectable."""
    from src.monitoring import _compute_categorical_psi

    expected = {"Metro": 0.60, "Suburb": 0.30, **{f"SmallCity{i}": 0.001 for i in range(100)}}
    stable_sample = {"Metro": 0.604, "Suburb": 0.298, **{f"SampledTail{i}": 0.00098 for i in range(100)}}
    stable_psi, stable_status = _compute_categorical_psi(expected, stable_sample)
    assert stable_status == "ok"
    assert stable_psi is not None and stable_psi < 0.2

    shifted_psi, shifted_status = _compute_categorical_psi(expected, {"Synthetic Drift City": 1.0})
    assert shifted_status == "drift"
    assert shifted_psi is not None and shifted_psi >= 0.2


def test_categorical_psi_still_flags_constant_reference_shift():
    """Pooling must not hide a categorical feature whose reference has only one category."""
    from src.monitoring import _compute_categorical_psi

    psi, status = _compute_categorical_psi({"OnlyCity": 1.0}, {"NewCity": 1.0})
    assert psi is None
    assert status == "constant_reference_shifted"


def test_monitoring_categorical_missingness_not_stringified():
    """Missing values (None/NaN/pd.NA/empty) must count toward missing_rate and never become 'nan' categories."""
    df_ref = _make_synthetic_df(40)
    clean_ref, _ = clean_raw_dataset(df_ref, drop_qa_rows=False)
    baseline = build_reference_profile(clean_ref, np.full(len(clean_ref), 3.8))
    assert baseline["categorical_inputs"]["City"]["missing_rate"] == 0.0

    # Inject true missingness (None, np.nan, empty string) into categorical columns (including numeric Country Code)
    batch = clean_ref.iloc[:20].copy()
    batch["City"] = batch["City"].astype(object)
    batch.loc[:9, "City"] = [None, np.nan, pd.NA, "", "   ", None, np.nan, "", None, np.nan]
    batch["Country Code"] = batch["Country Code"].astype(object)
    batch.loc[:5, "Country Code"] = np.nan

    rep = monitor_inference_batch(batch, np.full(len(batch), 3.8), latency_ms=5.0, baseline=baseline)
    city_summary = rep["categorical_inputs"]["City"]
    assert abs(city_summary["missing_rate"] - 0.5) < 1e-9
    assert not any(str(c).lower() in ("nan", "none", "<na>") for c in city_summary["categories"])
    assert any("Missingness spike on 'City'" in a for a in rep["drift_alerts"])

    cc_summary = rep["categorical_inputs"]["Country Code"]
    assert abs(cc_summary["missing_rate"] - 0.3) < 1e-9
    assert all("." not in str(c) for c in cc_summary["categories"])

    # 100% missing column in batch must still be recorded and alert explicitly
    all_missing = clean_ref.iloc[:20].copy()
    all_missing["Currency"] = np.nan
    rep_all_missing = monitor_inference_batch(all_missing, np.full(len(all_missing), 3.8), latency_ms=5.0, baseline=baseline)
    assert rep_all_missing["categorical_inputs"]["Currency"]["missing_rate"] == 1.0
    assert rep_all_missing["categorical_inputs"]["Currency"]["n_categories"] == 0
    assert any("Missingness spike on 'Currency'" in a for a in rep_all_missing["drift_alerts"])
    assert any("empty_input" in a for a in rep_all_missing["drift_alerts"])


def test_python_patch_difference_no_warning_in_warn_mode(tmp_path: Path):
    """Same major.minor Python patch mismatch must not emit noisy UserWarnings in warn mode, but still fail strict mode."""
    df = _make_synthetic_df(35)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    fe = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2, include_votes=True)
    X_tr = fe.fit_transform(clean_df, clean_df["Aggregate rating"])
    mdl = Ridge(alpha=1.0).fit(X_tr, clean_df["Aggregate rating"])

    env_meta = collect_environment_metadata(mdl)
    env_meta["python_full"] = f"{env_meta['python_version']}.999"
    pipe = RestaurantRatingPipeline(
        feature_engineer=fe,
        model=mdl,
        model_name="Ridge",
        metadata={
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_schema_fingerprint": compute_feature_schema_fingerprint(fe.feature_names_out_),
            "environment": env_meta,
        },
    )
    path = tmp_path / "patch_diff.joblib"
    joblib.dump(pipe, path)
    manifest = {"artifacts": {"patch_diff.joblib": {"sha256": compute_file_sha256(path)}}}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_pipeline(path, manifest_path=manifest_path, require_trusted_manifest=True, compatibility_policy="warn")
    assert len(caught) == 0
    compat = loaded.compatibility_report()
    assert compat["compatible"] is True
    assert compat["warnings"] == []
    assert len(compat["info_notices"]) == 1
    assert "Python patch version difference" in compat["info_notices"][0]

    with pytest.raises(RuntimeError, match="strict compatibility"):
        load_pipeline(path, manifest_path=manifest_path, require_trusted_manifest=True, strict_compatibility=True)


def test_saved_artifacts_independent_holdout_evaluation():
    """Independently verify all 3 saved production artifacts on the disjoint held-out 15% test split."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from src.train_evaluate import create_stratified_splits

    raw = load_raw_dataset(DATASET_PATH)
    clean, _ = clean_raw_dataset(raw, drop_qa_rows=True)
    _, _, df_test_a = create_stratified_splits(clean, random_state=42)
    df_test_b = df_test_a[df_test_a["Aggregate rating"] > 0].reset_index(drop=True)

    checks = [
        ("best_rated_pipeline.joblib", df_test_b, False, 1.8, 4.9, 0.34, 0.25, 0.65),
        ("best_coldstart_pipeline.joblib", df_test_b, True, 1.8, 4.9, 0.38, 0.29, 0.55),
        ("best_full_pipeline.joblib", df_test_a, False, 0.0, 4.9, 0.30, 0.20, 0.96),
    ]
    for fname, df_eval, drop_votes, min_b, max_b, max_rmse, max_mae, min_r2 in checks:
        pipe = load_pipeline(PROJECT_ROOT / "models" / fname, manifest_path=PROJECT_ROOT / "models" / "manifest.json", require_trusted_manifest=True)
        inp = df_eval.drop(columns=["Votes"]) if drop_votes else df_eval
        preds = pipe.predict(inp)
        y_true = df_eval["Aggregate rating"].to_numpy(dtype=float)
        rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
        mae = float(mean_absolute_error(y_true, preds))
        r2 = float(r2_score(y_true, preds))
        assert np.all(np.isfinite(preds))
        assert float(np.min(preds)) >= min_b - 1e-9
        assert float(np.max(preds)) <= max_b + 1e-9
        assert rmse <= max_rmse, f"{fname} RMSE {rmse:.4f} > {max_rmse}"
        assert mae <= max_mae, f"{fname} MAE {mae:.4f} > {max_mae}"
        assert r2 >= min_r2, f"{fname} R2 {r2:.4f} < {min_r2}"


def test_brand_group_cv_reports_pooled_oof_metrics(monkeypatch):
    """Pooled OOF metrics must cover every row once, independently of fold sizes."""
    from sklearn.dummy import DummyRegressor
    import src.train_evaluate as training

    df = _make_synthetic_df(100)
    clean_df, _ = clean_raw_dataset(df, drop_qa_rows=False)
    monkeypatch.setattr(
        training, "_build_cv_candidates",
        lambda random_state=42: {"Dummy": DummyRegressor(strategy="mean")},
    )

    result = run_group_cv_by_brand(clean_df, n_splits=5, random_state=17)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["group_oof_rows"] == len(clean_df)
    assert row["group_oof_groups"] == normalize_restaurant_name(clean_df["Restaurant Name"]).nunique()
    assert np.isfinite(row["group_oof_rmse"])
    assert np.isfinite(row["group_oof_mae"])
    assert np.isfinite(row["group_oof_r2"])



def test_residual_diagnostics_cover_all_rows_and_business_slices():
    """Residual diagnostics should be finite, auditable, and descriptive only."""
    df = _make_synthetic_df(80)
    y_true = df["Aggregate rating"].to_numpy(dtype=float)
    y_pred = np.clip(y_true + np.linspace(-0.2, 0.2, len(y_true)), 1.8, 4.9)

    report = compute_residual_diagnostics(df, y_true, y_pred, "Track B — Rated quality")

    assert not report.empty
    assert set(report["track"]) == {"Track B — Rated quality"}
    overall = report.loc[report["slice"] == "All test rows"].iloc[0]
    assert overall["count"] == len(df)
    assert np.isfinite(overall[["bias_pred_minus_actual", "rmse", "mae",
                                "median_absolute_error", "p90_absolute_error",
                                "within_0_25_pct", "within_0_50_pct"]].to_numpy(dtype=float)).all()
    assert {"India (Country Code 1)", "International (Country Code != 1)"}.issubset(
        set(report["slice"])
    )
    assert any(label.startswith("Price range ") for label in report["slice"])
    assert np.isclose(report.loc[report["slice"] == "All test rows", "within_0_50_pct"].iloc[0], 100.0)


def test_residual_diagnostics_reject_misaligned_or_nonfinite_inputs():
    df = _make_synthetic_df(20)
    y_true = df["Aggregate rating"].to_numpy(dtype=float)
    y_pred = y_true.copy()

    with pytest.raises(ValueError, match="identical row counts"):
        compute_residual_diagnostics(df.iloc[:-1], y_true, y_pred, "test")

    y_pred[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_residual_diagnostics(df, y_true, y_pred, "test")
