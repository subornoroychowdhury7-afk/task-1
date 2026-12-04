"""End-to-end training, evaluation, cross-validation, slice analysis, and interpretability pipeline."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, train_test_split

from src.inference import (
    ARTIFACT_SCHEMA_VERSION,
    FEATURE_SCHEMA_VERSION,
    RestaurantRatingPipeline,
    collect_environment_metadata,
    compute_feature_schema_fingerprint,
    compute_file_sha256,
)
from src.monitoring import build_reference_profile
from src.models import (
    HAS_LIGHTGBM,
    HAS_TENSORFLOW,
    HAS_XGBOOST,
    KerasTabularRegressor,
    PyTorchTabularRegressor,
    TwoStageHurdleRegressor,
    bootstrap_metric_ci,
    build_model_zoo,
    compute_regression_metrics,
)
from src.preprocessing import (
    RestaurantFeatureEngineer,
    clean_raw_dataset,
    load_raw_dataset,
    make_stratified_bins,
    validate_raw_training_dataframe,
    _country_city_keys,
    normalize_restaurant_name,
)

warnings.filterwarnings("ignore", message=r".*X does not have valid feature names.*", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*Parameters:.*are not used.*", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LINEAR_MODEL_NAMES = frozenset({"Linear Regression", "Ridge Regression (CV)"})


def _fit_single_model(name: str, model, X_train, y_train, X_val, y_val):
    t0 = time.perf_counter()
    if "XGBoost" in name:
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif "LightGBM" in name:
        from lightgbm import early_stopping as lgb_early_stopping, log_evaluation as lgb_log_evaluation

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb_early_stopping(40, verbose=False), lgb_log_evaluation(0)],
        )
    elif isinstance(model, (PyTorchTabularRegressor, KerasTabularRegressor, TwoStageHurdleRegressor)):
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
    else:
        model.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0
    return model, train_sec


def _predict_clipped(model, X, clip_min: float, clip_max: float) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    preds = np.asarray(model.predict(X), dtype=float)
    preds = np.clip(preds, clip_min, clip_max)
    pred_ms = (time.perf_counter() - t0) * 1000.0
    return preds, pred_ms


def create_stratified_splits(
    df_clean: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create shared 70/15/15 stratified Train/Validation/Test splits before any fitting."""
    n_bins = min(8, max(2, len(df_clean) // 40))
    strata = make_stratified_bins(df_clean["Aggregate rating"], n_rated_bins=n_bins)
    idx_all = np.arange(len(df_clean))
    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.30, stratify=strata, random_state=random_state
    )
    strata_temp = strata.iloc[idx_temp]
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=strata_temp, random_state=random_state
    )
    return (
        df_clean.iloc[idx_train].reset_index(drop=True),
        df_clean.iloc[idx_val].reset_index(drop=True),
        df_clean.iloc[idx_test].reset_index(drop=True),
    )


def run_benchmark_on_splits(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    track_name: str,
    include_votes: bool = True,
    include_keras: bool = True,
    include_hurdle: bool = True,
    clip_min: float = 0.0,
    clip_max: float = 4.9,
    random_state: int = 42,
) -> dict:
    """Fit preprocessing strictly on df_train, train all models, and select winner by val_rmse."""
    y_train = df_train["Aggregate rating"].to_numpy(dtype=float)
    y_val = df_val["Aggregate rating"].to_numpy(dtype=float)
    y_test = df_test["Aggregate rating"].to_numpy(dtype=float)

    fe = RestaurantFeatureEngineer(include_votes=include_votes, random_state=random_state)
    X_train = fe.fit_transform(df_train, y_train)
    X_val = fe.transform(df_val)
    X_test = fe.transform(df_test)

    n_features = X_train.shape[1]
    zoo = build_model_zoo(
        random_state=random_state,
        clip_min=clip_min,
        clip_max=clip_max,
        include_keras=include_keras,
        include_hurdle=include_hurdle,
    )

    results = []
    fitted_models = {}
    predictions = {}

    for name, model in zoo.items():
        fitted, train_sec = _fit_single_model(name, model, X_train, y_train, X_val, y_val)
        pred_train, _ = _predict_clipped(fitted, X_train, clip_min, clip_max)
        pred_val, _ = _predict_clipped(fitted, X_val, clip_min, clip_max)
        pred_test, pred_ms = _predict_clipped(fitted, X_test, clip_min, clip_max)

        is_linear = name in LINEAR_MODEL_NAMES
        m_train = compute_regression_metrics(y_train, pred_train, n_features, include_adj_r2=is_linear)
        m_val = compute_regression_metrics(y_val, pred_val, n_features, include_adj_r2=is_linear)
        m_test = compute_regression_metrics(y_test, pred_test, n_features, include_adj_r2=is_linear)
        cis = bootstrap_metric_ci(y_test, pred_test, n_boot=1000, seed=random_state)
        group_cis = bootstrap_metric_ci(
            y_test,
            pred_test,
            n_boot=1000,
            seed=random_state,
            groups=normalize_restaurant_name(df_test["Restaurant Name"]),
        )
        # City/Country cluster bootstrap for geographic generalization
        cc_city_groups = _country_city_keys(df_test)
        geo_cis = bootstrap_metric_ci(
            y_test,
            pred_test,
            n_boot=1000,
            seed=random_state,
            groups=cc_city_groups,
        )

        row = {
            "track": track_name,
            "model": name,
            "train_mse": m_train["mse"],
            "train_rmse": m_train["rmse"],
            "train_r2": m_train["r2"],
            "val_mse": m_val["mse"],
            "val_rmse": m_val["rmse"],
            "val_r2": m_val["r2"],
            "test_mse": m_test["mse"],
            "test_rmse": m_test["rmse"],
            "test_mae": m_test["mae"],
            "test_medae": m_test["medae"],
            "test_r2": m_test["r2"],
            "test_adj_r2_linear_only": m_test["adj_r2"],
            "rmse_ci95_low": cis["rmse_ci95"][0],
            "rmse_ci95_high": cis["rmse_ci95"][1],
            "mae_ci95_low": cis["mae_ci95"][0],
            "mae_ci95_high": cis["mae_ci95"][1],
            "r2_ci95_low": cis["r2_ci95"][0],
            "r2_ci95_high": cis["r2_ci95"][1],
            "brand_cluster_rmse_ci95_low": group_cis["rmse_ci95"][0],
            "brand_cluster_rmse_ci95_high": group_cis["rmse_ci95"][1],
            "brand_cluster_mae_ci95_low": group_cis["mae_ci95"][0],
            "brand_cluster_mae_ci95_high": group_cis["mae_ci95"][1],
            "brand_cluster_r2_ci95_low": group_cis["r2_ci95"][0],
            "brand_cluster_r2_ci95_high": group_cis["r2_ci95"][1],
            "geo_cluster_rmse_ci95_low": geo_cis["rmse_ci95"][0],
            "geo_cluster_rmse_ci95_high": geo_cis["rmse_ci95"][1],
            "geo_cluster_mae_ci95_low": geo_cis["mae_ci95"][0],
            "geo_cluster_mae_ci95_high": geo_cis["mae_ci95"][1],
            "geo_cluster_r2_ci95_low": geo_cis["r2_ci95"][0],
            "geo_cluster_r2_ci95_high": geo_cis["r2_ci95"][1],
            "train_sec": train_sec,
            "infer_ms": pred_ms,
        }
        if (y_test == 0).any():
            rated_test_mask = y_test > 0
            m_rated_slice = compute_regression_metrics(y_test[rated_test_mask], pred_test[rated_test_mask])
            row["rated_slice_rmse"] = m_rated_slice["rmse"]
            row["rated_slice_mae"] = m_rated_slice["mae"]
            row["rated_slice_r2"] = m_rated_slice["r2"]

        results.append(row)
        fitted_models[name] = fitted
        predictions[name] = {"train": pred_train, "val": pred_val, "test": pred_test}

    results_df = pd.DataFrame(results).sort_values("val_rmse").reset_index(drop=True)
    return {
        "results_df": results_df,
        "fe": fe,
        "df_train": df_train,
        "df_val": df_val,
        "df_test": df_test,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "models": fitted_models,
        "predictions": predictions,
    }


def _build_cv_candidates(random_state: int = 42) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

    candidates = {
        "Ridge Regression (CV)": RidgeCV(alphas=np.logspace(-2, 3, 25)),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=16, min_samples_leaf=5, max_features=0.7, random_state=random_state, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=random_state
        ),
    }
    if HAS_XGBOOST:
        from xgboost import XGBRegressor

        candidates["XGBoost"] = XGBRegressor(
            n_estimators=400, learning_rate=0.03, max_depth=5, subsample=0.85, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, min_child_weight=5, random_state=random_state, n_jobs=-1
        )
    if HAS_LIGHTGBM:
        from lightgbm import LGBMRegressor

        candidates["LightGBM"] = LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=31, subsample=0.85, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, min_child_samples=20, random_state=random_state, n_jobs=-1, verbose=-1
        )
    return candidates


def run_5fold_cv_top_models(df_clean: pd.DataFrame, include_votes: bool = True, random_state: int = 42) -> pd.DataFrame:
    """Run strict leakage-free 5-fold row-level CV where preprocessing fits inside each fold."""
    y = df_clean["Aggregate rating"].to_numpy(dtype=float)
    is_bimodal = (y == 0).any()
    if is_bimodal:
        strata = make_stratified_bins(df_clean["Aggregate rating"])
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        splits = list(splitter.split(df_clean, strata))
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=random_state)
        splits = list(splitter.split(df_clean))

    cv_records = []
    for fold, (tr_idx, te_idx) in enumerate(splits, 1):
        df_tr = df_clean.iloc[tr_idx].reset_index(drop=True)
        df_te = df_clean.iloc[te_idx].reset_index(drop=True)
        y_tr = df_tr["Aggregate rating"].to_numpy(dtype=float)
        y_te = df_te["Aggregate rating"].to_numpy(dtype=float)

        fe = RestaurantFeatureEngineer(include_votes=include_votes, random_state=random_state)
        X_tr = fe.fit_transform(df_tr, y_tr)
        X_te = fe.transform(df_te)

        candidates = _build_cv_candidates(random_state=random_state)
        clip_lo = 0.0 if is_bimodal else 1.8
        for name, mdl in candidates.items():
            mdl.fit(X_tr, y_tr)
            pred = np.clip(mdl.predict(X_te), clip_lo, 4.9)
            m = compute_regression_metrics(y_te, pred)
            cv_records.append({"fold": fold, "model": name, "rmse": m["rmse"], "mae": m["mae"], "r2": m["r2"]})

    cv_df = pd.DataFrame(cv_records)
    summary = cv_df.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["model", "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_mae_std", "cv_r2_mean", "cv_r2_std"]
    return summary.sort_values("cv_rmse_mean").reset_index(drop=True)


def run_group_cv_by_brand(
    df_clean: pd.DataFrame,
    include_votes: bool = True,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run leakage-free 5-fold GroupKFold CV grouped by normalized Restaurant Name to measure unseen-brand generalization."""
    y = df_clean["Aggregate rating"].to_numpy(dtype=float)
    is_bimodal = (y == 0).any()
    groups = normalize_restaurant_name(df_clean["Restaurant Name"])
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    cv_records = []
    oof_true: dict[str, list[np.ndarray]] = {}
    oof_pred: dict[str, list[np.ndarray]] = {}
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df_clean, y, groups=groups), 1):
        df_tr = df_clean.iloc[tr_idx].reset_index(drop=True)
        df_te = df_clean.iloc[te_idx].reset_index(drop=True)
        y_tr = df_tr["Aggregate rating"].to_numpy(dtype=float)
        y_te = df_te["Aggregate rating"].to_numpy(dtype=float)

        fe = RestaurantFeatureEngineer(include_votes=include_votes, random_state=random_state)
        X_tr = fe.fit_transform(df_tr, y_tr)
        X_te = fe.transform(df_te)

        candidates = _build_cv_candidates(random_state=random_state)
        clip_lo = 0.0 if is_bimodal else 1.8
        for name, mdl in candidates.items():
            mdl.fit(X_tr, y_tr)
            pred = np.clip(mdl.predict(X_te), clip_lo, 4.9)
            m = compute_regression_metrics(y_te, pred)
            oof_true.setdefault(name, []).append(y_te.copy())
            oof_pred.setdefault(name, []).append(np.asarray(pred, dtype=float).copy())
            cv_records.append({"fold": fold, "model": name, "rmse": m["rmse"], "mae": m["mae"], "r2": m["r2"]})

    cv_df = pd.DataFrame(cv_records)
    summary = cv_df.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "model",
        "group_cv_rmse_mean",
        "group_cv_rmse_std",
        "group_cv_mae_mean",
        "group_cv_mae_std",
        "group_cv_r2_mean",
        "group_cv_r2_std",
    ]
    pooled_rows = []
    for name in oof_true:
        pooled = compute_regression_metrics(
            np.concatenate(oof_true[name]), np.concatenate(oof_pred[name])
        )
        pooled_rows.append({
            "model": name,
            "group_oof_rows": int(sum(len(values) for values in oof_true[name])),
            "group_oof_groups": int(groups.nunique()),
            "group_oof_rmse": pooled["rmse"],
            "group_oof_mae": pooled["mae"],
            "group_oof_r2": pooled["r2"],
        })
    summary = summary.merge(pd.DataFrame(pooled_rows), on="model", how="left", validate="one_to_one")
    return summary.sort_values("group_cv_rmse_mean").reset_index(drop=True)


def run_repeated_group_kfold_cv(
    df_clean: pd.DataFrame,
    include_votes: bool = True,
    n_splits: int = 5,
    n_repeats: int = 3,
    random_state: int = 42,
    return_fold_details: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Run repeated GroupKFold CV grouped by normalized Restaurant Name.

    Note: Each repeat shuffles the group partition with a distinct seed, but all repeats
    reuse the same underlying dataset and restaurant groups (so the n_repeats * n_splits
    folds are NOT statistically independent experiments). We report both fold-level
    dispersion across all folds and repeat-level mean/std across the n_repeats repeat means.
    """
    y = df_clean["Aggregate rating"].to_numpy(dtype=float)
    is_bimodal = (y == 0).any()
    groups = normalize_restaurant_name(df_clean["Restaurant Name"])

    cv_records = []
    repeat_oof_true: dict[tuple[int, str], list[np.ndarray]] = {}
    repeat_oof_pred: dict[tuple[int, str], list[np.ndarray]] = {}
    for repeat in range(n_repeats):
        gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state + repeat)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(df_clean, y, groups=groups), 1):
            df_tr = df_clean.iloc[tr_idx].reset_index(drop=True)
            df_te = df_clean.iloc[te_idx].reset_index(drop=True)
            y_tr = df_tr["Aggregate rating"].to_numpy(dtype=float)
            y_te = df_te["Aggregate rating"].to_numpy(dtype=float)
            n_test_groups = int(groups.iloc[te_idx].nunique())
            test_rated_frac = float((y_te > 0).mean()) if len(y_te) > 0 else 0.0
            test_unrated_frac = float((y_te == 0).mean()) if len(y_te) > 0 else 0.0

            fe = RestaurantFeatureEngineer(include_votes=include_votes, random_state=random_state + repeat * 100 + fold)
            X_tr = fe.fit_transform(df_tr, y_tr)
            X_te = fe.transform(df_te)

            candidates = _build_cv_candidates(random_state=random_state + repeat * 100 + fold)
            clip_lo = 0.0 if is_bimodal else 1.8
            for name, mdl in candidates.items():
                mdl.fit(X_tr, y_tr)
                pred = np.clip(mdl.predict(X_te), clip_lo, 4.9)
                m = compute_regression_metrics(y_te, pred)
                oof_key = (repeat + 1, name)
                repeat_oof_true.setdefault(oof_key, []).append(y_te.copy())
                repeat_oof_pred.setdefault(oof_key, []).append(np.asarray(pred, dtype=float).copy())
                cv_records.append({
                    "repeat": repeat + 1,
                    "fold": fold,
                    "model": name,
                    "n_train_rows": int(len(df_tr)),
                    "n_test_rows": int(len(df_te)),
                    "n_test_groups": n_test_groups,
                    "test_rated_fraction": test_rated_frac,
                    "test_unrated_fraction": test_unrated_frac,
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "r2": m["r2"],
                })

    cv_df = pd.DataFrame(cv_records)
    # Fold-level summary (mean and fold-to-fold dispersion across n_repeats * n_splits folds)
    fold_summary = cv_df.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "std"]).reset_index()
    fold_summary.columns = [
        "model",
        "repeated_group_cv_rmse_mean",
        "fold_dispersion_rmse_std",
        "repeated_group_cv_mae_mean",
        "fold_dispersion_mae_std",
        "repeated_group_cv_r2_mean",
        "fold_dispersion_r2_std",
    ]
    # Repeat-level summary (mean per repeat, then mean/std across the n_repeats repeat estimates)
    repeat_means = cv_df.groupby(["model", "repeat"])[["rmse", "mae", "r2"]].mean().reset_index()
    repeat_summary = repeat_means.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "std"]).reset_index()
    repeat_summary.columns = [
        "model",
        "repeat_level_rmse_mean",
        "repeat_level_rmse_std",
        "repeat_level_mae_mean",
        "repeat_level_mae_std",
        "repeat_level_r2_mean",
        "repeat_level_r2_std",
    ]
    summary = fold_summary.merge(repeat_summary, on="model", how="left")
    # Each repeat produces one OOF prediction per row. Pool within a repeat first,
    # then summarize repeat-level estimates so unequal fold sizes do not distort the
    # row-weighted metrics and repeated partitions are not treated as independent rows.
    pooled_repeat_records = []
    for (repeat_id, model_name), true_parts in repeat_oof_true.items():
        pooled = compute_regression_metrics(
            np.concatenate(true_parts), np.concatenate(repeat_oof_pred[(repeat_id, model_name)])
        )
        pooled_repeat_records.append({
            "repeat": repeat_id,
            "model": model_name,
            "oof_rows": int(sum(len(values) for values in true_parts)),
            "oof_rmse": pooled["rmse"],
            "oof_mae": pooled["mae"],
            "oof_r2": pooled["r2"],
        })
    pooled_repeat_df = pd.DataFrame(pooled_repeat_records)
    pooled_summary = pooled_repeat_df.groupby("model").agg(
        repeated_group_oof_rows_mean=("oof_rows", "mean"),
        repeated_group_oof_rmse_mean=("oof_rmse", "mean"),
        repeated_group_oof_rmse_std=("oof_rmse", "std"),
        repeated_group_oof_mae_mean=("oof_mae", "mean"),
        repeated_group_oof_mae_std=("oof_mae", "std"),
        repeated_group_oof_r2_mean=("oof_r2", "mean"),
        repeated_group_oof_r2_std=("oof_r2", "std"),
    ).reset_index()
    summary = summary.merge(pooled_summary, on="model", how="left", validate="one_to_one")
    summary = summary.sort_values("repeated_group_cv_rmse_mean").reset_index(drop=True)
    if return_fold_details:
        return summary, cv_df
    return summary


def run_chain_group_sensitivity(
    df_clean: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Verify generalization to completely unseen restaurant brands via repeated GroupShuffleSplit on normalized Restaurant Name."""
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.20, random_state=random_state)
    all_rmse, all_r2, rated_rmse, rated_r2, test_rows = [], [], [], [], []
    groups = normalize_restaurant_name(df_clean["Restaurant Name"])

    for split_idx, (tr_idx, te_idx) in enumerate(
        gss.split(df_clean, df_clean["Aggregate rating"], groups=groups)
    ):
        df_tr = df_clean.iloc[tr_idx].reset_index(drop=True)
        df_te = df_clean.iloc[te_idx].reset_index(drop=True)
        y_tr = df_tr["Aggregate rating"].to_numpy(dtype=float)
        y_te = df_te["Aggregate rating"].to_numpy(dtype=float)

        fe = RestaurantFeatureEngineer(include_votes=True, random_state=random_state + split_idx)
        X_tr = fe.fit_transform(df_tr, y_tr)
        X_te = fe.transform(df_te)

        if HAS_XGBOOST:
            from xgboost import XGBRegressor

            mdl = XGBRegressor(
                n_estimators=400, learning_rate=0.03, max_depth=5, subsample=0.85,
                colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, min_child_weight=5,
                random_state=random_state, n_jobs=-1,
            )
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor

            mdl = HistGradientBoostingRegressor(
                max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20,
                l2_regularization=1.0, random_state=random_state,
            )
        mdl.fit(X_tr, y_tr)
        pred_te = np.clip(mdl.predict(X_te), 0.0, 4.9)
        m_all = compute_regression_metrics(y_te, pred_te)
        rated_mask = y_te > 0
        m_rated = compute_regression_metrics(y_te[rated_mask], pred_te[rated_mask])

        test_rows.append(len(df_te))
        all_rmse.append(m_all["rmse"])
        all_r2.append(m_all["r2"])
        rated_rmse.append(m_rated["rmse"])
        rated_r2.append(m_rated["r2"])

    return {
        "n_splits": int(n_splits),
        "group_test_rows_mean": float(np.mean(test_rows)),
        "group_all_rmse_mean": float(np.mean(all_rmse)),
        "group_all_rmse_std": float(np.std(all_rmse)),
        "group_all_r2_mean": float(np.mean(all_r2)),
        "group_all_r2_std": float(np.std(all_r2)),
        "group_rated_rmse_mean": float(np.mean(rated_rmse)),
        "group_rated_rmse_std": float(np.std(rated_rmse)),
        "group_rated_r2_mean": float(np.mean(rated_r2)),
        "group_rated_r2_std": float(np.std(rated_r2)),
    }


def run_geographic_holdout_cv(
    df_clean: pd.DataFrame,
    include_votes: bool = True,
    n_splits: int = 5,
    random_state: int = 42,
    return_fold_details: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate unseen-city generalization with fold-macro and pooled OOF metrics.

    GroupKFold holds out complete (Country Code, City) groups, and preprocessing is
    fitted only on each fold's training cities. The summary retains unweighted
    fold mean/std metrics (geo_cv_*) and adds pooled row-level OOF metrics
    (geo_oof_*) so unequal fold sizes are visible rather than silently averaged.
    """
    from src.preprocessing import _country_city_keys
    y = df_clean["Aggregate rating"].to_numpy(dtype=float)
    is_bimodal = (y == 0).any()
    groups = _country_city_keys(df_clean)
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    cv_records = []
    # Retain one out-of-fold prediction per row to calculate pooled metrics.
    # Macro-averaging fold R² weights a small city fold the same as a large one.
    oof_true: dict[str, list[np.ndarray]] = {}
    oof_pred: dict[str, list[np.ndarray]] = {}
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df_clean, y, groups=groups), 1):
        df_tr = df_clean.iloc[tr_idx].reset_index(drop=True)
        df_te = df_clean.iloc[te_idx].reset_index(drop=True)
        y_tr = df_tr["Aggregate rating"].to_numpy(dtype=float)
        y_te = df_te["Aggregate rating"].to_numpy(dtype=float)
        n_test_cities = int(groups.iloc[te_idx].nunique())
        test_rated_frac = float((y_te > 0).mean()) if len(y_te) > 0 else 0.0

        fe = RestaurantFeatureEngineer(include_votes=include_votes, random_state=random_state + fold)
        X_tr = fe.fit_transform(df_tr, y_tr)
        X_te = fe.transform(df_te)

        candidates = _build_cv_candidates(random_state=random_state + fold)
        clip_lo = 0.0 if is_bimodal else 1.8
        for name, mdl in candidates.items():
            mdl.fit(X_tr, y_tr)
            pred = np.clip(mdl.predict(X_te), clip_lo, 4.9)
            m = compute_regression_metrics(y_te, pred)
            oof_true.setdefault(name, []).append(y_te.copy())
            oof_pred.setdefault(name, []).append(np.asarray(pred, dtype=float).copy())
            cv_records.append({
                "fold": fold,
                "model": name,
                "n_train_rows": int(len(df_tr)),
                "n_test_rows": int(len(df_te)),
                "n_test_cities": n_test_cities,
                "test_rated_fraction": test_rated_frac,
                "rmse": m["rmse"],
                "mae": m["mae"],
                "r2": m["r2"],
            })

    cv_df = pd.DataFrame(cv_records)
    summary = cv_df.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "model",
        "geo_cv_rmse_mean",
        "geo_cv_rmse_std",
        "geo_cv_mae_mean",
        "geo_cv_mae_std",
        "geo_cv_r2_mean",
        "geo_cv_r2_std",
    ]
    pooled_rows = []
    for name in oof_true:
        y_oof = np.concatenate(oof_true[name])
        pred_oof = np.concatenate(oof_pred[name])
        pooled = compute_regression_metrics(y_oof, pred_oof)
        pooled_rows.append({
            "model": name,
            "geo_oof_rows": int(len(y_oof)),
            "geo_oof_cities": int(groups.nunique()),
            "geo_oof_rmse": pooled["rmse"],
            "geo_oof_mae": pooled["mae"],
            "geo_oof_r2": pooled["r2"],
        })
    summary = summary.merge(pd.DataFrame(pooled_rows), on="model", how="left", validate="one_to_one")
    summary = summary.sort_values("geo_cv_rmse_mean").reset_index(drop=True)
    if return_fold_details:
        return summary, cv_df
    return summary


def run_diagnostic_ablations(track_a: dict) -> dict[str, dict[str, float]]:
    """Quantify (1) Target Leakage trap from Rating color/text, and (2) Votes>=4 threshold effect on Ridge."""
    X_tr, y_tr = track_a["X_train"], track_a["y_train"]
    X_te, y_te = track_a["X_test"], track_a["y_test"]
    df_tr, df_te = track_a["df_train"], track_a["df_test"]

    leak_tr = pd.get_dummies(df_tr[["Rating color", "Rating text"]], drop_first=False).astype(float)
    leak_te = (
        pd.get_dummies(df_te[["Rating color", "Rating text"]], drop_first=False)
        .reindex(columns=leak_tr.columns, fill_value=0.0)
        .astype(float)
    )
    ridge_leak = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(pd.concat([X_tr, leak_tr], axis=1), y_tr)
    pred_leak = np.clip(ridge_leak.predict(pd.concat([X_te, leak_te], axis=1)), 0.0, 4.9)
    m_leak = compute_regression_metrics(y_te, pred_leak)

    X_tr_pw = X_tr.copy()
    X_te_pw = X_te.copy()
    X_tr_pw["has_min_4_votes"] = (df_tr["Votes"].to_numpy() >= 4).astype(float)
    X_te_pw["has_min_4_votes"] = (df_te["Votes"].to_numpy() >= 4).astype(float)
    ridge_pw = RidgeCV(alphas=np.logspace(-2, 3, 15)).fit(X_tr_pw, y_tr)
    pred_pw = np.clip(ridge_pw.predict(X_te_pw), 0.0, 4.9)
    m_pw = compute_regression_metrics(y_te, pred_pw)

    return {
        "naive_with_target_leakage": {"rmse": m_leak["rmse"], "r2": m_leak["r2"]},
        "ridge_with_votes_threshold_basis": {"rmse": m_pw["rmse"], "r2": m_pw["r2"]},
    }


def compute_slice_analysis(df_test: pd.DataFrame, y_test: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Evaluate model errors across business slices: Rating status, Geography, and Price range."""
    slices = []
    slice_defs = [
        ("All Test Restaurants", np.ones(len(y_test), dtype=bool)),
        ("Rated Only (Rating > 0)", y_test > 0),
        ("Unrated (Rating == 0)", y_test == 0),
        ("India (Country Code 1)", df_test["Country Code"].to_numpy() == 1),
        ("International (Country != 1)", df_test["Country Code"].to_numpy() != 1),
    ]
    for pr in sorted(df_test["Price range"].unique()):
        slice_defs.append((f"Price Range {pr}", df_test["Price range"].to_numpy() == pr))

    for label, mask in slice_defs:
        n = int(mask.sum())
        if n < 5:
            continue
        yt = y_test[mask]
        yp = y_pred[mask]
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae = float(np.mean(np.abs(yt - yp)))
        r2 = float(1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - np.mean(yt)) ** 2)) if np.var(yt) > 0 else float("nan")
        slices.append({
            "slice": label,
            "count": n,
            "mean_actual": float(np.mean(yt)),
            "mean_pred": float(np.mean(yp)),
            "bias": float(np.mean(yp - yt)),
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
        })
    return pd.DataFrame(slices)


def compute_residual_diagnostics(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    track_label: str,
) -> pd.DataFrame:
    """Summarize held-out residuals overall and across predeclared business slices.

    Positive bias means over-prediction (prediction - actual). These are descriptive
    test-set diagnostics, not additional model-selection criteria.
    """
    y_true = np.asarray(y_test, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(df_test) != len(y_true) or len(y_true) != len(pred):
        raise ValueError("df_test, y_test, and y_pred must have identical row counts")
    if not np.isfinite(y_true).all() or not np.isfinite(pred).all():
        raise ValueError("Residual diagnostics require finite actual and predicted values")

    masks: list[tuple[str, np.ndarray]] = [("All test rows", np.ones(len(y_true), dtype=bool))]
    if "Country Code" in df_test:
        country = df_test["Country Code"].to_numpy()
        masks.extend([
            ("India (Country Code 1)", country == 1),
            ("International (Country Code != 1)", country != 1),
        ])
    if "Price range" in df_test:
        price = df_test["Price range"].to_numpy()
        masks.extend((f"Price range {value}", price == value) for value in sorted(pd.Series(price).dropna().unique()))
    rating_bins = pd.cut(
        y_true,
        bins=[-np.inf, 0.5, 2.5, 3.5, 4.5, np.inf],
        labels=["Unrated (0)", "Low (0.5-2.5)", "Mid (2.5-3.5)", "High (3.5-4.5)", "Very high (4.5+)"],
        right=False,
    )
    masks.extend((f"Actual rating band: {label}", np.asarray(rating_bins == label)) for label in rating_bins.categories)

    residual = pred - y_true
    abs_error = np.abs(residual)
    rows = []
    for label, mask in masks:
        n = int(mask.sum())
        if n < 5:
            continue
        err = residual[mask]
        ae = abs_error[mask]
        rows.append({
            "track": track_label,
            "slice": label,
            "count": n,
            "actual_mean": float(np.mean(y_true[mask])),
            "predicted_mean": float(np.mean(pred[mask])),
            "bias_pred_minus_actual": float(np.mean(err)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(ae)),
            "median_absolute_error": float(np.median(ae)),
            "p90_absolute_error": float(np.quantile(ae, 0.90)),
            "within_0_25_pct": float(np.mean(ae <= 0.25) * 100.0),
            "within_0_50_pct": float(np.mean(ae <= 0.50) * 100.0),
        })
    return pd.DataFrame(rows)


def compute_shap_summary(model, X_test: pd.DataFrame) -> pd.DataFrame:
    """Compute exact TreeExplainer SHAP global feature importances & mean directional correlation."""
    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    mean_abs = np.abs(shap_values).mean(axis=0)
    corrs = []
    for j in range(X_test.shape[1]):
        col_vals = X_test.iloc[:, j].to_numpy()
        sv = shap_values[:, j]
        if np.std(col_vals) > 1e-12 and np.std(sv) > 1e-12:
            corrs.append(float(np.corrcoef(col_vals, sv)[0, 1]))
        else:
            corrs.append(0.0)
    return pd.DataFrame({
        "feature": X_test.columns,
        "mean_abs_shap": mean_abs,
        "direction_corr": corrs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def retrain_winner_on_train_val(
    model_name: str,
    val_fitted_model,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    include_votes: bool,
    clip_min: float,
    clip_max: float,
    track: str,
    frozen_metrics: dict,
    random_state: int = 42,
    val_predictions: np.ndarray | None = None,
) -> RestaurantRatingPipeline:
    """Retrain the validation-selected winner on Train + Val (85%) after freezing test metrics.

    Uses the exact early-stopping iteration count discovered on the validation split so the
    test set remains strictly untouched while maximizing training signal for deployment.
    For neural models, trains on all Train+Val data for the fixed number of epochs.
    """
    df_tv = pd.concat([df_train, df_val], ignore_index=True)
    y_tv = df_tv["Aggregate rating"].to_numpy(dtype=float)

    fe_tv = RestaurantFeatureEngineer(include_votes=include_votes, random_state=random_state)
    X_tv = fe_tv.fit_transform(df_tv, y_tv)

    if isinstance(val_fitted_model, TwoStageHurdleRegressor):
        best_iter = getattr(val_fitted_model.reg_, "best_iteration", None)
        reg_n_est = (int(best_iter) + 1) if best_iter is not None else 400
        retrained = TwoStageHurdleRegressor(random_state=random_state, reg_n_estimators=reg_n_est)
        retrained.fit(X_tv, y_tv, eval_set=None)
    elif isinstance(val_fitted_model, PyTorchTabularRegressor):
        # Use the best epoch from validation training and fit on 100% of Train+Val
        val_losses = val_fitted_model.history_.get("val_loss", [])
        best_epoch = int(np.argmin(val_losses)) if val_losses else max(0, val_fitted_model.max_epochs - 1)
        retrained = PyTorchTabularRegressor(
            hidden_dim=val_fitted_model.hidden_dim,
            dropout=val_fitted_model.dropout,
            lr=val_fitted_model.lr,
            weight_decay=val_fitted_model.weight_decay,
            batch_size=val_fitted_model.batch_size,
            max_epochs=best_epoch + 1,  # Train for exactly the best epoch count
            patience=best_epoch + 1,
            clip_min=clip_min,
            clip_max=clip_max,
            random_state=random_state,
        )
        retrained.fit(X_tv, y_tv, eval_set=None, use_validation=False)
    elif isinstance(val_fitted_model, KerasTabularRegressor):
        # Use the best epoch from validation training and fit on 100% of Train+Val
        val_losses = val_fitted_model.history_.get("val_loss", [])
        best_epoch = int(np.argmin(val_losses)) if val_losses else max(0, val_fitted_model.max_epochs - 1)
        retrained = KerasTabularRegressor(
            hidden_units=val_fitted_model.hidden_units,
            dropout=val_fitted_model.dropout,
            lr=val_fitted_model.lr,
            batch_size=val_fitted_model.batch_size,
            max_epochs=best_epoch + 1,  # Train for exactly the best epoch count
            patience=best_epoch + 1,
            clip_min=clip_min,
            clip_max=clip_max,
            random_state=random_state,
        )
        retrained.fit(X_tv, y_tv, eval_set=None, use_validation=False)
    else:
        retrained = clone(val_fitted_model)
        if "XGBoost" in model_name:
            best_iter = getattr(val_fitted_model, "best_iteration", None)
            n_est = (int(best_iter) + 1) if best_iter is not None else getattr(val_fitted_model, "n_estimators", 400)
            retrained.set_params(n_estimators=max(1, n_est), early_stopping_rounds=None)
        elif "LightGBM" in model_name:
            best_iter = getattr(val_fitted_model, "best_iteration_", None)
            n_est = int(best_iter) if (best_iter is not None and best_iter > 0) else getattr(val_fitted_model, "n_estimators", 400)
            retrained.set_params(n_estimators=max(1, n_est))
        elif "HistGradientBoosting" in model_name:
            n_iter = getattr(val_fitted_model, "n_iter_", getattr(val_fitted_model, "max_iter", 300))
            retrained.set_params(early_stopping=False, max_iter=max(1, int(n_iter)))
        retrained.fit(X_tv, y_tv)

    metadata = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_fingerprint": compute_feature_schema_fingerprint(fe_tv.feature_names_out_),
        "selection_criterion": "val_rmse",
        "fitted_on": "train+val",
        "n_train_val_rows": int(len(df_tv)),
        "frozen_val_rmse": float(frozen_metrics["val_rmse"]),
        "frozen_test_rmse": float(frozen_metrics["test_rmse"]),
        "frozen_test_mae": float(frozen_metrics["test_mae"]),
        "frozen_test_r2": float(frozen_metrics["test_r2"]),
        "environment": collect_environment_metadata(retrained),
        "monitoring_baseline": build_reference_profile(
            df_tv,
            retrained.predict(X_tv),
            df_heldout=df_val,
            preds_heldout=val_predictions if val_predictions is not None else frozen_metrics.get("val_predictions", None),
        ),
    }
    return RestaurantRatingPipeline(
        feature_engineer=fe_tv,
        model=retrained,
        model_name=model_name,
        clip_min=clip_min,
        clip_max=clip_max,
        track=track,
        metadata=metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate restaurant rating models.")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "Dataset .csv", help="Path to Dataset .csv")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports", help="Directory for evaluation CSVs")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models", help="Directory for saved pipelines")
    parser.add_argument("--skip-keras", action="store_true", help="Skip TensorFlow/Keras MLP training")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    model_dir = Path(args.model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset(args.csv)
    validation_report = validate_raw_training_dataframe(raw_df, require_target=True)
    print(f"Raw data validation: {validation_report['row_count']} rows, "
          f"{validation_report['column_count']} cols, "
          f"missing cols: {sum(validation_report['missing_value_pct_by_col'].values())}%, "
          f"unexpected categories: {list(validation_report['unexpected_categories'].keys())}")
    clean_df, audit = clean_raw_dataset(raw_df, drop_qa_rows=True)
    print(f"Audit: {audit}")

    use_keras = (not args.skip_keras) and HAS_TENSORFLOW

    # Shared stratified 70/15/15 splits
    df_train_a, df_val_a, df_test_a = create_stratified_splits(clean_df, random_state=42)
    df_train_b = df_train_a[df_train_a["Aggregate rating"] > 0].reset_index(drop=True)
    df_val_b = df_val_a[df_val_a["Aggregate rating"] > 0].reset_index(drop=True)
    df_test_b = df_test_a[df_test_a["Aggregate rating"] > 0].reset_index(drop=True)

    # Track B (PRIMARY quality benchmark: Rated Restaurants Only, n = 7,403)
    track_b = run_benchmark_on_splits(
        df_train_b, df_val_b, df_test_b,
        track_name="Track B: Rated Restaurants Only (n=7,403)",
        include_votes=True,
        include_keras=use_keras,
        include_hurdle=False,
        clip_min=1.8,
        clip_max=4.9,
    )
    print("\n=== TRACK B (PRIMARY QUALITY BENCHMARK): RATED-ONLY METRICS ===")
    cols_b = ["model", "val_rmse", "test_mse", "test_rmse", "test_mae", "test_r2", "test_adj_r2_linear_only"]
    print(track_b["results_df"][cols_b].round(4).to_string(index=False))

    # Track C (PRE-LAUNCH COLD-START BENCHMARK: Rated Restaurants Only, NO Votes)
    track_c = run_benchmark_on_splits(
        df_train_b, df_val_b, df_test_b,
        track_name="Track C: Cold-Start Pre-Launch (No Votes, n=7,403)",
        include_votes=False,
        include_keras=use_keras,
        include_hurdle=False,
        clip_min=1.8,
        clip_max=4.9,
    )
    print("\n=== TRACK C (PRE-LAUNCH BENCHMARK): COLD-START (NO VOTES) METRICS ===")
    print(track_c["results_df"][cols_b].round(4).to_string(index=False))

    # Track A (FULL-DATASET BENCHMARK: Includes Unrated Regime, n = 9,550)
    track_a = run_benchmark_on_splits(
        df_train_a, df_val_a, df_test_a,
        track_name="Track A: Full Dataset (n=9,550)",
        include_votes=True,
        include_keras=use_keras,
        include_hurdle=HAS_XGBOOST,
        clip_min=0.0,
        clip_max=4.9,
    )
    print("\n=== TRACK A (FULL-DATASET BENCHMARK): ALL RESTAURANTS METRICS ===")
    cols_a = ["model", "val_rmse", "test_mse", "test_rmse", "test_mae", "test_r2", "rated_slice_rmse", "rated_slice_r2"]
    print(track_a["results_df"][cols_a].round(4).to_string(index=False))

    # Row-level 5-fold CV and Brand-Grouped 5-fold CV (GroupKFold by Restaurant Name)
    rated_df = clean_df[clean_df["Aggregate rating"] > 0].reset_index(drop=True)
    cv_b = run_5fold_cv_top_models(rated_df, include_votes=True)
    cv_a = run_5fold_cv_top_models(clean_df, include_votes=True)
    group_cv_b = run_group_cv_by_brand(rated_df, include_votes=True, n_splits=5)
    group_cv_a = run_group_cv_by_brand(clean_df, include_votes=True, n_splits=5)

    # Repeated GroupKFold CV (3 repeats x 5 folds; fold-level & repeat-level summaries + raw fold audit logs)
    repeated_group_cv_b, repeated_group_cv_b_folds = run_repeated_group_kfold_cv(
        rated_df, include_votes=True, n_splits=5, n_repeats=3, return_fold_details=True
    )
    repeated_group_cv_a, repeated_group_cv_a_folds = run_repeated_group_kfold_cv(
        clean_df, include_votes=True, n_splits=5, n_repeats=3, return_fold_details=True
    )
    repeated_group_cv_c, repeated_group_cv_c_folds = run_repeated_group_kfold_cv(
        rated_df, include_votes=False, n_splits=5, n_repeats=3, return_fold_details=True
    )

    print("\n=== 5-FOLD ROW CV (RATED ONLY) ===")
    print(cv_b.round(4).to_string(index=False))
    print("\n=== 5-FOLD GROUP CV BY BRAND (RATED ONLY — UNSEEN BRANDS) ===")
    print(group_cv_b.round(4).to_string(index=False))
    print("\n=== 5-FOLD ROW CV (FULL DATASET) ===")
    print(cv_a.round(4).to_string(index=False))
    print("\n=== 5-FOLD GROUP CV BY BRAND (FULL DATASET — UNSEEN BRANDS) ===")
    print(group_cv_a.round(4).to_string(index=False))
    print("\n=== REPEATED 3x5-FOLD GROUP KFOLD (RATED ONLY — UNSEEN BRANDS, 15 SPLITS) ===")
    print(repeated_group_cv_b.round(4).to_string(index=False))
    print("\n=== REPEATED 3x5-FOLD GROUP KFOLD (FULL DATASET — UNSEEN BRANDS, 15 SPLITS) ===")
    print(repeated_group_cv_a.round(4).to_string(index=False))
    print("\n=== REPEATED 3x5-FOLD GROUP KFOLD (TRACK C COLD-START — UNSEEN BRANDS, 15 SPLITS) ===")
    print(repeated_group_cv_c.round(4).to_string(index=False))

    # Repeated 5-split Chain Group Sensitivity Check & Diagnostic Ablations
    grp_metrics = run_chain_group_sensitivity(clean_df, n_splits=5)
    ablations = run_diagnostic_ablations(track_a)
    print("\n=== REPEATED 5-SPLIT GROUP SHUFFLE BY RESTAURANT NAME ===", grp_metrics)
    print("=== DIAGNOSTIC ABLATIONS ===", ablations)

    # Geographic holdout CV (unseen cities + fold-level audit logs)
    geo_cv_b, geo_cv_b_folds = run_geographic_holdout_cv(
        rated_df, include_votes=True, n_splits=5, return_fold_details=True
    )
    geo_cv_a, geo_cv_a_folds = run_geographic_holdout_cv(
        clean_df, include_votes=True, n_splits=5, return_fold_details=True
    )
    print("\n=== GEOGRAPHIC HOLDOUT CV (RATED ONLY — UNSEEN CITIES) ===")
    print(geo_cv_b.round(4).to_string(index=False))
    print("\n=== GEOGRAPHIC HOLDOUT CV (FULL DATASET — UNSEEN CITIES) ===")
    print(geo_cv_a.round(4).to_string(index=False))

    # Validation-selected winners (results_df is sorted ascending by val_rmse)
    best_a_row = track_a["results_df"].iloc[0].to_dict()
    best_a_name = str(best_a_row["model"])
    best_a_model = track_a["models"][best_a_name]
    best_a_pred = track_a["predictions"][best_a_name]["test"]
    slice_df = compute_slice_analysis(track_a["df_test"], track_a["y_test"], best_a_pred)
    residual_a_df = compute_residual_diagnostics(
        track_a["df_test"], track_a["y_test"], best_a_pred, "Track A — Full dataset"
    )

    best_b_row = track_b["results_df"].iloc[0].to_dict()
    best_b_name = str(best_b_row["model"])
    best_b_model = track_b["models"][best_b_name]
    best_b_pred = track_b["predictions"][best_b_name]["test"]
    slice_b_df = compute_slice_analysis(track_b["df_test"], track_b["y_test"], best_b_pred)
    residual_b_df = compute_residual_diagnostics(
        track_b["df_test"], track_b["y_test"], best_b_pred, "Track B — Rated quality"
    )

    best_c_row = track_c["results_df"].iloc[0].to_dict()
    best_c_name = str(best_c_row["model"])
    best_c_model = track_c["models"][best_c_name]
    best_c_pred = track_c["predictions"][best_c_name]["test"]
    slice_c_df = compute_slice_analysis(track_c["df_test"], track_c["y_test"], best_c_pred)
    residual_c_df = compute_residual_diagnostics(
        track_c["df_test"], track_c["y_test"], best_c_pred, "Track C — Cold start"
    )

    perm_b = permutation_importance(
        best_b_model, track_b["X_test"], track_b["y_test"],
        n_repeats=15, random_state=42, scoring="neg_root_mean_squared_error",
    )
    perm_b_df = pd.DataFrame({
        "feature": track_b["X_test"].columns,
        "importance_mean": perm_b.importances_mean,
        "importance_std": perm_b.importances_std,
    }).sort_values("importance_mean", ascending=False).head(25)

    # Explain the actual validation-selected Track B winner (LightGBM supports TreeExplainer)
    shap_model = best_b_model if any(k in best_b_name for k in ("LightGBM", "XGBoost", "Random Forest")) else (track_b["models"].get("XGBoost") or best_b_model)
    shap_model_name = best_b_name if shap_model is best_b_model else "XGBoost"
    shap_b_df = compute_shap_summary(shap_model, track_b["X_test"]).head(25)
    print(f"\n=== TOP 20 SHAP FEATURE ASSOCIATIONS (Track B — {shap_model_name}) ===")
    print(shap_b_df.head(20).round(4).to_string(index=False))

    # Freeze and save all evaluation reports BEFORE deployment retraining
    track_a["results_df"].to_csv(out_dir / "track_a_full_metrics.csv", index=False)
    track_b["results_df"].to_csv(out_dir / "track_b_rated_metrics.csv", index=False)
    track_c["results_df"].to_csv(out_dir / "track_c_coldstart_metrics.csv", index=False)
    cv_a.to_csv(out_dir / "cv_5fold_full.csv", index=False)
    cv_b.to_csv(out_dir / "cv_5fold_rated.csv", index=False)
    group_cv_a.to_csv(out_dir / "group_cv_5fold_full.csv", index=False)
    group_cv_b.to_csv(out_dir / "group_cv_5fold_rated.csv", index=False)
    repeated_group_cv_a.to_csv(out_dir / "repeated_group_cv_5fold_full.csv", index=False)
    repeated_group_cv_b.to_csv(out_dir / "repeated_group_cv_5fold_rated.csv", index=False)
    repeated_group_cv_c.to_csv(out_dir / "repeated_group_cv_5fold_coldstart.csv", index=False)
    repeated_group_cv_a_folds.to_csv(out_dir / "repeated_group_cv_5fold_full_folds.csv", index=False)
    repeated_group_cv_b_folds.to_csv(out_dir / "repeated_group_cv_5fold_rated_folds.csv", index=False)
    repeated_group_cv_c_folds.to_csv(out_dir / "repeated_group_cv_5fold_coldstart_folds.csv", index=False)
    geo_cv_a.to_csv(out_dir / "geo_cv_5fold_full.csv", index=False)
    geo_cv_b.to_csv(out_dir / "geo_cv_5fold_rated.csv", index=False)
    geo_cv_a_folds.to_csv(out_dir / "geo_cv_5fold_full_folds.csv", index=False)
    geo_cv_b_folds.to_csv(out_dir / "geo_cv_5fold_rated_folds.csv", index=False)
    slice_df.to_csv(out_dir / "slice_analysis_best_full.csv", index=False)
    slice_b_df.to_csv(out_dir / "slice_analysis_best_rated.csv", index=False)
    slice_c_df.to_csv(out_dir / "slice_analysis_best_coldstart.csv", index=False)
    residual_a_df.to_csv(out_dir / "residual_diagnostics_best_full.csv", index=False)
    residual_b_df.to_csv(out_dir / "residual_diagnostics_best_rated.csv", index=False)
    residual_c_df.to_csv(out_dir / "residual_diagnostics_best_coldstart.csv", index=False)
    perm_b_df.to_csv(out_dir / "permutation_importance_rated.csv", index=False)
    shap_b_df.to_csv(out_dir / "shap_importance_rated.csv", index=False)

    # Retrain winning configurations on Train + Val (85%) for deployment artifacts
    full_pipe = retrain_winner_on_train_val(
        model_name=best_a_name,
        val_fitted_model=best_a_model,
        df_train=df_train_a,
        df_val=df_val_a,
        include_votes=True,
        clip_min=0.0,
        clip_max=4.9,
        track="track_a_full",
        frozen_metrics=best_a_row,
        random_state=42,
        val_predictions=track_a["predictions"][best_a_name]["val"],
    )
    rated_pipe = retrain_winner_on_train_val(
        model_name=best_b_name,
        val_fitted_model=best_b_model,
        df_train=df_train_b,
        df_val=df_val_b,
        include_votes=True,
        clip_min=1.8,
        clip_max=4.9,
        track="track_b_rated",
        frozen_metrics=best_b_row,
        random_state=42,
        val_predictions=track_b["predictions"][best_b_name]["val"],
    )
    coldstart_pipe = retrain_winner_on_train_val(
        model_name=best_c_name,
        val_fitted_model=best_c_model,
        df_train=df_train_b,
        df_val=df_val_b,
        include_votes=False,
        clip_min=1.8,
        clip_max=4.9,
        track="track_c_coldstart",
        frozen_metrics=best_c_row,
        random_state=42,
        val_predictions=track_c["predictions"][best_c_name]["val"],
    )

    joblib.dump(full_pipe, model_dir / "best_full_pipeline.joblib")
    joblib.dump(rated_pipe, model_dir / "best_rated_pipeline.joblib")
    joblib.dump(coldstart_pipe, model_dir / "best_coldstart_pipeline.joblib")

    # Generate trusted artifact manifest with SHA-256 checksums
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "artifacts": {
            "best_full_pipeline.joblib": {"sha256": compute_file_sha256(model_dir / "best_full_pipeline.joblib")},
            "best_rated_pipeline.joblib": {"sha256": compute_file_sha256(model_dir / "best_rated_pipeline.joblib")},
            "best_coldstart_pipeline.joblib": {"sha256": compute_file_sha256(model_dir / "best_coldstart_pipeline.joblib")},
        },
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Artifact manifest written to {model_dir / 'manifest.json'}")

    summary_payload = {
        "audit": audit.__dict__,
        "model_selection_criterion": "val_rmse",
        "saved_artifacts_fitted_on": "train+val (after freezing held-out test metrics)",
        "best_full_model": best_a_name,
        "best_rated_model": best_b_name,
        "best_coldstart_model": best_c_name,
        "shap_model_explained": shap_model_name,
        "group_sensitivity": grp_metrics,
        "repeated_group_kfold_rated_top": repeated_group_cv_b.iloc[0].to_dict(),
        "repeated_group_kfold_coldstart_top": repeated_group_cv_c.iloc[0].to_dict(),
        "geo_holdout_cv_rated_top": geo_cv_b.iloc[0].to_dict(),
        "ablations": ablations,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
