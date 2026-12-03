"""Independent verification of the three committed inference artifacts on the original holdout.

Reconstructs the exact deterministic 70/15/15 split used by src.train_evaluate,
then evaluates the saved Train+Validation artifacts on the untouched 15% test
partition. It does not retrain, tune, or modify any model.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.inference import load_pipeline
from src.preprocessing import clean_raw_dataset, load_raw_dataset, validate_raw_training_dataframe
from src.train_evaluate import create_stratified_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Running a file under scripts/ puts that directory, not the repository root, on sys.path.
# Add the project root so the src package imports reliably in local and CI execution.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ARTIFACTS = {
    "full": ("best_full_pipeline.joblib", False, True),
    "rated": ("best_rated_pipeline.joblib", True, True),
    "coldstart": ("best_coldstart_pipeline.joblib", True, False),
}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    abs_errors = np.abs(errors)
    return {
        "n": int(len(y_true)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_absolute_error": float(np.median(abs_errors)),
        "r2": float(r2_score(y_true, y_pred)),
        "within_0_10": float(np.mean(abs_errors <= 0.10)),
        "within_0_25": float(np.mean(abs_errors <= 0.25)),
        "within_0_50": float(np.mean(abs_errors <= 0.50)),
        "within_1_00": float(np.mean(abs_errors <= 1.00)),
        "mean_error_bias": float(np.mean(errors)),
        "max_absolute_error": float(np.max(abs_errors)),
    }


def safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "Dataset .csv")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "verification")
    args = parser.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(f"Dataset not found: {args.csv}")
    if not (args.model_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Artifact manifest not found in: {args.model_dir}")

    raw = load_raw_dataset(args.csv)
    validate_raw_training_dataframe(raw, require_target=True)
    clean, audit = clean_raw_dataset(raw, drop_qa_rows=True)
    _, _, test_all = create_stratified_splits(clean, random_state=42)
    test_rated = test_all.loc[test_all["Aggregate rating"] > 0].reset_index(drop=True)
    test_all = test_all.reset_index(drop=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "verification": "saved_artifact_holdout_evaluation",
        "split": {
            "method": "create_stratified_splits(random_state=42)",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "clean_rows": int(len(clean)),
            "test_rows_all": int(len(test_all)),
            "test_rows_rated": int(len(test_rated)),
            "qa_rows_removed": int(audit.qa_rows_removed),
            "note": "The saved artifacts were fitted on Train+Validation. This script evaluates them only on the reconstructed, untouched Test partition; it does not fit or tune anything.",
        },
        "tracks": {},
        "checks": {},
    }
    prediction_frames: list[pd.DataFrame] = []
    all_checks_passed = True

    for track, (filename, rated_only, include_votes_expected) in ARTIFACTS.items():
        model_path = args.model_dir / filename
        if not model_path.is_file():
            raise FileNotFoundError(f"Required artifact missing: {model_path}")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline = load_pipeline(
                model_path,
                manifest_path=args.model_dir / "manifest.json",
                require_trusted_manifest=True,
                compatibility_policy="warn",
            )

        if pipeline.include_votes != include_votes_expected:
            raise AssertionError(
                f"{track}: include_votes={pipeline.include_votes}, expected {include_votes_expected}"
            )
        frame = test_rated if rated_only else test_all
        y_true = frame["Aggregate rating"].to_numpy(dtype=float)
        X = frame.drop(columns=["Aggregate rating"], errors="ignore")

        pred = pipeline.predict(X, warn_unseen=False)
        pred_again = pipeline.predict(X, warn_unseen=False)
        shuffled = pipeline.predict(X.loc[:, list(reversed(X.columns))], warn_unseen=False)

        finite = bool(np.isfinite(pred).all())
        in_bounds = bool(((pred >= pipeline.clip_min) & (pred <= pipeline.clip_max)).all())
        deterministic = bool(np.allclose(pred, pred_again, rtol=1e-10, atol=1e-10))
        column_order_invariant = bool(np.allclose(pred, shuffled, rtol=1e-7, atol=1e-7))
        checks = {
            "finite_predictions": finite,
            "predictions_within_artifact_bounds": in_bounds,
            "repeat_prediction_determinism": deterministic,
            "column_order_invariance": column_order_invariant,
            "manifest_checksum_verified": True,
            "correct_votes_configuration": pipeline.include_votes == include_votes_expected,
        }
        all_checks_passed &= all(checks.values())

        metrics = regression_metrics(y_true, pred)
        track_summary = {
            "artifact": filename,
            "model_name": pipeline.model_name,
            "track_metadata": pipeline.track,
            "include_votes": pipeline.include_votes,
            "clip_range": [pipeline.clip_min, pipeline.clip_max],
            "metrics": metrics,
            "checks": checks,
            "compatibility_warnings": [str(w.message) for w in caught],
        }
        summary["tracks"][track] = track_summary

        output = pd.DataFrame({
            "track": track,
            "test_row": np.arange(len(frame)),
            "Restaurant ID": frame["Restaurant ID"].to_numpy() if "Restaurant ID" in frame else np.nan,
            "Restaurant Name": frame["Restaurant Name"].to_numpy(),
            "Country Code": frame["Country Code"].to_numpy(),
            "City": frame["City"].to_numpy(),
            "Aggregate rating": y_true,
            "Predicted rating": pred,
            "Residual (predicted_minus_actual)": pred - y_true,
            "Absolute error": np.abs(pred - y_true),
        })
        output.to_csv(args.out_dir / f"{track}_test_predictions.csv", index=False)
        prediction_frames.append(output)

        # Slice metrics are descriptive diagnostics, not additional model-selection data.
        if track == "rated":
            bands = pd.cut(
                y_true,
                bins=[0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                right=True,
                include_lowest=True,
            )
            by_rating = output.assign(rating_band=bands.astype(str)).groupby(
                "rating_band", observed=False
            ).agg(
                rows=("Absolute error", "size"),
                mae=("Absolute error", "mean"),
                rmse=("Residual (predicted_minus_actual)", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            ).reset_index()
            by_rating.to_csv(args.out_dir / "rated_error_by_actual_rating.csv", index=False)

            by_city = output.groupby(["Country Code", "City"], dropna=False).agg(
                rows=("Absolute error", "size"),
                mae=("Absolute error", "mean"),
                rmse=("Residual (predicted_minus_actual)", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            ).reset_index()
            by_city = by_city.loc[by_city["rows"] >= 10].sort_values(
                ["mae", "rows"], ascending=[False, False]
            )
            by_city.to_csv(args.out_dir / "rated_error_by_city_min10.csv", index=False)

    combined = pd.concat(prediction_frames, ignore_index=True)
    combined.to_csv(args.out_dir / "all_tracks_test_predictions.csv", index=False)
    summary["checks"]["all_track_invariants_passed"] = bool(all_checks_passed)
    summary["checks"]["expected_test_rows_reconstructed"] = int(len(test_all)) == 1433
    summary["checks"]["expected_rated_test_rows_reconstructed"] = int(len(test_rated)) > 0
    summary["checks"]["all_checks_passed"] = bool(
        all_checks_passed
        and summary["checks"]["expected_test_rows_reconstructed"]
        and summary["checks"]["expected_rated_test_rows_reconstructed"]
    )
    summary["interpretation"] = (
        "Passing checks confirms artifact integrity, inference invariants, and deterministic behavior. "
        "Regression metrics quantify agreement with the held-out labels; they do not prove every individual prediction is correct."
    )

    report_path = args.out_dir / "verification_summary.json"
    report_path.write_text(json.dumps(safe_json(summary), indent=2), encoding="utf-8")
    print(json.dumps(safe_json(summary), indent=2))
    print(f"\nVerification outputs: {args.out_dir}")
    return 0 if summary["checks"]["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
