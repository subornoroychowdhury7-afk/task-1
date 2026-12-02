"""Validated inference interface for saved restaurant rating prediction pipelines."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import (
    RestaurantFeatureEngineer,
    _country_city_keys,
    _parse_cuisines_series,
    clean_raw_dataset,
)

ARTIFACT_SCHEMA_VERSION = "2.0.0"
FEATURE_SCHEMA_VERSION = "2.0.0"

TRACKED_CORE_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "joblib")
TRACKED_OPTIONAL_PACKAGES = ("xgboost", "lightgbm", "torch", "tensorflow")

REQUIRED_BASE_COLUMNS = (
    "Country Code",
    "City",
    "Longitude",
    "Latitude",
    "Average Cost for two",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Price range",
)

OPTIONAL_TEXT_COLUMNS = {
    "Restaurant Name": "Unknown Restaurant",
    "Locality": "Unknown Locality",
    "Address": "",
    "Cuisines": "Unknown",
}

REQUIRED_NUMERIC_COLUMNS = (
    "Country Code",
    "Longitude",
    "Latitude",
    "Average Cost for two",
    "Price range",
)


def _major_minor(version_str: str) -> tuple[int, int] | None:
    parts = str(version_str).split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int("".join(ch for ch in parts[1] if ch.isdigit()) or "0")
    except ValueError:
        return None


def collect_environment_metadata(model: Any = None) -> dict[str, Any]:
    """Capture Python, package versions, and model identity for artifact compatibility checks."""
    pkg_versions: dict[str, str] = {}
    for pkg in TRACKED_CORE_PACKAGES + TRACKED_OPTIONAL_PACKAGES:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue

    meta: dict[str, Any] = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_full": platform.python_version(),
        "platform": platform.system(),
        "packages": pkg_versions,
    }
    if model is not None:
        meta["model_class"] = type(model).__name__
        meta["model_module"] = type(model).__module__
    return meta


def _infer_model_package(model: Any) -> str | None:
    mod = type(model).__module__.lower()
    if mod.startswith("xgboost"):
        return "xgboost"
    if mod.startswith("lightgbm"):
        return "lightgbm"
    if "torch" in type(model).__name__.lower() or mod.startswith("torch"):
        return "torch"
    if "keras" in type(model).__name__.lower() or mod.startswith(("tensorflow", "keras")):
        return "tensorflow"
    if "hurdle" in type(model).__name__.lower():
        return "xgboost"
    return None


def rating_tier_from_score(score: float) -> str:
    """Map continuous predicted score back to Zomato's descriptive tier label."""
    if score < 1.0:
        return "Not rated"
    if score < 2.5:
        return "Poor"
    if score < 3.5:
        return "Average"
    if score < 4.0:
        return "Good"
    if score < 4.5:
        return "Very Good"
    return "Excellent"


def _validate_nonneg_int_column(series: pd.Series, col_name: str, zero_error_hint: str = "") -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"Column '{col_name}' must be an integer, got boolean values.")
    if series.apply(lambda v: isinstance(v, bool)).any():
        raise ValueError(f"Column '{col_name}' must be an integer, got boolean values.")
    coerced = pd.to_numeric(series, errors="coerce")
    bad_parse = series.notna() & coerced.isna()
    if bad_parse.any():
        raise ValueError(f"Column '{col_name}' contains non-numeric value(s): {series[bad_parse].tolist()}")
    if coerced.isna().any():
        hint = f" {zero_error_hint}" if zero_error_hint else ""
        raise ValueError(f"Column '{col_name}' cannot contain missing/NaN values.{hint}")
    arr = coerced.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Column '{col_name}' contains non-finite (inf/-inf) values.")
    if (arr < 0).any():
        raise ValueError(f"Column '{col_name}' must be non-negative; found negative values.")
    if not np.all(np.isclose(arr, np.round(arr), atol=1e-9)):
        raise ValueError(f"Column '{col_name}' must contain integer values; found fractional values.")
    return pd.Series(np.round(arr).astype(np.int64), index=series.index)


def validate_inference_dataframe(df: pd.DataFrame, require_votes: bool = True) -> pd.DataFrame:
    """Validate and normalize incoming records before feature transformation.

    Enforces:
    - Non-empty DataFrame without duplicate column names
    - Presence of all required schema columns
    - Geographic bounds: Latitude in [-90, 90], Longitude in [-180, 180]
    - Non-negative integer validation for `Country Code` and `Votes` (when required)
    - Integer `Price range` in {1, 2, 3, 4} and non-negative `Average Cost for two`
    - Non-empty `City` and `Currency` strings
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame for inference, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Input DataFrame is empty; at least one restaurant row is required.")
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Input DataFrame contains duplicate column name(s): {dups}")

    validated = df.copy().reset_index(drop=True)

    missing_required = [c for c in REQUIRED_BASE_COLUMNS if c not in validated.columns]
    if require_votes and "Votes" not in validated.columns:
        missing_required.append("Votes")
    if missing_required:
        raise ValueError(
            f"Missing required inference column(s): {missing_required}. "
            f"Required columns: {list(REQUIRED_BASE_COLUMNS) + (['Votes'] if require_votes else [])}"
        )

    for col, default_val in OPTIONAL_TEXT_COLUMNS.items():
        if col not in validated.columns:
            validated[col] = default_val
        else:
            validated[col] = validated[col].fillna(default_val)

    # Validate required numeric columns (allow NaN in Longitude/Latitude/Average Cost for two, which get imputed)
    nullable_numeric = {"Longitude", "Latitude", "Average Cost for two"}
    for col in REQUIRED_NUMERIC_COLUMNS:
        raw_series = validated[col]
        if pd.api.types.is_bool_dtype(raw_series) or raw_series.apply(lambda v: isinstance(v, bool)).any():
            raise ValueError(f"Column '{col}' must be numeric, got boolean values.")
        coerced = pd.to_numeric(raw_series, errors="coerce")
        bad_parse = raw_series.notna() & coerced.isna()
        if bad_parse.any():
            raise ValueError(f"Column '{col}' contains non-numeric value(s): {raw_series[bad_parse].tolist()}")
        if col not in nullable_numeric and coerced.isna().any():
            raise ValueError(f"Column '{col}' cannot contain missing/NaN values.")
        non_null = coerced.dropna().to_numpy(dtype=float)
        if not np.all(np.isfinite(non_null)):
            raise ValueError(f"Column '{col}' contains non-finite (inf/-inf) values.")
        validated[col] = coerced

    # Strict non-negative integer check for Country Code
    validated["Country Code"] = _validate_nonneg_int_column(validated["Country Code"], "Country Code")

    # Geographic coordinate bounds (0.0 is allowed as sentinel missingness, which clean_raw_dataset imputes)
    valid_lat = validated["Latitude"].dropna()
    if ((valid_lat < -90.0) | (valid_lat > 90.0)).any():
        bad_lats = valid_lat[(valid_lat < -90.0) | (valid_lat > 90.0)].tolist()
        raise ValueError(f"Column 'Latitude' values must lie within [-90, 90]; found {bad_lats}")
    valid_lon = validated["Longitude"].dropna()
    if ((valid_lon < -180.0) | (valid_lon > 180.0)).any():
        bad_lons = valid_lon[(valid_lon < -180.0) | (valid_lon > 180.0)].tolist()
        raise ValueError(f"Column 'Longitude' values must lie within [-180, 180]; found {bad_lons}")

    # Non-negative Average Cost for two (0 is allowed as sentinel missingness)
    valid_cost = validated["Average Cost for two"].dropna()
    if (valid_cost < 0).any():
        raise ValueError("Column 'Average Cost for two' cannot contain negative values.")

    # Price range must be integer in {1, 2, 3, 4}
    validated["Price range"] = _validate_nonneg_int_column(validated["Price range"], "Price range")
    if not validated["Price range"].isin([1, 2, 3, 4]).all():
        bad_pr = validated.loc[~validated["Price range"].isin([1, 2, 3, 4]), "Price range"].tolist()
        raise ValueError(f"Column 'Price range' must be in {{1, 2, 3, 4}}; found {bad_pr}")

    if require_votes:
        validated["Votes"] = _validate_nonneg_int_column(
            validated["Votes"],
            "Votes",
            zero_error_hint=(
                "For pre-launch restaurants without Votes, use the cold-start pipeline "
                "('models/best_coldstart_pipeline.joblib')."
            ),
        )
    elif "Votes" not in validated.columns:
        validated["Votes"] = 0
    else:
        validated["Votes"] = pd.to_numeric(validated["Votes"], errors="coerce").fillna(0)

    # Validate non-empty strings for key nominal fields
    for col in ("City", "Currency"):
        if validated[col].isna().any() or (validated[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Column '{col}' cannot contain missing or empty string values.")

    return validated


@dataclass
class RestaurantRatingPipeline:
    """Self-contained inference wrapper pairing a fitted feature engineer and regression model."""

    feature_engineer: RestaurantFeatureEngineer
    model: Any
    model_name: str
    clip_min: float = 0.0
    clip_max: float = 4.9
    track: str = "unspecified"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def include_votes(self) -> bool:
        return bool(self.feature_engineer.include_votes)

    def compatibility_report(self) -> dict[str, Any]:
        """Inspect artifact schema, feature schema, and runtime library versions."""
        runtime_env = collect_environment_metadata(self.model)
        artifact_env = self.metadata.get("environment") or {}
        warnings_list: list[str] = []
        critical_list: list[str] = []

        art_schema = self.metadata.get("artifact_schema_version") or artifact_env.get("artifact_schema_version")
        if art_schema is None:
            warnings_list.append("Artifact lacks explicit 'artifact_schema_version' metadata (legacy artifact).")
        elif art_schema != ARTIFACT_SCHEMA_VERSION:
            critical_list.append(
                f"Artifact schema version {art_schema!r} != runtime {ARTIFACT_SCHEMA_VERSION!r}."
            )

        feat_schema = self.metadata.get("feature_schema_version") or artifact_env.get("feature_schema_version")
        if feat_schema is not None and feat_schema != FEATURE_SCHEMA_VERSION:
            critical_list.append(
                f"Feature schema version {feat_schema!r} != runtime {FEATURE_SCHEMA_VERSION!r}."
            )

        if not hasattr(self.feature_engineer, "feature_names_out_"):
            critical_list.append("Feature engineer is missing 'feature_names_out_' attribute.")

        art_py = artifact_env.get("python_version")
        run_py = runtime_env["python_version"]
        if art_py and art_py != run_py:
            warnings_list.append(
                f"Artifact built on Python {art_py}, running on Python {run_py}."
            )

        art_pkgs = artifact_env.get("packages") or {}
        run_pkgs = runtime_env["packages"]
        check_pkgs = list(TRACKED_CORE_PACKAGES)
        model_pkg = _infer_model_package(self.model)
        if model_pkg and model_pkg not in check_pkgs:
            check_pkgs.append(model_pkg)

        for pkg in check_pkgs:
            if pkg not in art_pkgs:
                continue
            if pkg not in run_pkgs:
                critical_list.append(f"Required model library '{pkg}' (built with {art_pkgs[pkg]}) is not installed.")
                continue
            art_mm = _major_minor(art_pkgs[pkg])
            run_mm = _major_minor(run_pkgs[pkg])
            if art_mm is not None and run_mm is not None:
                if art_mm[0] != run_mm[0]:
                    critical_list.append(
                        f"Major version mismatch for '{pkg}': artifact={art_pkgs[pkg]}, runtime={run_pkgs[pkg]}."
                    )
                elif art_mm != run_mm:
                    warnings_list.append(
                        f"Minor version difference for '{pkg}': artifact={art_pkgs[pkg]}, runtime={run_pkgs[pkg]}."
                    )

        return {
            "compatible": len(critical_list) == 0,
            "warnings": warnings_list,
            "critical_mismatches": critical_list,
            "artifact_env": artifact_env,
            "runtime_env": runtime_env,
        }

    def _warn_on_unfamiliar_categories(self, cleaned: pd.DataFrame) -> None:
        fe = self.feature_engineer
        known_currencies = getattr(fe, "known_currencies_", None)
        if known_currencies is None and hasattr(fe, "curr_log_cost_stats_"):
            known_currencies = set(fe.curr_log_cost_stats_.index.astype(str))
        if known_currencies:
            unseen_curr = sorted(set(cleaned["Currency"].astype(str)) - set(known_currencies))
            if unseen_curr:
                warnings.warn(
                    f"Unfamiliar Currency value(s) {unseen_curr}; applying currency-independent "
                    "Price range fallback with cost_unavailable=1.",
                    UserWarning,
                    stacklevel=3,
                )

        known_cities = getattr(fe, "known_cities_", None)
        if known_cities is None and hasattr(fe, "city_coord_meds_"):
            known_cities = {f"{cc}::{city}" for cc, city in fe.city_coord_meds_.index}
        if known_cities:
            cc_city_vals = set(_country_city_keys(cleaned).astype(str))
            unseen_cities = sorted(cc_city_vals - set(known_cities))
            if unseen_cities:
                warnings.warn(
                    f"Unfamiliar (Country Code, City) pair(s) {unseen_cities[:5]}; "
                    "falling back to country/global baselines and TargetEncoder smoothing.",
                    UserWarning,
                    stacklevel=3,
                )

        known_cuisines = getattr(fe, "known_cuisines_", None)
        if known_cuisines:
            incoming_cuisines = {
                c
                for row in _parse_cuisines_series(cleaned["Cuisines"])
                for c in row
                if c != "Unknown"
            }
            unseen_cuisines = sorted(incoming_cuisines - set(known_cuisines))
            if unseen_cuisines:
                warnings.warn(
                    f"Unfamiliar cuisine(s) {unseen_cuisines[:5]}; unseen cuisines receive "
                    "zero top-K cuisine indicators and smoothed TargetEncoder fallback.",
                    UserWarning,
                    stacklevel=3,
                )

    def predict(self, df: pd.DataFrame, warn_unseen: bool = True) -> np.ndarray:
        """Validate incoming restaurant rows, engineer features, and return bounded predictions."""
        validated = validate_inference_dataframe(df, require_votes=self.include_votes)
        cleaned, _ = clean_raw_dataset(validated, drop_qa_rows=False)
        if warn_unseen:
            self._warn_on_unfamiliar_categories(cleaned)
        X_feat = self.feature_engineer.transform(cleaned)
        expected_cols = list(getattr(self.feature_engineer, "feature_names_out_", X_feat.columns))
        if list(X_feat.columns) != expected_cols:
            raise RuntimeError(
                "Transformed feature schema does not match fitted feature_names_out_ "
                f"(got {len(X_feat.columns)} cols, expected {len(expected_cols)})."
            )
        if np.isnan(X_feat.to_numpy(dtype=float)).any():
            raise RuntimeError("Transformed feature matrix unexpectedly contains NaN values.")
        preds = np.asarray(self.model.predict(X_feat), dtype=float).ravel()
        preds = np.clip(preds, self.clip_min, self.clip_max)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("Model produced non-finite predictions.")
        return preds

    def predict_with_details(self, df: pd.DataFrame, warn_unseen: bool = True) -> pd.DataFrame:
        """Return restaurant metadata alongside predicted score and descriptive rating tier."""
        preds = self.predict(df, warn_unseen=warn_unseen)
        out = pd.DataFrame({
            "Restaurant Name": df["Restaurant Name"].values if "Restaurant Name" in df.columns else "Unknown",
            "City": df["City"].values,
            "Price range": df["Price range"].values,
            "Predicted Rating": np.round(preds, 3),
            "Predicted Tier": [rating_tier_from_score(float(p)) for p in preds],
        })
        return out


def load_pipeline(model_path: str | Path, strict_compatibility: bool = False) -> RestaurantRatingPipeline:
    """Load a serialized RestaurantRatingPipeline artifact and validate runtime compatibility."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved pipeline artifact not found at: {path}")
    payload = joblib.load(path)
    if isinstance(payload, RestaurantRatingPipeline):
        pipeline = payload
    elif hasattr(payload, "feature_engineer") and hasattr(payload, "model"):
        pipeline = RestaurantRatingPipeline(
            feature_engineer=payload.feature_engineer,
            model=payload.model,
            model_name=str(getattr(payload, "model_name", "Unknown")),
            clip_min=float(getattr(payload, "clip_min", 0.0)),
            clip_max=float(getattr(payload, "clip_max", 4.9)),
            track=str(getattr(payload, "track", "unspecified")),
            metadata=dict(getattr(payload, "metadata", {})),
        )
    elif isinstance(payload, dict) and "feature_engineer" in payload and "model" in payload:
        pipeline = RestaurantRatingPipeline(
            feature_engineer=payload["feature_engineer"],
            model=payload["model"],
            model_name=str(payload.get("model_name", "Unknown")),
            clip_min=float(payload.get("clip_min", 0.0)),
            clip_max=float(payload.get("clip_max", 4.9)),
            track=str(payload.get("track", "unspecified")),
            metadata=payload.get("metadata", {}),
        )
    else:
        raise ValueError(f"Unrecognized pipeline artifact structure in {path}")

    compat = pipeline.compatibility_report()
    if strict_compatibility and not compat["compatible"]:
        raise RuntimeError(
            f"Artifact {path} failed strict compatibility checks: {compat['critical_mismatches']}"
        )
    if not compat["compatible"]:
        warnings.warn(
            f"Artifact {path} compatibility critical issue(s): {compat['critical_mismatches']}",
            UserWarning,
            stacklevel=2,
        )
    for msg in compat["warnings"]:
        warnings.warn(f"Artifact {path} compatibility notice: {msg}", UserWarning, stacklevel=2)
    return pipeline


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run inference with a saved restaurant rating pipeline.")
    parser.add_argument("--model", type=Path, default=project_root / "models" / "best_rated_pipeline.joblib")
    parser.add_argument("--input-json", type=str, default=None, help="JSON list of restaurant dicts.")
    args = parser.parse_args()

    pipeline = load_pipeline(args.model)
    if args.input_json:
        records = json.loads(args.input_json)
        sample_df = pd.DataFrame(records)
    else:
        sample_df = pd.DataFrame([
            {
                "Restaurant Name": "Bistro Meridian",
                "Country Code": 1,
                "City": "New Delhi",
                "Locality": "Khan Market",
                "Address": "14 Khan Market, New Delhi",
                "Longitude": 77.227,
                "Latitude": 28.600,
                "Cuisines": "Continental, Italian",
                "Average Cost for two": 1800,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "Yes",
                "Has Online delivery": "No",
                "Is delivering now": "No",
                "Price range": 3,
                "Votes": 240,
            },
            {
                "Restaurant Name": "Unseen Tokyo Ramen",
                "Country Code": 392,
                "City": "Tokyo",
                "Locality": "Shibuya",
                "Address": "Shibuya Crossing",
                "Longitude": 139.7016,
                "Latitude": 35.6595,
                "Cuisines": "Japanese, Ramen",
                "Average Cost for two": 0,
                "Currency": "Japanese Yen(JPY)",
                "Has Table booking": "No",
                "Has Online delivery": "No",
                "Is delivering now": "No",
                "Price range": 2,
                "Votes": 85,
            },
        ])
    result = pipeline.predict_with_details(sample_df)
    print(f"Loaded '{pipeline.model_name}' (include_votes={pipeline.include_votes}):")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
