"""Validated inference interface for saved restaurant rating prediction pipelines."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from src.monitoring import monitor_inference_batch
from src.preprocessing import (
    RestaurantFeatureEngineer,
    _country_city_keys,
    _parse_cuisines_series,
    clean_raw_dataset,
)

ARTIFACT_SCHEMA_VERSION = "2.0.0"
FEATURE_SCHEMA_VERSION = "2.0.0"
VALID_COMPATIBILITY_POLICIES = frozenset({"warn", "fail_on_minor", "strict"})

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


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex-encoded SHA-256 checksum of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_feature_schema_fingerprint(feature_names: Iterable[str]) -> str:
    """Compute a deterministic SHA-256 fingerprint of ordered feature column names."""
    payload = json.dumps([str(c) for c in feature_names], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sanitize_model_params(model: Any) -> dict[str, Any]:
    """Extract JSON-serializable model configuration parameters when available."""
    if model is None or not hasattr(model, "get_params"):
        return {}
    try:
        raw_params = model.get_params(deep=False)
    except Exception:
        return {}
    clean: dict[str, Any] = {}
    for k, v in raw_params.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[str(k)] = v
        elif isinstance(v, (list, tuple)):
            clean[str(k)] = [x if isinstance(x, (str, int, float, bool)) or x is None else str(x) for x in v]
        else:
            clean[str(k)] = str(v)
    return clean


def verify_artifact_checksum(
    model_path: Path,
    manifest_path: str | Path | None = None,
    expected_sha256: str | None = None,
    require_trusted_manifest: bool = False,
) -> dict[str, Any]:
    """Verify SHA-256 checksum BEFORE joblib.load() deserialization.

    Integrity vs. Authenticity Policy:
    Joblib uses Python pickle serialization, which can execute arbitrary code when loading
    untrusted files. Checking against `models/manifest.json` provides checksum-based integrity
    verification (confirming the artifact matches the manifest) rather than cryptographic proof
    of publisher authenticity (which would require signing the manifest or storing its expected
    hash in a separately trusted location).
    """
    actual_sha = compute_file_sha256(model_path)

    if expected_sha256 is not None:
        if actual_sha.lower() != expected_sha256.strip().lower():
            raise ValueError(
                f"SHA-256 checksum mismatch for {model_path} BEFORE deserialization: "
                f"expected {expected_sha256}, got {actual_sha}."
            )
        return {"verified": True, "source": "explicit_sha256", "sha256": actual_sha}

    resolved_manifest = Path(manifest_path) if manifest_path is not None else model_path.parent / "manifest.json"
    if resolved_manifest.exists():
        manifest_data = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        artifacts = manifest_data.get("artifacts", {})
        entry = artifacts.get(model_path.name)
        if entry is not None:
            manifest_sha = str(entry.get("sha256", "")).strip().lower()
            if not manifest_sha or actual_sha.lower() != manifest_sha:
                raise ValueError(
                    f"SHA-256 checksum mismatch against trusted manifest {resolved_manifest} "
                    f"for {model_path.name} BEFORE deserialization: expected {manifest_sha}, got {actual_sha}."
                )
            return {
                "verified": True,
                "source": str(resolved_manifest),
                "sha256": actual_sha,
            }

    if require_trusted_manifest:
        raise RuntimeError(
            f"Trusted checksum verification required before joblib deserialization, but no "
            f"manifest entry or expected_sha256 was found for {model_path}."
        )

    warnings.warn(
        f"Loading joblib artifact '{model_path.name}' without a verified manifest checksum. "
        "Trusted-Source Policy: joblib uses pickle and must NEVER be used on untrusted files.",
        UserWarning,
        stacklevel=3,
    )
    return {"verified": False, "source": None, "sha256": actual_sha}


def collect_environment_metadata(model: Any = None) -> dict[str, Any]:
    """Capture full Python/package versions and model configuration for compatibility checks."""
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
        meta["model_params"] = sanitize_model_params(model)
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


def _contains_boolean_values(series: pd.Series) -> bool:
    """Detect Python and NumPy booleans before pandas coerces them to 0/1."""
    return pd.api.types.is_bool_dtype(series) or bool(
        series.map(lambda value: isinstance(value, (bool, np.bool_))).any()
    )


def _validate_nonneg_int_column(series: pd.Series, col_name: str, zero_error_hint: str = "") -> pd.Series:
    if _contains_boolean_values(series):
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
        if _contains_boolean_values(raw_series):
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
        """Inspect artifact schema, feature fingerprint, and full Python/library versions."""
        runtime_env = collect_environment_metadata(self.model)
        artifact_env = self.metadata.get("environment") or {}
        warnings_list: list[str] = []
        info_notices: list[str] = []
        critical_list: list[str] = []
        minor_mismatches: list[str] = []
        patch_mismatches: list[str] = []

        art_schema = self.metadata.get("artifact_schema_version") or artifact_env.get("artifact_schema_version")
        if art_schema is None:
            critical_list.append("Artifact lacks required 'artifact_schema_version' metadata.")
        elif art_schema != ARTIFACT_SCHEMA_VERSION:
            critical_list.append(
                f"Artifact schema version {art_schema!r} != runtime {ARTIFACT_SCHEMA_VERSION!r}."
            )

        feat_schema = self.metadata.get("feature_schema_version") or artifact_env.get("feature_schema_version")
        if feat_schema is None:
            critical_list.append("Artifact lacks required 'feature_schema_version' metadata.")
        elif feat_schema != FEATURE_SCHEMA_VERSION:
            critical_list.append(
                f"Feature schema version {feat_schema!r} != runtime {FEATURE_SCHEMA_VERSION!r}."
            )

        if not hasattr(self.feature_engineer, "feature_names_out_"):
            critical_list.append("Feature engineer is missing 'feature_names_out_' attribute.")
        else:
            expected_fp = self.metadata.get("feature_schema_fingerprint")
            actual_fp = compute_feature_schema_fingerprint(self.feature_engineer.feature_names_out_)
            if expected_fp is None:
                critical_list.append("Artifact lacks required 'feature_schema_fingerprint' metadata.")
            elif expected_fp != actual_fp:
                critical_list.append(
                    f"Feature schema fingerprint mismatch: expected {expected_fp[:12]}, got {actual_fp[:12]}."
                )

        art_model_cls = artifact_env.get("model_class")
        run_model_cls = type(self.model).__name__
        if art_model_cls is None:
            critical_list.append("Artifact metadata missing required 'model_class'.")
        elif art_model_cls != run_model_cls:
            critical_list.append(
                f"Model class mismatch: artifact={art_model_cls!r}, runtime={run_model_cls!r}."
            )

        art_py = artifact_env.get("python_version")
        run_py = runtime_env["python_version"]
        if art_py is None:
            critical_list.append("Artifact metadata missing required 'python_version'.")
        elif art_py != run_py:
            msg = f"Artifact built on Python {art_py}, running on Python {run_py}."
            warnings_list.append(msg)
            minor_mismatches.append(msg)
        else:
            art_py_full = artifact_env.get("python_full")
            run_py_full = runtime_env["python_full"]
            if art_py_full and art_py_full != run_py_full:
                msg = f"Python patch version difference: artifact={art_py_full}, runtime={run_py_full}."
                info_notices.append(msg)
                patch_mismatches.append(msg)

        art_pkgs = artifact_env.get("packages") or {}
        run_pkgs = runtime_env["packages"]
        check_pkgs = list(TRACKED_CORE_PACKAGES)
        model_pkg = _infer_model_package(self.model)
        if model_pkg and model_pkg not in check_pkgs:
            check_pkgs.append(model_pkg)

        for pkg in check_pkgs:
            if pkg not in art_pkgs:
                critical_list.append(f"Artifact metadata missing required package version for '{pkg}'.")
                continue
            if pkg not in run_pkgs:
                critical_list.append(f"Required model library '{pkg}' (built with {art_pkgs[pkg]}) is not installed.")
                continue
            art_ver = str(art_pkgs[pkg])
            run_ver = str(run_pkgs[pkg])
            art_mm = _major_minor(art_ver)
            run_mm = _major_minor(run_ver)
            if art_mm is not None and run_mm is not None:
                if art_mm[0] != run_mm[0]:
                    critical_list.append(
                        f"Major version mismatch for '{pkg}': artifact={art_ver}, runtime={run_ver}."
                    )
                elif art_mm != run_mm:
                    msg = f"Minor version difference for '{pkg}': artifact={art_ver}, runtime={run_ver}."
                    warnings_list.append(msg)
                    minor_mismatches.append(msg)
                elif art_ver != run_ver:
                    msg = f"Patch version difference for '{pkg}': artifact={art_ver}, runtime={run_ver}."
                    warnings_list.append(msg)
                    patch_mismatches.append(msg)

        return {
            "compatible": len(critical_list) == 0,
            "strictly_compatible": len(critical_list) == 0 and len(minor_mismatches) == 0 and len(patch_mismatches) == 0,
            "warnings": warnings_list,
            "info_notices": info_notices,
            "critical_mismatches": critical_list,
            "minor_mismatches": minor_mismatches,
            "patch_mismatches": patch_mismatches,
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

    def predict_and_monitor(
        self,
        df: pd.DataFrame,
        warn_unseen: bool = True,
        log_path: str | Path | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run inference and emit a monitoring telemetry report with drift checks."""
        t0 = time.perf_counter()
        preds = self.predict(df, warn_unseen=warn_unseen)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        report = monitor_inference_batch(
            df_raw=df,
            preds=preds,
            latency_ms=latency_ms,
            baseline=self.metadata.get("monitoring_baseline"),
            log_path=log_path,
        )
        return preds, report

    def input_support_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag unfamiliar categories and missing inputs without claiming calibrated uncertainty."""
        validated = validate_inference_dataframe(df, require_votes=self.include_votes)
        cleaned, _ = clean_raw_dataset(validated, drop_qa_rows=False)
        fe = self.feature_engineer

        known_cities = set(getattr(fe, "known_cities_", set()))
        city_keys = _country_city_keys(cleaned).astype(str)
        unseen_city = ~city_keys.isin(known_cities) if known_cities else pd.Series(False, index=cleaned.index)

        known_currencies = set(getattr(fe, "known_currencies_", set()))
        unseen_currency = (
            ~cleaned["Currency"].astype(str).isin(known_currencies)
            if known_currencies else pd.Series(False, index=cleaned.index)
        )

        known_cuisines = set(getattr(fe, "known_cuisines_", set()))
        parsed = _parse_cuisines_series(cleaned["Cuisines"])
        unseen_cuisine_count = [
            sum(1 for cuisine in row if cuisine != "Unknown" and known_cuisines and cuisine not in known_cuisines)
            for row in parsed
        ]
        coordinates_missing = cleaned["has_valid_coords"].to_numpy(dtype=float) == 0.0
        cost_missing = cleaned["cost_was_missing"].to_numpy(dtype=float) == 1.0
        rows = []
        for i in range(len(cleaned)):
            flags = {
                "unseen_city": bool(unseen_city.iloc[i]),
                "unseen_currency": bool(unseen_currency.iloc[i]),
                "unseen_cuisine_count": int(unseen_cuisine_count[i]),
                "coordinates_missing": bool(coordinates_missing[i]),
                "cost_missing": bool(cost_missing[i]),
            }
            gaps = (
                int(flags["unseen_city"])
                + int(flags["unseen_currency"])
                + int(flags["unseen_cuisine_count"] > 0)
                + int(flags["coordinates_missing"])
                + int(flags["cost_missing"])
            )
            flags["support_gap_count"] = gaps
            flags["support_status"] = (
                "supported" if gaps == 0 else
                "needs_review" if gaps == 1 else
                "multiple_support_gaps"
            )
            rows.append(flags)
        return pd.DataFrame(rows, index=df.index)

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


def load_pipeline(
    model_path: str | Path,
    strict_compatibility: bool = False,
    compatibility_policy: str = "warn",
    expected_sha256: str | None = None,
    manifest_path: str | Path | None = None,
    require_trusted_manifest: bool = False,
) -> RestaurantRatingPipeline:
    """Verify trusted SHA-256 checksum, load a serialized pipeline, and check runtime compatibility."""
    if compatibility_policy not in VALID_COMPATIBILITY_POLICIES:
        raise ValueError(
            f"Unsupported compatibility_policy {compatibility_policy!r}; "
            f"choose from {sorted(VALID_COMPATIBILITY_POLICIES)}."
        )
    effective_policy = "strict" if strict_compatibility else compatibility_policy

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved pipeline artifact not found at: {path}")

    checksum_info = verify_artifact_checksum(
        model_path=path,
        manifest_path=manifest_path,
        expected_sha256=expected_sha256,
        require_trusted_manifest=require_trusted_manifest,
    )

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
    compat["checksum_verification"] = checksum_info

    if effective_policy == "strict":
        blocking = compat["critical_mismatches"] + compat["minor_mismatches"] + compat["patch_mismatches"]
        if blocking:
            raise RuntimeError(f"Artifact {path} failed strict compatibility checks: {blocking}")
    elif effective_policy == "fail_on_minor":
        blocking = compat["critical_mismatches"] + compat["minor_mismatches"]
        if blocking:
            raise RuntimeError(f"Artifact {path} failed fail_on_minor compatibility checks: {blocking}")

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
