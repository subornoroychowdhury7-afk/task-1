"""Leakage-free data auditing, cleaning, and feature engineering for Restaurant Rating Prediction."""

from __future__ import annotations

import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

QA_DUMMY_RESTAURANT_IDS = frozenset({18419884})
KNOWN_QA_SIGNATURES: tuple[dict[str, Any], ...] = (
    {
        "Restaurant ID": 18419884,
        "Restaurant Name": "Test Restaruants for Medio",
        "Address": "Test address, East of Kailash, New Delhi",
        "Latitude": 35.0,
        "Longitude": 34.0,
    },
)
LEAKAGE_COLUMNS = ("Rating color", "Rating text")
CONSTANT_COLUMNS = ("Switch to order menu",)
IDENTIFIER_COLUMNS = ("Restaurant ID", "Locality Verbose")
BINARY_YN_COLUMNS = ("Has Table booking", "Has Online delivery", "Is delivering now")
VALID_TRUE_TOKENS = frozenset({"yes", "1", "true"})
VALID_FALSE_TOKENS = frozenset({"no", "0", "false"})
EXPECTED_RATING_COLORS = frozenset({"Dark Green", "Green", "Yellow", "Orange", "White", "Red"})
EXPECTED_RATING_TEXTS = frozenset({"Excellent", "Very Good", "Good", "Average", "Poor", "Not rated"})

EXPECTED_RAW_COLUMNS = (
    "Restaurant ID",
    "Restaurant Name",
    "Country Code",
    "City",
    "Address",
    "Locality",
    "Locality Verbose",
    "Longitude",
    "Latitude",
    "Cuisines",
    "Average Cost for two",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Switch to order menu",
    "Price range",
    "Aggregate rating",
    "Rating color",
    "Rating text",
    "Votes",
)

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class AuditSummary:
    """Summary of deterministic cleaning actions performed on raw data."""

    raw_rows: int
    qa_rows_removed: int
    clean_rows: int
    zero_coord_rows: int
    zero_cost_rows: int
    missing_cuisine_rows: int
    qa_manual_review_rows: int = 0


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load Dataset .csv with UTF-8-SIG handling to strip the BOM cleanly."""
    path = Path(csv_path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing_cols = [c for c in EXPECTED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset at {path} is missing expected columns: {missing_cols}")
    return df


def normalize_restaurant_name(series: pd.Series) -> pd.Series:
    """Normalize restaurant names (Unicode NFKC, casefold, punctuation/whitespace) as a brand-proxy group key.

    Missing or punctuation-only names receive unique row-level keys so unrelated
    unknown-name restaurants are never merged into a single artificial group.
    """
    out: list[str] = []
    for pos, val in enumerate(series.tolist()):
        if pd.isna(val):
            out.append(f"__unknown_row_{pos}__")
            continue
        s = unicodedata.normalize("NFKC", str(val)).casefold()
        s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE).replace("_", " ").strip()
        s = re.sub(r"\s+", " ", s)
        out.append(s if s else f"__unknown_row_{pos}__")

    return pd.Series(out, index=series.index, dtype=object)


def inspect_largest_restaurant_name_groups(df: pd.DataFrame, top_n: int = 10) -> list[dict[str, Any]]:
    """Summarize the largest normalized restaurant-name groups for manual inspection."""
    norm_names = normalize_restaurant_name(df["Restaurant Name"])
    tmp = pd.DataFrame({
        "norm_name": norm_names,
        "raw_name": df["Restaurant Name"].astype(str),
        "city": df["City"].astype(str) if "City" in df.columns else "Unknown",
    })
    counts = tmp["norm_name"].value_counts().head(top_n)
    groups = []
    for norm_name, cnt in counts.items():
        sub = tmp[tmp["norm_name"] == norm_name]
        groups.append({
            "normalized_name": str(norm_name),
            "outlet_count": int(cnt),
            "distinct_cities": int(sub["city"].nunique()),
            "raw_variants": sorted(sub["raw_name"].unique().tolist())[:5],
        })
    return groups


def _normalize_binary_flag(series: pd.Series, col_name: str = "binary_flag") -> np.ndarray:
    """Strictly convert Yes/No, 1/0, or bool flags into integer 0/1; reject invalid values."""
    if series.isna().any():
        raise ValueError(f"Column '{col_name}' contains missing/NaN values where a binary Yes/No flag is required.")
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        invalid_mask = np.isnan(arr) | ~np.isin(arr, [0.0, 1.0])
        if invalid_mask.any():
            bad_vals = series[invalid_mask].unique().tolist()[:5]
            raise ValueError(f"Column '{col_name}' contains invalid numeric binary flag(s): {bad_vals}")
        return arr.astype(int)

    tokens = series.astype(str).str.strip().str.lower()
    valid_tokens = VALID_TRUE_TOKENS | VALID_FALSE_TOKENS
    invalid_mask = ~tokens.isin(valid_tokens)
    if invalid_mask.any():
        bad_vals = series[invalid_mask].unique().tolist()[:5]
        raise ValueError(
            f"Column '{col_name}' contains invalid binary value(s): {bad_vals}. "
            f"Expected one of {sorted(valid_tokens)}."
        )
    return tokens.isin(VALID_TRUE_TOKENS).astype(int).to_numpy()


def validate_raw_training_dataframe(df: pd.DataFrame, require_target: bool = True) -> dict[str, Any]:
    """Strictly validate raw dataset schema, types, binary categories, and bounds prior to cleaning.

    Distinguishes documented source anomalies (sentinel 0.0 coords, <=0 cost, missing Cuisines)
    from invalid inputs (missing columns, invalid binary categories like 'Maybe', out-of-range
    ratings/votes/price range/coordinates) and returns a structured pre-cleaning audit report.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Raw dataset is empty.")
    if df.columns.duplicated().any():
        raise ValueError(f"Raw dataset contains duplicate column(s): {df.columns[df.columns.duplicated()].tolist()}")

    required_cols = list(EXPECTED_RAW_COLUMNS) if require_target else [
        c for c in EXPECTED_RAW_COLUMNS if c not in ("Aggregate rating", "Rating color", "Rating text")
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Raw dataset is missing required column(s): {missing_cols}")

    # Strict validation of binary Yes/No columns
    for col in BINARY_YN_COLUMNS:
        _normalize_binary_flag(df[col], col_name=col)

    unexpected_categories: dict[str, list[str]] = {}
    if "Switch to order menu" in df.columns:
        _normalize_binary_flag(df["Switch to order menu"], col_name="Switch to order menu")
        non_no = sorted(set(df["Switch to order menu"].astype(str).str.strip()) - {"No"})
        if non_no:
            unexpected_categories["Switch to order menu"] = non_no

    # Numeric validations
    for int_col in ("Country Code", "Votes", "Price range"):
        raw = df[int_col]
        if pd.api.types.is_bool_dtype(raw) or raw.apply(lambda v: isinstance(v, bool)).any():
            raise ValueError(f"Column '{int_col}' must be integer numeric, got boolean.")
        coerced = pd.to_numeric(raw, errors="coerce")
        if coerced.isna().any():
            raise ValueError(f"Column '{int_col}' contains missing or non-numeric values.")
        arr = coerced.to_numpy(dtype=float)
        if not np.all(np.isfinite(arr)) or (arr < 0).any() or not np.all(np.isclose(arr, np.round(arr), atol=1e-9)):
            raise ValueError(f"Column '{int_col}' must contain non-negative finite integers.")

    pr_vals = pd.to_numeric(df["Price range"], errors="coerce")
    if not pr_vals.isin([1, 2, 3, 4]).all():
        bad_pr = sorted(pr_vals[~pr_vals.isin([1, 2, 3, 4])].unique().tolist())
        raise ValueError(f"Column 'Price range' must be in {{1, 2, 3, 4}}; found {bad_pr}")

    # Coordinate bounds (allowing 0.0 / NaN as documented source anomalies)
    lat = pd.to_numeric(df["Latitude"], errors="coerce")
    lon = pd.to_numeric(df["Longitude"], errors="coerce")
    if (df["Latitude"].notna() & lat.isna()).any() or (df["Longitude"].notna() & lon.isna()).any():
        raise ValueError("Coordinate columns ('Latitude'/'Longitude') contain non-numeric strings.")
    valid_lat = lat.dropna()
    valid_lon = lon.dropna()
    if ((valid_lat < -90.0) | (valid_lat > 90.0)).any():
        raise ValueError("Column 'Latitude' contains values outside [-90, 90].")
    if ((valid_lon < -180.0) | (valid_lon > 180.0)).any():
        raise ValueError("Column 'Longitude' contains values outside [-180, 180].")

    # Target rating bounds (align with model contract: max 4.9)
    target_stats: dict[str, float] = {}
    if require_target:
        rating = pd.to_numeric(df["Aggregate rating"], errors="coerce")
        if rating.isna().any() or not np.all(np.isfinite(rating.to_numpy(dtype=float))):
            raise ValueError("Target 'Aggregate rating' contains missing or non-finite values.")
        if ((rating < 0.0) | (rating > 4.9)).any():
            raise ValueError(
                f"Target 'Aggregate rating' must lie within [0.0, 4.9]; "
                f"found min={rating.min()}, max={rating.max()}."
            )
        target_stats = {
            "min": float(rating.min()),
            "max": float(rating.max()),
            "mean": float(rating.mean()),
            "zero_rate_pct": float((rating == 0.0).mean() * 100.0),
        }

        if "Rating color" in df.columns:
            bad_colors = sorted(set(df["Rating color"].dropna().astype(str)) - EXPECTED_RATING_COLORS)
            if bad_colors:
                unexpected_categories["Rating color"] = bad_colors
        if "Rating text" in df.columns:
            bad_texts = sorted(set(df["Rating text"].dropna().astype(str)) - EXPECTED_RATING_TEXTS)
            if bad_texts:
                unexpected_categories["Rating text"] = bad_texts

    if unexpected_categories:
        warnings.warn(
            f"Unexpected categories detected during raw audit: {unexpected_categories}",
            UserWarning,
            stacklevel=2,
        )

    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 4)
        for col in df.columns
        if df[col].isna().any()
    }
    # Cost validation: reject boolean values, malformed strings, and non-finite values
    cost_raw = df["Average Cost for two"]
    if pd.api.types.is_bool_dtype(cost_raw) or cost_raw.apply(lambda v: isinstance(v, (bool, np.bool_))).any():
        raise ValueError("Column 'Average Cost for two' must be numeric, got boolean.")
    cost_coerced = pd.to_numeric(cost_raw, errors="coerce")
    # Check for non-numeric strings that became NaN but original was not NaN
    non_numeric_mask = cost_raw.notna() & cost_coerced.isna()
    if non_numeric_mask.any():
        bad_vals = cost_raw[non_numeric_mask].unique().tolist()[:5]
        raise ValueError(f"Column 'Average Cost for two' contains non-numeric value(s): {bad_vals}")
    # Check for infinite values
    if np.isinf(cost_coerced).any():
        raise ValueError("Column 'Average Cost for two' contains infinite values.")
    cost = cost_coerced
    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "missing_value_pct_by_col": missing_pct,
        "documented_anomalies": {
            "zero_or_na_coord_rows": int((lat.isna() | lon.isna() | (lat == 0) | (lon == 0)).sum()),
            "zero_or_na_cost_rows": int((cost.isna() | (cost <= 0)).sum()),
            "missing_cuisine_rows": int((df["Cuisines"].isna() | (df["Cuisines"].astype(str).str.strip() == "")).sum()),
        },
        "unexpected_categories": unexpected_categories,
        "target_summary": target_stats,
        "largest_normalized_name_groups": inspect_largest_restaurant_name_groups(df, top_n=10),
    }


def _match_qa_signatures(cleaned: pd.DataFrame) -> tuple[pd.Series, int]:
    """Match confirmed multi-property QA signatures and warn on partial-signature ID collisions."""
    qa_mask = pd.Series(False, index=cleaned.index)
    manual_review_count = 0

    if "Restaurant ID" not in cleaned.columns:
        return qa_mask, manual_review_count

    lat_num = pd.to_numeric(cleaned["Latitude"], errors="coerce")
    lon_num = pd.to_numeric(cleaned["Longitude"], errors="coerce")
    name_norm = cleaned["Restaurant Name"].fillna("").astype(str).str.strip().str.lower() if "Restaurant Name" in cleaned.columns else pd.Series("", index=cleaned.index)
    addr_norm = cleaned["Address"].fillna("").astype(str).str.strip().str.lower() if "Address" in cleaned.columns else pd.Series("", index=cleaned.index)

    for sig in KNOWN_QA_SIGNATURES:
        id_match = cleaned["Restaurant ID"] == sig["Restaurant ID"]
        name_match = name_norm == sig["Restaurant Name"].strip().lower()
        addr_match = addr_norm == sig["Address"].strip().lower()
        coord_match = (
            lat_num.notna()
            & lon_num.notna()
            & np.isclose(lat_num.fillna(np.nan), sig["Latitude"], atol=1e-4)
            & np.isclose(lon_num.fillna(np.nan), sig["Longitude"], atol=1e-4)
        )
        full_match = id_match & name_match & addr_match & coord_match
        qa_mask = qa_mask | full_match

        # Flag partial matches (e.g. same Restaurant ID but different name/address/coords) for manual review
        partial_match = (id_match & ~full_match) | ((name_match & addr_match) & ~id_match)
        if partial_match.any():
            manual_review_count += int(partial_match.sum())
            sample_ids = cleaned.loc[partial_match, "Restaurant ID"].tolist()[:5]
            warnings.warn(
                f"Row(s) with Restaurant ID {sample_ids} partially matched a QA signature but failed "
                "full multi-property verification (ID + Name + Address + Coordinates); preserved for manual review.",
                UserWarning,
                stacklevel=3,
            )

    return qa_mask, manual_review_count


def clean_raw_dataset(df: pd.DataFrame, drop_qa_rows: bool = True) -> tuple[pd.DataFrame, AuditSummary]:
    """Audit and normalize raw schema without fitting any split-dependent statistics.

    - Validates and optionally removes known QA/dummy records ONLY when the complete
      multi-property QA signature (ID + Name + Address + Coordinates) matches; partial matches
      emit a manual-review warning and are preserved.
    - Converts sentinel 0 coordinates and sentinel <=0 costs into `NaN` with explicit missingness flags.
    - Strictly validates binary Yes/No columns (`Has Table booking`, `Has Online delivery`, `Is delivering now`).
    - Extracts deterministic non-leaky venue indicators from `Address` before dropping free-text columns.
    - Preserves missing `Cuisines` rows by filling with `"Unknown"` and adding `cuisines_was_missing`.
    """
    raw_rows = len(df)
    cleaned = df.copy()

    qa_mask, qa_manual_review_rows = _match_qa_signatures(cleaned)

    qa_removed = int(qa_mask.sum()) if drop_qa_rows else 0
    if drop_qa_rows and qa_removed > 0:
        cleaned = cleaned.loc[~qa_mask].reset_index(drop=True)

    # Normalize validated numeric columns so numeric strings are coerced cleanly
    for int_col in ("Country Code", "Price range"):
        cleaned[int_col] = pd.to_numeric(cleaned[int_col], errors="raise").astype(int)
    if "Votes" in cleaned.columns:
        cleaned["Votes"] = pd.to_numeric(cleaned["Votes"], errors="raise").astype(int)
    if "Aggregate rating" in cleaned.columns:
        cleaned["Aggregate rating"] = pd.to_numeric(cleaned["Aggregate rating"], errors="raise").astype(float)

    # Sentinel missing coordinates (0.0 or NaN in Longitude or Latitude)
    lon = pd.to_numeric(cleaned["Longitude"], errors="coerce")
    lat = pd.to_numeric(cleaned["Latitude"], errors="coerce")
    zero_or_na_coord = lon.isna() | lat.isna() | (lon == 0) | (lat == 0)
    zero_coord_rows = int(zero_or_na_coord.sum())
    cleaned["has_valid_coords"] = (~zero_or_na_coord).astype(int)
    lon = lon.mask(lon == 0, np.nan)
    lat = lat.mask(lat == 0, np.nan)
    cleaned["Longitude"] = lon
    cleaned["Latitude"] = lat

    # Sentinel missing average cost (<= 0 or NaN)
    cost = pd.to_numeric(cleaned["Average Cost for two"], errors="coerce")
    zero_cost_mask = cost.isna() | (cost <= 0)
    zero_cost_rows = int(zero_cost_mask.sum())
    cleaned["cost_was_missing"] = zero_cost_mask.astype(int)
    cleaned["Average Cost for two"] = cost.mask(zero_cost_mask, np.nan)

    # Explicit missing Cuisines (keep rows, preserve signal)
    cuis = cleaned["Cuisines"] if "Cuisines" in cleaned.columns else pd.Series(np.nan, index=cleaned.index)
    missing_cuisines_mask = cuis.isna() | (cuis.astype(str).str.strip() == "")
    missing_cuisine_rows = int(missing_cuisines_mask.sum())
    cleaned["cuisines_was_missing"] = missing_cuisines_mask.astype(int)
    cleaned["Cuisines"] = cuis.fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    # Safely normalize text keys for geography & name
    for col, fallback in [("Restaurant Name", "Unknown Restaurant"), ("Locality", "Unknown Locality")]:
        if col not in cleaned.columns:
            cleaned[col] = fallback
        else:
            cleaned[col] = cleaned[col].fillna(fallback).astype(str).str.strip().replace("", fallback)
    cleaned["City"] = (cleaned["City"]
                       .fillna("Unknown City")
                       .astype(str)
                       .str.strip()
                       .replace("", "Unknown City"))
    cleaned["Currency"] = (cleaned["Currency"]
                           .fillna("Unknown Currency")
                           .astype(str)
                           .str.strip()
                           .replace("", "Unknown Currency"))

    # Binary Yes/No columns -> 1/0 (strictly validated)
    for col in BINARY_YN_COLUMNS:
        cleaned[col] = _normalize_binary_flag(cleaned[col], col_name=col)

    # Deterministic structural cues from Address (no target leakage)
    addr = cleaned["Address"].fillna("").astype(str) if "Address" in cleaned.columns else pd.Series("", index=cleaned.index)
    cleaned["addr_is_mall_or_complex"] = addr.str.contains(
        r"\b(?:mall|plaza|complex|center|centre|arcade|galleria|tower|square|cyber\s*hub|dlf|market)\b",
        case=False,
        regex=True,
    ).astype(int)
    cleaned["addr_is_hotel"] = addr.str.contains(
        r"\b(?:hotel|resort|inn|marriott|hyatt|hilton|radisson|taj|oberoi|itc|shangri-la|sofitel|holiday inn)\b",
        case=False,
        regex=True,
    ).astype(int)
    cleaned["addr_length"] = addr.str.len().astype(float)

    summary = AuditSummary(
        raw_rows=raw_rows,
        qa_rows_removed=qa_removed,
        clean_rows=len(cleaned),
        zero_coord_rows=zero_coord_rows,
        zero_cost_rows=zero_cost_rows,
        missing_cuisine_rows=missing_cuisine_rows,
        qa_manual_review_rows=qa_manual_review_rows,
    )
    return cleaned, summary


def make_stratified_bins(y: pd.Series, n_rated_bins: int = 8) -> pd.Series:
    """Create stratification labels preserving the unrated (0.0) regime and rated quantiles."""
    bins = pd.Series("unrated", index=y.index, dtype="object")
    rated_mask = y > 0
    if rated_mask.sum() > 0:
        rated_q = pd.qcut(y.loc[rated_mask], q=n_rated_bins, labels=False, duplicates="drop")
        bins.loc[rated_mask] = "rated_" + rated_q.astype(str)
    return bins


def _parse_cuisines_series(series: pd.Series) -> list[list[str]]:
    return [[c.strip() for c in str(val).split(",") if c.strip()] for val in series]


def _country_city_keys(df: pd.DataFrame) -> pd.Series:
    return df["Country Code"].astype(str) + "::" + df["City"].astype(str)


def _country_city_locality_keys(df: pd.DataFrame) -> pd.Series:
    return (
        df["Country Code"].astype(str)
        + "::"
        + df["City"].astype(str)
        + "::"
        + df["Locality"].astype(str)
    )


def _curr_price_range_keys(df: pd.DataFrame) -> pd.Series:
    pr = pd.to_numeric(df["Price range"], errors="coerce").fillna(-1).astype(int).astype(str)
    return df["Currency"].astype(str) + "::" + pr


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class RestaurantFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leakage-free feature engineering & encoding pipeline for restaurant ratings.

    All statistics (hierarchical geo/cost medians, currency z-scores, currency-independent
    Price range fallback scores, BallTree spatial density, chain counts, top-K cuisine
    vocabulary, TargetEncoder, OneHotEncoder, and StandardScaler) are learned strictly on
    the training split via `fit_transform(X_train, y_train)`.

    City-level statistics consistently key on `(Country Code, City)` (and `(Country Code,
    City, Locality)` for locality target encoding) so duplicate city or locality names across
    regions never collide.
    """

    def __init__(
        self,
        top_k_cuisines: int = 35,
        ohe_min_frequency: int = 25,
        density_radius_km: float = 2.0,
        include_votes: bool = True,
        scale_numeric: bool = True,
        random_state: int = 42,
    ) -> None:
        self.top_k_cuisines = top_k_cuisines
        self.ohe_min_frequency = ohe_min_frequency
        self.density_radius_km = density_radius_km
        self.include_votes = include_votes
        self.scale_numeric = scale_numeric
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RestaurantFeatureEngineer":
        """Fit statistics without returning transformed training features (use fit_transform for train)."""
        self._fit_internal(X, y, is_fit_transform=False)
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None, **fit_params) -> pd.DataFrame:
        """Fit on X_train, y_train with internal 5-fold cross-fitted target encoding."""
        if y is None:
            raise ValueError("y must be provided to RestaurantFeatureEngineer.fit_transform")
        return self._fit_internal(X, y, is_fit_transform=True)

    def _fit_internal(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray, is_fit_transform: bool
    ) -> pd.DataFrame | None:
        df = X.copy()
        y_arr = np.asarray(y, dtype=float)
        cc_city_key = _country_city_keys(df)
        cc_city_loc_key = _country_city_locality_keys(df)

        # 1. Geospatial medians ((Country Code, City) -> Country Code -> Global)
        self.city_coord_meds_ = (
            df.groupby(["Country Code", "City"])[["Latitude", "Longitude"]].median().dropna()
        )
        self.country_coord_meds_ = df.groupby("Country Code")[["Latitude", "Longitude"]].median().dropna()
        self.global_lat_med_ = float(df["Latitude"].median())
        self.global_lon_med_ = float(df["Longitude"].median())
        self._build_fast_lookup_maps()

        imp_lat, imp_lon = self._impute_coords(df, cc_city_key=cc_city_key)

        # Fit BallTree on valid training coordinates ONLY
        valid_train_mask = df["has_valid_coords"].to_numpy() == 1
        if valid_train_mask.any():
            train_coords_rad = np.radians(np.column_stack([imp_lat[valid_train_mask], imp_lon[valid_train_mask]]))
        else:
            train_coords_rad = np.radians(np.column_stack([imp_lat, imp_lon]))
        self.ball_tree_ = BallTree(train_coords_rad, metric="haversine")

        # 2. Cost imputation medians ((Currency, Price range) -> Currency; NO raw cross-currency fallback!)
        self.curr_pr_cost_meds_ = (
            df.groupby(["Currency", "Price range"])["Average Cost for two"].median().dropna()
        )
        self.curr_cost_meds_ = df.groupby("Currency")["Average Cost for two"].median().dropna()
        self._build_cost_lookup_map()

        imp_cost = self._impute_cost(df)
        valid_cost_mask = ~np.isnan(imp_cost)
        raw_log_cost = np.where(valid_cost_mask, np.log1p(np.where(valid_cost_mask, imp_cost, 0.0)), np.nan)

        # Currency-level mean/std of log1p(cost) and (Country Code, City) median log1p(cost)
        tmp_cost = pd.DataFrame({
            "Currency": df["Currency"].values,
            "cc_city": cc_city_key.values,
            "Price range": df["Price range"].values,
            "log_cost": raw_log_cost,
        })
        self.curr_log_cost_stats_ = tmp_cost.groupby("Currency")["log_cost"].agg(["mean", "std"]).dropna(subset=["mean"])
        self.curr_log_cost_stats_["std"] = self.curr_log_cost_stats_["std"].fillna(1.0).replace(0.0, 1.0)
        self.global_log_cost_mean_ = float(np.nanmean(raw_log_cost)) if valid_cost_mask.any() else 0.0

        # Currency-independent Price range z-score fallback (mean standardized cost per Price range 1..4)
        c_means = tmp_cost["Currency"].map(self.curr_log_cost_stats_["mean"])
        c_stds = tmp_cost["Currency"].map(self.curr_log_cost_stats_["std"])
        tmp_cost["cost_z"] = (tmp_cost["log_cost"] - c_means) / c_stds
        self.price_range_z_map_ = tmp_cost.groupby("Price range")["cost_z"].mean().dropna().to_dict()
        self.city_log_cost_meds_ = tmp_cost.groupby("cc_city")["log_cost"].median().dropna()

        # 3. Votes baseline per (Country Code, City) -> Country Code -> Global
        if self.include_votes:
            log_votes = np.log1p(df["Votes"].to_numpy(dtype=float))
            self.global_log_votes_mean_ = float(log_votes.mean())
            self.country_log_votes_mean_ = pd.Series(log_votes, index=df.index).groupby(df["Country Code"]).mean()
            self.city_log_votes_mean_ = pd.Series(log_votes, index=df.index).groupby(cc_city_key).mean()
        else:
            self.global_log_votes_mean_ = 0.0
            self.country_log_votes_mean_ = pd.Series(dtype=float)
            self.city_log_votes_mean_ = pd.Series(dtype=float)

        # 4. Chain frequency in training split
        self.train_name_counts_ = df["Restaurant Name"].astype(str).value_counts()

        # 5. Top-K individual cuisines vocabulary & training domain vocabularies
        parsed_cuisines = _parse_cuisines_series(df["Cuisines"])
        cuisine_counter = Counter(c for row in parsed_cuisines for c in row if c != "Unknown")
        self.top_cuisines_ = [c for c, _ in cuisine_counter.most_common(self.top_k_cuisines)]
        self.known_cuisines_ = frozenset(cuisine_counter.keys())
        self.known_cities_ = frozenset(cc_city_key.astype(str).unique())
        self.known_currencies_ = frozenset(self.curr_log_cost_stats_.index.astype(str))

        # 6. Prepare categorical dataframes for encoders (composite keys prevent city/locality collisions)
        primary_cuisine = pd.Series([row[0] if row else "Unknown" for row in parsed_cuisines], index=df.index)
        ohe_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "Country_City": cc_city_key.astype(str),
            "Currency": df["Currency"].astype(str),
        }, index=df.index)
        te_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "Country_City": cc_city_key.astype(str),
            "Country_City_Locality": cc_city_loc_key.astype(str),
            "primary_cuisine": primary_cuisine.astype(str),
        }, index=df.index)

        self.ordinal_encoder_ = OrdinalEncoder(
            categories=[[1, 2, 3, 4]], handle_unknown="use_encoded_value", unknown_value=-1
        )
        self.ordinal_encoder_.fit(df[["Price range"]])

        self.ohe_ = OneHotEncoder(
            min_frequency=self.ohe_min_frequency, handle_unknown="ignore", sparse_output=False
        )
        self.ohe_.fit(ohe_df)

        self.target_encoder_ = TargetEncoder(
            target_type="continuous",
            smooth="auto",
            cv=KFold(n_splits=5, shuffle=True, random_state=self.random_state),
        )
        if is_fit_transform:
            te_encoded = self.target_encoder_.fit_transform(te_df, y_arr)
        else:
            self.target_encoder_.fit(te_df, y_arr)
            te_encoded = None

        # Build unscaled feature matrix on training data to fit StandardScaler
        base_train = self._assemble_features(
            df,
            imp_lat=imp_lat,
            imp_lon=imp_lon,
            imp_cost=imp_cost,
            cc_city_key=cc_city_key,
            parsed_cuisines=parsed_cuisines,
            ohe_df=ohe_df,
            te_encoded=te_encoded if te_encoded is not None else self.target_encoder_.transform(te_df),
            is_train=True,
        )

        self.numeric_cols_to_scale_ = [
            "Latitude",
            "Longitude",
            "dist_from_city_center_km",
            "log_dist_from_city_center_km",
            "log_local_density_2km",
            "log_cost",
            "cost_z_within_currency",
            "cost_vs_city_median",
            "cuisine_count",
            "log_chain_outlets",
            "addr_length",
            "te_Country_Code",
            "te_Country_City",
            "te_Country_City_Locality",
            "te_primary_cuisine",
        ]
        if self.include_votes:
            self.numeric_cols_to_scale_.extend(["Votes", "log_votes", "votes_rel_to_city"])

        self.scaler_ = StandardScaler()
        self.scaler_.fit(base_train[self.numeric_cols_to_scale_])
        self.feature_names_out_ = list(base_train.columns)

        if is_fit_transform:
            if self.scale_numeric:
                base_train = self._apply_scaler_with_cost_neutrality(base_train)
            return base_train
        return None

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform validation, test, or inference data using fitted training statistics only."""
        df = X.copy()
        cc_city_key = _country_city_keys(df)
        cc_city_loc_key = _country_city_locality_keys(df)
        imp_lat, imp_lon = self._impute_coords(df, cc_city_key=cc_city_key)
        imp_cost = self._impute_cost(df)
        parsed_cuisines = _parse_cuisines_series(df["Cuisines"])
        primary_cuisine = pd.Series([row[0] if row else "Unknown" for row in parsed_cuisines], index=df.index)
        ohe_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "Country_City": cc_city_key.astype(str),
            "Currency": df["Currency"].astype(str),
        }, index=df.index)
        te_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "Country_City": cc_city_key.astype(str),
            "Country_City_Locality": cc_city_loc_key.astype(str),
            "primary_cuisine": primary_cuisine.astype(str),
        }, index=df.index)
        te_encoded = self.target_encoder_.transform(te_df)

        out = self._assemble_features(
            df,
            imp_lat=imp_lat,
            imp_lon=imp_lon,
            imp_cost=imp_cost,
            cc_city_key=cc_city_key,
            parsed_cuisines=parsed_cuisines,
            ohe_df=ohe_df,
            te_encoded=te_encoded,
            is_train=False,
        )
        if self.scale_numeric:
            out = self._apply_scaler_with_cost_neutrality(out)
        return out

    def _apply_scaler_with_cost_neutrality(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Scale continuous features and keep unseen-currency log_cost at standardized neutral 0.0."""
        out = frame.copy()
        unavail_mask = out["cost_unavailable"].to_numpy() == 1.0
        out[self.numeric_cols_to_scale_] = self.scaler_.transform(out[self.numeric_cols_to_scale_])
        if unavail_mask.any():
            out.loc[unavail_mask, "log_cost"] = 0.0
        return out

    def get_feature_names_out(self, input_features: Iterable[str] | None = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_)

    def _build_fast_lookup_maps(self) -> None:
        if len(self.city_coord_meds_) > 0:
            city_keys = [f"{cc}::{city}" for cc, city in self.city_coord_meds_.index]
            self._city_lat_map = pd.Series(self.city_coord_meds_["Latitude"].to_numpy(dtype=float), index=city_keys)
            self._city_lon_map = pd.Series(self.city_coord_meds_["Longitude"].to_numpy(dtype=float), index=city_keys)
        else:
            self._city_lat_map = pd.Series(dtype=float)
            self._city_lon_map = pd.Series(dtype=float)

    def _build_cost_lookup_map(self) -> None:
        if len(self.curr_pr_cost_meds_) > 0:
            cp_keys = [f"{curr}::{int(pr)}" for curr, pr in self.curr_pr_cost_meds_.index]
            self._curr_pr_cost_map = pd.Series(self.curr_pr_cost_meds_.to_numpy(dtype=float), index=cp_keys)
        else:
            self._curr_pr_cost_map = pd.Series(dtype=float)

    def _lookup_city_country_coords(
        self, df: pd.DataFrame, cc_city_key: pd.Series | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized lookup of (Country Code, City) -> Country Code -> Global median coordinates."""
        if not hasattr(self, "_city_lat_map"):
            self._build_fast_lookup_maps()
        if cc_city_key is None:
            cc_city_key = _country_city_keys(df)
        c_lat = (
            cc_city_key.map(self._city_lat_map)
            .fillna(df["Country Code"].map(self.country_coord_meds_["Latitude"]))
            .fillna(self.global_lat_med_)
            .to_numpy(dtype=float)
        )
        c_lon = (
            cc_city_key.map(self._city_lon_map)
            .fillna(df["Country Code"].map(self.country_coord_meds_["Longitude"]))
            .fillna(self.global_lon_med_)
            .to_numpy(dtype=float)
        )
        return c_lat, c_lon

    def _impute_coords(
        self, df: pd.DataFrame, cc_city_key: pd.Series | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized hierarchical coordinate imputation."""
        lat = df["Latitude"].to_numpy(dtype=float).copy()
        lon = df["Longitude"].to_numpy(dtype=float).copy()
        miss_lat = np.isnan(lat)
        miss_lon = np.isnan(lon)
        if miss_lat.any() or miss_lon.any():
            c_lat, c_lon = self._lookup_city_country_coords(df, cc_city_key=cc_city_key)
            lat = np.where(miss_lat, c_lat, lat)
            lon = np.where(miss_lon, c_lon, lon)
        return lat, lon

    def _impute_cost(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized cost imputation strictly within Currency ((Currency, Price range) -> Currency).

        Unseen currencies remain `np.nan` so raw monetary figures are never mixed across
        unrelated currencies.
        """
        if not hasattr(self, "_curr_pr_cost_map"):
            self._build_cost_lookup_map()
        cost = df["Average Cost for two"].to_numpy(dtype=float).copy()
        miss_mask = np.isnan(cost)
        if miss_mask.any():
            cp_keys = _curr_price_range_keys(df)
            imputed = (
                cp_keys.map(self._curr_pr_cost_map)
                .fillna(df["Currency"].map(self.curr_cost_meds_))
                .to_numpy(dtype=float)
            )
            cost = np.where(miss_mask, imputed, cost)
        return cost

    def _assemble_features(
        self,
        df: pd.DataFrame,
        imp_lat: np.ndarray,
        imp_lon: np.ndarray,
        imp_cost: np.ndarray,
        cc_city_key: pd.Series,
        parsed_cuisines: list[list[str]],
        ohe_df: pd.DataFrame,
        te_encoded: np.ndarray,
        is_train: bool,
    ) -> pd.DataFrame:
        feature_cols: dict[str, np.ndarray] = {}

        # Coordinates & vectorized distance from (Country Code, City) centroid
        feature_cols["Latitude"] = imp_lat
        feature_cols["Longitude"] = imp_lon
        city_lats, city_lons = self._lookup_city_country_coords(df, cc_city_key=cc_city_key)

        dist_km = _haversine_km(imp_lat, imp_lon, city_lats, city_lons)
        dist_clipped = np.clip(dist_km, 0.0, 200.0)
        feature_cols["dist_from_city_center_km"] = dist_clipped
        feature_cols["log_dist_from_city_center_km"] = np.log1p(dist_clipped)

        # Spatial dining density within 2km of training outlets (subtract self for valid training rows)
        coords_rad = np.radians(np.column_stack([imp_lat, imp_lon]))
        radius_rad = self.density_radius_km / EARTH_RADIUS_KM
        counts = self.ball_tree_.query_radius(coords_rad, r=radius_rad, count_only=True).astype(float)
        if is_train:
            valid_mask = df["has_valid_coords"].to_numpy() == 1
            counts[valid_mask] = np.maximum(0.0, counts[valid_mask] - 1.0)
        feature_cols["log_local_density_2km"] = np.log1p(counts)

        # Currency-safe cost features with currency-independent Price range fallback
        known_currency = df["Currency"].isin(self.curr_log_cost_stats_.index).to_numpy()
        valid_cost = (~np.isnan(imp_cost)) & known_currency
        cost_unavailable = (~valid_cost).astype(float)
        feature_cols["cost_unavailable"] = cost_unavailable

        log_cost = np.where(valid_cost, np.log1p(np.where(valid_cost, imp_cost, 0.0)), self.global_log_cost_mean_)
        feature_cols["log_cost"] = log_cost

        curr_means = df["Currency"].map(self.curr_log_cost_stats_["mean"]).to_numpy(dtype=float)
        curr_stds = df["Currency"].map(self.curr_log_cost_stats_["std"]).to_numpy(dtype=float)
        pr_fallback_z = df["Price range"].map(self.price_range_z_map_).fillna(0.0).to_numpy(dtype=float)
        feature_cols["cost_z_within_currency"] = np.where(
            valid_cost,
            (log_cost - np.where(valid_cost, curr_means, 0.0)) / np.where(valid_cost, curr_stds, 1.0),
            pr_fallback_z,
        )

        # City-relative cost keyed by (Country Code, City)
        city_med_cost = cc_city_key.map(self.city_log_cost_meds_).to_numpy(dtype=float)
        has_city_cost = valid_cost & (~np.isnan(city_med_cost))
        feature_cols["cost_vs_city_median"] = np.where(
            has_city_cost,
            log_cost - np.where(has_city_cost, city_med_cost, 0.0),
            0.0,
        )

        # Ordinal Price range (0..3)
        feature_cols["price_range_ord"] = self.ordinal_encoder_.transform(df[["Price range"]]).ravel()

        # Engagement / Votes features keyed by (Country Code, City) -> Country Code -> Global
        if self.include_votes:
            votes = df["Votes"].to_numpy(dtype=float)
            log_votes = np.log1p(votes)
            feature_cols["Votes"] = votes
            feature_cols["log_votes"] = log_votes
            city_v_mean = cc_city_key.map(self.city_log_votes_mean_)
            country_v_mean = df["Country Code"].map(self.country_log_votes_mean_)
            baseline_v = city_v_mean.fillna(country_v_mean).fillna(self.global_log_votes_mean_).to_numpy(dtype=float)
            feature_cols["votes_rel_to_city"] = log_votes - baseline_v

        # Operational, missingness & venue indicators
        for col in [
            "Has Table booking",
            "Has Online delivery",
            "Is delivering now",
            "has_valid_coords",
            "cost_was_missing",
            "cuisines_was_missing",
            "addr_is_mall_or_complex",
            "addr_is_hotel",
            "addr_length",
        ]:
            feature_cols[col] = df[col].to_numpy(dtype=float)

        # Chain footprint from training counts only
        chain_counts = df["Restaurant Name"].astype(str).map(self.train_name_counts_).fillna(1.0).to_numpy(dtype=float)
        feature_cols["is_chain"] = (chain_counts > 1.0).astype(float)
        feature_cols["log_chain_outlets"] = np.log1p(chain_counts)

        # Cuisine structure + top-K multi-hot encoding (vectorized)
        cuisine_counts = np.asarray([0 if r == ["Unknown"] else len(r) for r in parsed_cuisines], dtype=float)
        feature_cols["cuisine_count"] = cuisine_counts
        feature_cols["is_multi_cuisine"] = (cuisine_counts > 1).astype(float)

        # Vectorized multi-hot encoding for top-K cuisines
        if self.top_cuisines_:
            cuisine_df = pd.DataFrame({
                f"cuisine_{re.sub(r'[^A-Za-z0-9]+', '_', cname).strip('_')}": [
                    1.0 if cname in set(row) else 0.0 for row in parsed_cuisines
                ] for cname in self.top_cuisines_
            }, index=df.index)
            for col in cuisine_df.columns:
                feature_cols[col] = cuisine_df[col].to_numpy(dtype=float)

        # Cross-fitted Target Encodings (using composite geo keys)
        te_names = ["te_Country_Code", "te_Country_City", "te_Country_City_Locality", "te_primary_cuisine"]
        for j, name in enumerate(te_names):
            feature_cols[name] = te_encoded[:, j]

        feats = pd.DataFrame(feature_cols, index=df.index)

        # One-Hot Encoded nominal geography/currency (rare categories grouped)
        ohe_arr = self.ohe_.transform(ohe_df)
        ohe_names = [
            "ohe_" + re.sub(r"[^A-Za-z0-9]+", "_", str(n)).strip("_")
            for n in self.ohe_.get_feature_names_out()
        ]
        ohe_frame = pd.DataFrame(ohe_arr, columns=ohe_names, index=df.index)
        return pd.concat([feats, ohe_frame], axis=1)
