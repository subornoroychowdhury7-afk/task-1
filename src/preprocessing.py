"""Leakage-free data auditing, cleaning, and feature engineering for Restaurant Rating Prediction."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

QA_DUMMY_RESTAURANT_IDS = frozenset({18419884})  # "Test Restaruants for Medio" ("Test address", coords 34.0, 35.0)
LEAKAGE_COLUMNS = ("Rating color", "Rating text")
CONSTANT_COLUMNS = ("Switch to order menu",)
IDENTIFIER_COLUMNS = ("Restaurant ID", "Locality Verbose")
BINARY_YN_COLUMNS = ("Has Table booking", "Has Online delivery", "Is delivering now")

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


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load Dataset .csv with UTF-8-SIG handling to strip the BOM cleanly."""
    path = Path(csv_path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing_cols = [c for c in EXPECTED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset at {path} is missing expected columns: {missing_cols}")
    return df


def _normalize_binary_flag(series: pd.Series) -> np.ndarray:
    """Convert Yes/No strings or 1/0/bool flags into integer 0/1 values."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int).to_numpy()
    return series.astype(str).str.strip().str.lower().isin({"yes", "1", "true"}).astype(int).to_numpy()


def clean_raw_dataset(df: pd.DataFrame, drop_qa_rows: bool = True) -> tuple[pd.DataFrame, AuditSummary]:
    """Audit and normalize raw schema without fitting any split-dependent statistics.

    - Flags and optionally removes known QA/dummy records (`Restaurant ID == 18419884`).
    - Converts sentinel 0 coordinates and sentinel <=0 costs into `NaN` with explicit missingness flags.
    - Extracts deterministic non-leaky venue indicators from `Address` before dropping free-text columns.
    - Preserves missing `Cuisines` rows by filling with `"Unknown"` and adding `cuisines_was_missing`.
    """
    raw_rows = len(df)
    cleaned = df.copy()

    if "Restaurant ID" in cleaned.columns:
        qa_mask = cleaned["Restaurant ID"].isin(QA_DUMMY_RESTAURANT_IDS)
    else:
        qa_mask = pd.Series(False, index=cleaned.index)

    qa_removed = int(qa_mask.sum()) if drop_qa_rows else 0
    if drop_qa_rows and qa_removed > 0:
        cleaned = cleaned.loc[~qa_mask].reset_index(drop=True)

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
    cleaned["City"] = cleaned["City"].fillna("Unknown City").astype(str).str.strip()
    cleaned["Currency"] = cleaned["Currency"].fillna("Unknown Currency").astype(str).str.strip()

    # Binary Yes/No columns -> 1/0
    for col in BINARY_YN_COLUMNS:
        cleaned[col] = _normalize_binary_flag(cleaned[col])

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

        # Cuisine structure + top-K multi-hot encoding
        cuisine_counts = np.asarray([0 if r == ["Unknown"] else len(r) for r in parsed_cuisines], dtype=float)
        feature_cols["cuisine_count"] = cuisine_counts
        feature_cols["is_multi_cuisine"] = (cuisine_counts > 1).astype(float)
        cuisine_sets = [set(r) for r in parsed_cuisines]
        for cname in self.top_cuisines_:
            safe_col = "cuisine_" + re.sub(r"[^A-Za-z0-9]+", "_", cname).strip("_")
            feature_cols[safe_col] = np.asarray([1.0 if cname in s else 0.0 for s in cuisine_sets], dtype=float)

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
