"""Leakage-free data auditing, cleaning, and feature engineering for Restaurant Rating Prediction."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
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


def load_raw_dataset(csv_path: str) -> pd.DataFrame:
    """Load Dataset .csv with UTF-8-SIG handling to strip the BOM cleanly."""
    return pd.read_csv(csv_path, encoding="utf-8-sig")


def clean_raw_dataset(df: pd.DataFrame, drop_qa_rows: bool = True) -> tuple[pd.DataFrame, AuditSummary]:
    """Audit and normalize raw schema without fitting any split-dependent statistics.

    - Flags and optionally removes known QA/dummy records (`Restaurant ID == 18419884`).
    - Converts sentinel 0 coordinates and sentinel 0 costs into `NaN` with explicit missingness flags.
    - Extracts deterministic non-leaky venue indicators from `Address` before dropping free-text columns.
    - Preserves missing `Cuisines` rows by filling with `"Unknown"` and adding `cuisines_was_missing`.
    """
    raw_rows = len(df)
    cleaned = df.copy()

    qa_mask = cleaned["Restaurant ID"].isin(QA_DUMMY_RESTAURANT_IDS)
    qa_removed = int(qa_mask.sum()) if drop_qa_rows else 0
    if drop_qa_rows:
        cleaned = cleaned.loc[~qa_mask].reset_index(drop=True)

    # Sentinel missing coordinates (0.0 in Longitude or Latitude)
    zero_coord_mask = (cleaned["Longitude"] == 0) | (cleaned["Latitude"] == 0)
    zero_coord_rows = int(zero_coord_mask.sum())
    cleaned["has_valid_coords"] = (~zero_coord_mask).astype(int)
    cleaned.loc[cleaned["Longitude"] == 0, "Longitude"] = np.nan
    cleaned.loc[cleaned["Latitude"] == 0, "Latitude"] = np.nan

    # Sentinel missing average cost (0)
    zero_cost_mask = cleaned["Average Cost for two"] <= 0
    zero_cost_rows = int(zero_cost_mask.sum())
    cleaned["cost_was_missing"] = zero_cost_mask.astype(int)
    cleaned.loc[zero_cost_mask, "Average Cost for two"] = np.nan

    # Explicit missing Cuisines (keep rows, preserve signal)
    missing_cuisines_mask = cleaned["Cuisines"].isna() | (cleaned["Cuisines"].astype(str).str.strip() == "")
    missing_cuisine_rows = int(missing_cuisines_mask.sum())
    cleaned["cuisines_was_missing"] = missing_cuisines_mask.astype(int)
    cleaned["Cuisines"] = cleaned["Cuisines"].fillna("Unknown").astype(str).str.strip()

    # Binary Yes/No columns -> 1/0
    for col in BINARY_YN_COLUMNS:
        cleaned[col] = (cleaned[col].astype(str).str.strip() == "Yes").astype(int)

    # Deterministic structural cues from Address (no target leakage)
    addr = cleaned["Address"].fillna("").astype(str)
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


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class RestaurantFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leakage-free feature engineering & encoding pipeline for restaurant ratings.

    All statistics (imputation medians, currency z-scores, BallTree spatial density,
    chain counts, top-K cuisine vocabulary, TargetEncoder, OneHotEncoder, and StandardScaler)
    are learned strictly on the training split via `fit_transform(X_train, y_train)`.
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

        # 1. Geospatial medians (Country+City -> Country -> Global)
        self.city_coord_meds_ = (
            df.groupby(["Country Code", "City"])[["Latitude", "Longitude"]].median().dropna()
        )
        self.country_coord_meds_ = df.groupby("Country Code")[["Latitude", "Longitude"]].median().dropna()
        self.global_lat_med_ = float(df["Latitude"].median())
        self.global_lon_med_ = float(df["Longitude"].median())

        imp_lat, imp_lon = self._impute_coords(df)

        # Fit BallTree on valid training coordinates ONLY
        valid_train_mask = df["has_valid_coords"].to_numpy() == 1
        train_coords_rad = np.radians(np.column_stack([imp_lat[valid_train_mask], imp_lon[valid_train_mask]]))
        self.ball_tree_ = BallTree(train_coords_rad, metric="haversine")

        # 2. Cost imputation medians ((Currency, Price range) -> Currency -> Global)
        self.curr_pr_cost_meds_ = (
            df.groupby(["Currency", "Price range"])["Average Cost for two"].median().dropna()
        )
        self.curr_cost_meds_ = df.groupby("Currency")["Average Cost for two"].median().dropna()
        self.global_cost_med_ = float(df["Average Cost for two"].median())

        imp_cost = self._impute_cost(df)
        log_cost = np.log1p(imp_cost)

        # Currency-level mean/std of log1p(cost) and city median log1p(cost)
        tmp_cost = pd.DataFrame({
            "Currency": df["Currency"].values,
            "City": df["City"].values,
            "log_cost": log_cost,
        })
        self.curr_log_cost_stats_ = tmp_cost.groupby("Currency")["log_cost"].agg(["mean", "std"]).fillna(0.0)
        self.curr_log_cost_stats_["std"] = self.curr_log_cost_stats_["std"].replace(0.0, 1.0)
        self.global_log_cost_mean_ = float(log_cost.mean())
        self.global_log_cost_std_ = float(log_cost.std() or 1.0)
        self.city_log_cost_meds_ = tmp_cost.groupby("City")["log_cost"].median()

        # 3. Votes baseline per city (only used when include_votes=True)
        log_votes = np.log1p(df["Votes"].to_numpy(dtype=float))
        self.global_log_votes_mean_ = float(log_votes.mean())
        self.city_log_votes_mean_ = (
            pd.Series(log_votes, index=df.index).groupby(df["City"]).mean()
        )

        # 4. Chain frequency in training split
        self.train_name_counts_ = df["Restaurant Name"].astype(str).value_counts()

        # 5. Top-K individual cuisines vocabulary from training split
        parsed_cuisines = _parse_cuisines_series(df["Cuisines"])
        cuisine_counter = Counter(c for row in parsed_cuisines for c in row if c != "Unknown")
        self.top_cuisines_ = [c for c, _ in cuisine_counter.most_common(self.top_k_cuisines)]

        # 6. Prepare categorical dataframes for encoders
        primary_cuisine = pd.Series([row[0] if row else "Unknown" for row in parsed_cuisines], index=df.index)
        ohe_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "City": df["City"].astype(str),
            "Currency": df["Currency"].astype(str),
        }, index=df.index)
        te_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "City": df["City"].astype(str),
            "Locality": df["Locality"].astype(str),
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
            parsed_cuisines=parsed_cuisines,
            primary_cuisine=primary_cuisine,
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
            "te_City",
            "te_Locality",
            "te_primary_cuisine",
        ]
        if self.include_votes:
            self.numeric_cols_to_scale_.extend(["Votes", "log_votes", "votes_rel_to_city"])

        self.scaler_ = StandardScaler()
        self.scaler_.fit(base_train[self.numeric_cols_to_scale_])
        self.feature_names_out_ = list(base_train.columns)

        if is_fit_transform:
            if self.scale_numeric:
                base_train[self.numeric_cols_to_scale_] = self.scaler_.transform(
                    base_train[self.numeric_cols_to_scale_]
                )
            return base_train
        return None

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform validation, test, or inference data using fitted training statistics only."""
        df = X.copy()
        imp_lat, imp_lon = self._impute_coords(df)
        imp_cost = self._impute_cost(df)
        parsed_cuisines = _parse_cuisines_series(df["Cuisines"])
        primary_cuisine = pd.Series([row[0] if row else "Unknown" for row in parsed_cuisines], index=df.index)
        ohe_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "City": df["City"].astype(str),
            "Currency": df["Currency"].astype(str),
        }, index=df.index)
        te_df = pd.DataFrame({
            "Country Code": df["Country Code"].astype(str),
            "City": df["City"].astype(str),
            "Locality": df["Locality"].astype(str),
            "primary_cuisine": primary_cuisine.astype(str),
        }, index=df.index)
        te_encoded = self.target_encoder_.transform(te_df)

        out = self._assemble_features(
            df,
            imp_lat=imp_lat,
            imp_lon=imp_lon,
            imp_cost=imp_cost,
            parsed_cuisines=parsed_cuisines,
            primary_cuisine=primary_cuisine,
            ohe_df=ohe_df,
            te_encoded=te_encoded,
            is_train=False,
        )
        if self.scale_numeric:
            out[self.numeric_cols_to_scale_] = self.scaler_.transform(out[self.numeric_cols_to_scale_])
        return out

    def get_feature_names_out(self, input_features: Iterable[str] | None = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_)

    def _impute_coords(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lat = df["Latitude"].to_numpy(dtype=float).copy()
        lon = df["Longitude"].to_numpy(dtype=float).copy()
        miss_idx = np.where(np.isnan(lat) | np.isnan(lon))[0]
        for pos in miss_idx:
            cc = df["Country Code"].iloc[pos]
            city = df["City"].iloc[pos]
            if (cc, city) in self.city_coord_meds_.index:
                c_lat, c_lon = self.city_coord_meds_.loc[(cc, city), ["Latitude", "Longitude"]]
            elif cc in self.country_coord_meds_.index:
                c_lat, c_lon = self.country_coord_meds_.loc[cc, ["Latitude", "Longitude"]]
            else:
                c_lat, c_lon = self.global_lat_med_, self.global_lon_med_
            if np.isnan(lat[pos]):
                lat[pos] = float(c_lat)
            if np.isnan(lon[pos]):
                lon[pos] = float(c_lon)
        return lat, lon

    def _impute_cost(self, df: pd.DataFrame) -> np.ndarray:
        cost = df["Average Cost for two"].to_numpy(dtype=float).copy()
        miss_idx = np.where(np.isnan(cost))[0]
        for pos in miss_idx:
            curr = df["Currency"].iloc[pos]
            pr = df["Price range"].iloc[pos]
            if (curr, pr) in self.curr_pr_cost_meds_.index:
                cost[pos] = float(self.curr_pr_cost_meds_.loc[(curr, pr)])
            elif curr in self.curr_cost_meds_.index:
                cost[pos] = float(self.curr_cost_meds_.loc[curr])
            else:
                cost[pos] = self.global_cost_med_
        return cost

    def _assemble_features(
        self,
        df: pd.DataFrame,
        imp_lat: np.ndarray,
        imp_lon: np.ndarray,
        imp_cost: np.ndarray,
        parsed_cuisines: list[list[str]],
        primary_cuisine: pd.Series,
        ohe_df: pd.DataFrame,
        te_encoded: np.ndarray,
        is_train: bool,
    ) -> pd.DataFrame:
        feats = pd.DataFrame(index=df.index)

        # Coordinates & distance from city centroid
        feats["Latitude"] = imp_lat
        feats["Longitude"] = imp_lon
        city_lats = np.empty(len(df), dtype=float)
        city_lons = np.empty(len(df), dtype=float)
        for i, (cc, city) in enumerate(zip(df["Country Code"], df["City"])):
            if (cc, city) in self.city_coord_meds_.index:
                city_lats[i], city_lons[i] = self.city_coord_meds_.loc[(cc, city), ["Latitude", "Longitude"]]
            elif cc in self.country_coord_meds_.index:
                city_lats[i], city_lons[i] = self.country_coord_meds_.loc[cc, ["Latitude", "Longitude"]]
            else:
                city_lats[i], city_lons[i] = self.global_lat_med_, self.global_lon_med_

        dist_km = _haversine_km(imp_lat, imp_lon, city_lats, city_lons)
        feats["dist_from_city_center_km"] = np.clip(dist_km, 0.0, 200.0)
        feats["log_dist_from_city_center_km"] = np.log1p(feats["dist_from_city_center_km"])

        # Spatial dining density within 2km of training outlets (subtract self for valid training rows)
        coords_rad = np.radians(np.column_stack([imp_lat, imp_lon]))
        radius_rad = self.density_radius_km / EARTH_RADIUS_KM
        counts = self.ball_tree_.query_radius(coords_rad, r=radius_rad, count_only=True).astype(float)
        if is_train:
            valid_mask = df["has_valid_coords"].to_numpy() == 1
            counts[valid_mask] = np.maximum(0.0, counts[valid_mask] - 1.0)
        feats["log_local_density_2km"] = np.log1p(counts)

        # Cost & currency-normalized cost features
        log_cost = np.log1p(imp_cost)
        feats["log_cost"] = log_cost
        curr_means = df["Currency"].map(self.curr_log_cost_stats_["mean"]).fillna(self.global_log_cost_mean_).to_numpy()
        curr_stds = df["Currency"].map(self.curr_log_cost_stats_["std"]).fillna(self.global_log_cost_std_).to_numpy()
        feats["cost_z_within_currency"] = (log_cost - curr_means) / curr_stds
        city_med_cost = df["City"].map(self.city_log_cost_meds_).fillna(self.global_log_cost_mean_).to_numpy()
        feats["cost_vs_city_median"] = log_cost - city_med_cost

        # Ordinal Price range (0..3)
        feats["price_range_ord"] = self.ordinal_encoder_.transform(df[["Price range"]]).ravel()

        # Engagement / Votes features (optional for cold-start ablation)
        if self.include_votes:
            votes = df["Votes"].to_numpy(dtype=float)
            log_votes = np.log1p(votes)
            feats["Votes"] = votes
            feats["log_votes"] = log_votes
            city_v_mean = df["City"].map(self.city_log_votes_mean_).fillna(self.global_log_votes_mean_).to_numpy()
            feats["votes_rel_to_city"] = log_votes - city_v_mean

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
            feats[col] = df[col].to_numpy(dtype=float)

        # Chain footprint from training counts only
        chain_counts = df["Restaurant Name"].astype(str).map(self.train_name_counts_).fillna(1.0).to_numpy(dtype=float)
        feats["is_chain"] = (chain_counts > 1.0).astype(float)
        feats["log_chain_outlets"] = np.log1p(chain_counts)

        # Cuisine structure + top-K multi-hot encoding
        feats["cuisine_count"] = np.asarray([0 if r == ["Unknown"] else len(r) for r in parsed_cuisines], dtype=float)
        feats["is_multi_cuisine"] = (feats["cuisine_count"] > 1).astype(float)
        cuisine_sets = [set(r) for r in parsed_cuisines]
        for cname in self.top_cuisines_:
            safe_col = "cuisine_" + re.sub(r"[^A-Za-z0-9]+", "_", cname).strip("_")
            feats[safe_col] = np.asarray([1.0 if cname in s else 0.0 for s in cuisine_sets], dtype=float)

        # Cross-fitted Target Encodings
        te_names = ["te_Country_Code", "te_City", "te_Locality", "te_primary_cuisine"]
        for j, name in enumerate(te_names):
            feats[name] = te_encoded[:, j]

        # One-Hot Encoded nominal geography/currency (rare categories grouped)
        ohe_arr = self.ohe_.transform(ohe_df)
        ohe_names = [
            "ohe_" + re.sub(r"[^A-Za-z0-9]+", "_", str(n)).strip("_")
            for n in self.ohe_.get_feature_names_out()
        ]
        ohe_frame = pd.DataFrame(ohe_arr, columns=ohe_names, index=df.index)
        feats = pd.concat([feats, ohe_frame], axis=1)
        return feats
