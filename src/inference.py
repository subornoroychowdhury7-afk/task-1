"""Validated inference interface for saved restaurant rating prediction pipelines."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import RestaurantFeatureEngineer, clean_raw_dataset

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


def validate_inference_dataframe(df: pd.DataFrame, require_votes: bool = True) -> pd.DataFrame:
    """Validate and normalize incoming records before feature transformation.

    Raises clear ValueError exceptions for empty inputs, missing columns, invalid types,
    non-finite values, out-of-range Price range, or missing/negative Votes when required.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame for inference, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Input DataFrame is empty; at least one restaurant row is required.")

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

    if not validated["Price range"].isin([1, 2, 3, 4]).all():
        bad_pr = validated.loc[~validated["Price range"].isin([1, 2, 3, 4]), "Price range"].tolist()
        raise ValueError(f"Column 'Price range' must be in {{1, 2, 3, 4}}; found {bad_pr}")

    if require_votes:
        raw_votes = validated["Votes"]
        coerced_votes = pd.to_numeric(raw_votes, errors="coerce")
        if coerced_votes.isna().any():
            raise ValueError(
                "Column 'Votes' contains missing/non-numeric values. For pre-launch restaurants without "
                "Votes, use the cold-start pipeline ('models/best_coldstart_pipeline.joblib')."
            )
        if (coerced_votes < 0).any():
            raise ValueError("Column 'Votes' cannot contain negative counts.")
        validated["Votes"] = coerced_votes
    elif "Votes" not in validated.columns:
        validated["Votes"] = 0.0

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

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Validate incoming restaurant rows, engineer features, and return bounded predictions."""
        validated = validate_inference_dataframe(df, require_votes=self.include_votes)
        cleaned, _ = clean_raw_dataset(validated, drop_qa_rows=False)
        X_feat = self.feature_engineer.transform(cleaned)
        if np.isnan(X_feat.to_numpy(dtype=float)).any():
            raise RuntimeError("Transformed feature matrix unexpectedly contains NaN values.")
        preds = np.asarray(self.model.predict(X_feat), dtype=float).ravel()
        preds = np.clip(preds, self.clip_min, self.clip_max)
        if not np.all(np.isfinite(preds)):
            raise RuntimeError("Model produced non-finite predictions.")
        return preds

    def predict_with_details(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return restaurant metadata alongside predicted score and descriptive rating tier."""
        preds = self.predict(df)
        out = pd.DataFrame({
            "Restaurant Name": df["Restaurant Name"].values if "Restaurant Name" in df.columns else "Unknown",
            "City": df["City"].values,
            "Price range": df["Price range"].values,
            "Predicted Rating": np.round(preds, 3),
            "Predicted Tier": [rating_tier_from_score(float(p)) for p in preds],
        })
        return out


def load_pipeline(model_path: str | Path) -> RestaurantRatingPipeline:
    """Load a serialized RestaurantRatingPipeline artifact from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved pipeline artifact not found at: {path}")
    payload = joblib.load(path)
    if isinstance(payload, RestaurantRatingPipeline):
        return payload
    if hasattr(payload, "feature_engineer") and hasattr(payload, "model"):
        return RestaurantRatingPipeline(
            feature_engineer=payload.feature_engineer,
            model=payload.model,
            model_name=str(getattr(payload, "model_name", "Unknown")),
            clip_min=float(getattr(payload, "clip_min", 0.0)),
            clip_max=float(getattr(payload, "clip_max", 4.9)),
            track=str(getattr(payload, "track", "unspecified")),
            metadata=dict(getattr(payload, "metadata", {})),
        )
    if isinstance(payload, dict) and "feature_engineer" in payload and "model" in payload:
        return RestaurantRatingPipeline(
            feature_engineer=payload["feature_engineer"],
            model=payload["model"],
            model_name=str(payload.get("model_name", "Unknown")),
            clip_min=float(payload.get("clip_min", 0.0)),
            clip_max=float(payload.get("clip_max", 4.9)),
            track=str(payload.get("track", "unspecified")),
            metadata=payload.get("metadata", {}),
        )
    raise ValueError(f"Unrecognized pipeline artifact structure in {path}")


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
