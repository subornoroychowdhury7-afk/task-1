from __future__ import annotations

from sklearn.dummy import DummyRegressor

from src.inference import RestaurantRatingPipeline
from src.preprocessing import RestaurantFeatureEngineer, clean_raw_dataset

from tests.test_pipeline import _make_synthetic_df


def test_input_support_report_flags_unseen_and_missing_fields():
    raw = _make_synthetic_df(50)
    clean, _ = clean_raw_dataset(raw, drop_qa_rows=False)
    y = clean["Aggregate rating"].to_numpy(dtype=float)
    engineer = RestaurantFeatureEngineer(top_k_cuisines=5, ohe_min_frequency=2)
    x_train = engineer.fit_transform(clean, y)
    model = DummyRegressor(strategy="mean").fit(x_train, y)
    pipeline = RestaurantRatingPipeline(
        feature_engineer=engineer,
        model=model,
        model_name="test",
        track="test_track",
    )

    incoming = clean.iloc[:2].copy().reset_index(drop=True)
    incoming.loc[0, "City"] = "Atlantis"
    incoming.loc[0, "Currency"] = "Atlantian Credit"
    incoming.loc[0, "Cuisines"] = "Martian Fusion"
    incoming.loc[0, "Longitude"] = 0.0
    incoming.loc[0, "Latitude"] = 0.0
    incoming.loc[0, "Average Cost for two"] = 0.0

    report = pipeline.input_support_report(incoming)
    assert len(report) == 2
    assert report.iloc[0]["unseen_city"]
    assert report.iloc[0]["unseen_currency"]
    assert report.iloc[0]["unseen_cuisine_count"] > 0
    assert report.iloc[0]["coordinates_missing"]
    assert report.iloc[0]["cost_missing"]
    assert report.iloc[0]["support_status"] == "multiple_support_gaps"
    assert report.iloc[1]["support_status"] == "supported"
