"""Streamlit web application for Restaurant Rating Prediction (Cognifyz ML Internship — Task 1).

Integrates the canonical leakage-free inference pipelines (`src/inference.py`), SHA-256 manifest
integrity verification (`models/manifest.json`), and lightweight drift monitoring (`src/monitoring.py`).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.inference import (
    RestaurantRatingPipeline,
    load_pipeline,
    rating_tier_from_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRACK_CONFIGS: dict[str, dict[str, Any]] = {
    "Track B — Rated Restaurant Quality (LightGBM)": {
        "filename": "best_rated_pipeline.joblib",
        "key": "track_b",
        "requires_votes": True,
        "range_label": "1.8 – 4.9",
        "description": (
            "Primary quality benchmark trained on rated restaurants (Aggregate rating > 0). "
            "Uses customer engagement (`Votes`), geography, cuisines, and currency-normalized pricing."
        ),
    },
    "Track C — Pre-Launch Cold-Start (XGBoost, No Votes)": {
        "filename": "best_coldstart_pipeline.joblib",
        "key": "track_c",
        "requires_votes": False,
        "range_label": "1.8 – 4.9",
        "description": (
            "Designed for newly opening venues without historical `Votes`. "
            "Predicts quality solely from location, cuisines, pricing, and operational attributes."
        ),
    },
    "Track A — Full Dataset Hurdle/Regime (XGBoost)": {
        "filename": "best_full_pipeline.joblib",
        "key": "track_a",
        "requires_votes": True,
        "range_label": "0.0 – 4.9",
        "description": (
            "Full-dataset model covering both unrated venues (0.0 when Votes <= 3) and rated venues (1.8 – 4.9)."
        ),
    },
}

PRESET_RESTAURANTS: dict[str, dict[str, Any]] = {
    "Bistro Meridian (New Delhi, India)": {
        "Restaurant Name": "Bistro Meridian",
        "Country Code": 1,
        "City": "New Delhi",
        "Locality": "Khan Market",
        "Address": "14 Khan Market, New Delhi",
        "Longitude": 77.2270,
        "Latitude": 28.6000,
        "Cuisines": "Continental, Italian",
        "Average Cost for two": 1800.0,
        "Currency": "Indian Rupees(Rs.)",
        "Has Table booking": "Yes",
        "Has Online delivery": "No",
        "Is delivering now": "No",
        "Price range": 3,
        "Votes": 240,
    },
    "Unseen Tokyo Ramen (Tokyo, Unseen City/Currency)": {
        "Restaurant Name": "Unseen Tokyo Ramen",
        "Country Code": 392,
        "City": "Tokyo",
        "Locality": "Shibuya",
        "Address": "Shibuya Crossing",
        "Longitude": 139.7016,
        "Latitude": 35.6595,
        "Cuisines": "Japanese, Ramen",
        "Average Cost for two": 0.0,
        "Currency": "Japanese Yen(JPY)",
        "Has Table booking": "No",
        "Has Online delivery": "No",
        "Is delivering now": "No",
        "Price range": 4,
        "Votes": 120,
    },
    "Neighborhood Stall (Noida, Low Engagement)": {
        "Restaurant Name": "New Neighborhood Stall",
        "Country Code": 1,
        "City": "Noida",
        "Locality": "Sector 18",
        "Address": "Sector 18 Market, Noida",
        "Longitude": 77.3210,
        "Latitude": 28.5708,
        "Cuisines": "North Indian, Street Food",
        "Average Cost for two": 350.0,
        "Currency": "Indian Rupees(Rs.)",
        "Has Table booking": "No",
        "Has Online delivery": "Yes",
        "Is delivering now": "No",
        "Price range": 1,
        "Votes": 2,
    },
}

COMMON_CURRENCIES = [
    "Indian Rupees(Rs.)",
    "Dollar($)",
    "Pounds(£)",
    "NewZealand($)",
    "Emirati Diram(AED)",
    "Brazilian Real(R$)",
    "Rand(R)",
    "Turkish Lira(TL)",
    "Qatari Rial(QR)",
    "Indonesian Rupiah(IDR)",
    "Sri Lankan Rupee(LKR)",
    "Botswana Pula(P)",
    "Other / Unseen Currency",
]

TIER_COLORS = {
    "Excellent": "#15803d",
    "Very Good": "#0f766e",
    "Good": "#ca8a04",
    "Average": "#ea580c",
    "Poor": "#dc2626",
    "Not rated": "#475569",
}


st.set_page_config(
    page_title="Restaurant Rating Predictor — Cognifyz Task 1",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .tier-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        color: #ffffff;
        font-weight: 600;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading verified ML pipelines...")
def load_all_pipelines() -> dict[str, RestaurantRatingPipeline]:
    """Load all three deployment pipelines with SHA-256 manifest verification."""
    loaded: dict[str, RestaurantRatingPipeline] = {}
    for label, cfg in TRACK_CONFIGS.items():
        model_path = MODELS_DIR / cfg["filename"]
        loaded[label] = load_pipeline(
            model_path=model_path,
            manifest_path=MODELS_DIR / "manifest.json",
            require_trusted_manifest=True,
            strict_compatibility=False,
        )
    return loaded


@st.cache_data
def load_reports() -> dict[str, Any]:
    """Load frozen benchmark summaries and SHAP importances from reports/."""
    data: dict[str, Any] = {}
    summary_path = REPORTS_DIR / "summary.json"
    if summary_path.exists():
        data["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    for key, fname in (
        ("track_b", "track_b_rated_metrics.csv"),
        ("track_c", "track_c_coldstart_metrics.csv"),
        ("track_a", "track_a_full_metrics.csv"),
        ("shap_b", "shap_importance_rated.csv"),
    ):
        p = REPORTS_DIR / fname
        if p.exists():
            data[key] = pd.read_csv(p)
    manifest_path = MODELS_DIR / "manifest.json"
    if manifest_path.exists():
        data["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return data


def _run_validated_prediction(
    pipeline: RestaurantRatingPipeline,
    df_input: pd.DataFrame,
) -> tuple[np.ndarray | None, dict[str, Any] | None, list[str], str | None]:
    """Execute validated prediction + monitoring while capturing warnings and validation errors."""
    captured_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            preds, report = pipeline.predict_and_monitor(df_input, warn_unseen=True)
            captured_warnings = [str(w.message) for w in caught]
        return preds, report, captured_warnings, None
    except (ValueError, RuntimeError, TypeError) as exc:
        return None, None, captured_warnings, str(exc)


def _render_sidebar(
    pipelines: dict[str, RestaurantRatingPipeline],
    reports: dict[str, Any],
) -> tuple[str, RestaurantRatingPipeline, dict[str, Any]]:
    st.sidebar.title("Model & Pipeline Controls")
    selected_label = st.sidebar.radio(
        "Select Benchmark Track",
        options=list(TRACK_CONFIGS.keys()),
        index=0,
    )
    cfg = TRACK_CONFIGS[selected_label]
    pipeline = pipelines[selected_label]
    compat = pipeline.compatibility_report()

    st.sidebar.markdown(f"**Track Scope:** {cfg['description']}")
    st.sidebar.markdown("---")
    st.sidebar.subheader("Artifact Integrity & Compatibility")

    manifest_sha = (
        reports.get("manifest", {})
        .get("artifacts", {})
        .get(cfg["filename"], {})
        .get("sha256", "")
    )
    st.sidebar.success("SHA-256 Manifest: Verified")
    if manifest_sha:
        st.sidebar.caption(f"Checksum: `{manifest_sha[:16]}...`")

    if compat["compatible"]:
        st.sidebar.info(
            f"Schema `{pipeline.metadata.get('artifact_schema_version', 'N/A')}` | "
            f"Model: `{pipeline.model_name}`"
        )
    else:
        st.sidebar.warning(f"Compatibility notices: {compat['critical_mismatches']}")

    if pipeline.metadata:
        st.sidebar.metric(
            "Frozen Test R²",
            f"{pipeline.metadata.get('frozen_test_r2', 0.0):.4f}",
            delta=f"RMSE {pipeline.metadata.get('frozen_test_rmse', 0.0):.4f}",
            delta_color="inverse",
        )

    return selected_label, pipeline, cfg


def _render_single_prediction_tab(
    pipeline: RestaurantRatingPipeline,
    cfg: dict[str, Any],
) -> None:
    st.subheader("Predict Rating for a Single Restaurant")

    preset_name = st.selectbox(
        "Load a sample restaurant preset",
        options=list(PRESET_RESTAURANTS.keys()),
        index=0,
    )
    preset = PRESET_RESTAURANTS[preset_name]

    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            name = st.text_input("Restaurant Name", value=preset["Restaurant Name"])
            country_code = st.number_input(
                "Country Code", min_value=1, max_value=999, value=int(preset["Country Code"]), step=1
            )
            city = st.text_input("City", value=preset["City"])
            locality = st.text_input("Locality", value=preset["Locality"])
            address = st.text_input("Address", value=preset["Address"])

        with col2:
            latitude = st.number_input(
                "Latitude (-90 to 90)",
                min_value=-90.0,
                max_value=90.0,
                value=float(preset["Latitude"]),
                format="%.4f",
            )
            longitude = st.number_input(
                "Longitude (-180 to 180)",
                min_value=-180.0,
                max_value=180.0,
                value=float(preset["Longitude"]),
                format="%.4f",
            )
            cuisines = st.text_input("Cuisines (comma-separated)", value=preset["Cuisines"])
            currency_choice = st.selectbox(
                "Currency",
                options=COMMON_CURRENCIES,
                index=COMMON_CURRENCIES.index(preset["Currency"])
                if preset["Currency"] in COMMON_CURRENCIES
                else len(COMMON_CURRENCIES) - 1,
            )
            custom_currency = ""
            if currency_choice == "Other / Unseen Currency":
                custom_currency = st.text_input(
                    "Custom Currency Label",
                    value=preset["Currency"] if preset["Currency"] not in COMMON_CURRENCIES else "Japanese Yen(JPY)",
                )

        with col3:
            avg_cost = st.number_input(
                "Average Cost for two (0 = unknown)",
                min_value=0.0,
                max_value=1_000_000.0,
                value=float(preset["Average Cost for two"]),
                step=50.0,
            )
            price_range = st.slider(
                "Price range (1 = Budget, 4 = Fine Dining)",
                min_value=1,
                max_value=4,
                value=int(preset["Price range"]),
            )
            table_booking = st.selectbox(
                "Has Table booking", options=["Yes", "No"], index=0 if preset["Has Table booking"] == "Yes" else 1
            )
            online_delivery = st.selectbox(
                "Has Online delivery", options=["Yes", "No"], index=0 if preset["Has Online delivery"] == "Yes" else 1
            )
            delivering_now = st.selectbox(
                "Is delivering now", options=["Yes", "No"], index=0 if preset["Is delivering now"] == "Yes" else 1
            )
            if cfg["requires_votes"]:
                votes = st.number_input("Votes", min_value=0, max_value=100_000, value=int(preset["Votes"]), step=5)
            else:
                votes = None
                st.info("Track C (Cold-Start) does not use `Votes`.")

        submitted = st.form_submit_button("Predict Restaurant Rating", type="primary", use_container_width=True)

    if not submitted:
        return

    currency_val = custom_currency.strip() if currency_choice == "Other / Unseen Currency" else currency_choice
    row_dict: dict[str, Any] = {
        "Restaurant Name": name.strip() or "Unknown Restaurant",
        "Country Code": int(country_code),
        "City": city.strip(),
        "Locality": locality.strip() or "Unknown Locality",
        "Address": address.strip(),
        "Longitude": float(longitude),
        "Latitude": float(latitude),
        "Cuisines": cuisines.strip() or "Unknown",
        "Average Cost for two": float(avg_cost),
        "Currency": currency_val,
        "Has Table booking": table_booking,
        "Has Online delivery": online_delivery,
        "Is delivering now": delivering_now,
        "Price range": int(price_range),
    }
    if cfg["requires_votes"] and votes is not None:
        row_dict["Votes"] = int(votes)

    df_single = pd.DataFrame([row_dict])
    preds, report, warn_msgs, err_msg = _run_validated_prediction(pipeline, df_single)

    if err_msg:
        st.error(f"Input validation failed: {err_msg}")
        return

    assert preds is not None and report is not None
    score = float(preds[0])
    tier = rating_tier_from_score(score)
    tier_color = TIER_COLORS.get(tier, "#334155")

    res_col1, res_col2, res_col3 = st.columns([1.2, 1.2, 1.6])
    with res_col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size:0.85rem;color:#64748b;">Predicted Aggregate Rating</div>
                <div style="font-size:2.4rem;font-weight:700;color:#0f172a;">{score:.2f} / 4.9</div>
                <span class="tier-badge" style="background:{tier_color};">{tier}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with res_col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size:0.85rem;color:#64748b;">Pipeline & Telemetry</div>
                <div style="font-size:1.1rem;font-weight:600;margin-top:0.35rem;">{pipeline.model_name}</div>
                <div style="font-size:0.9rem;color:#475569;margin-top:0.25rem;">
                    Output Range: {cfg['range_label']}<br/>
                    Inference Latency: {report['latency_ms']:.2f} ms
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with res_col3:
        if latitude != 0.0 or longitude != 0.0:
            st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), zoom=11, height=160)
        else:
            st.info("Coordinates (0.0, 0.0) treated as missing sentinel by feature pipeline.")

    if warn_msgs:
        for w in warn_msgs:
            st.warning(w)


def _render_batch_prediction_tab(
    pipeline: RestaurantRatingPipeline,
    cfg: dict[str, Any],
) -> None:
    st.subheader("Batch CSV Scoring & Drift Monitoring")
    st.write(
        "Upload a CSV containing restaurant records matching the inference schema. "
        "Predictions are validated via `validate_inference_dataframe()` and monitored against the training baseline."
    )

    sample_df = pd.DataFrame(list(PRESET_RESTAURANTS.values()))
    if not cfg["requires_votes"]:
        sample_df = sample_df.drop(columns=["Votes"])

    st.download_button(
        label="Download Sample Input CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_restaurants_input.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload restaurant CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        df_batch = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not parse uploaded CSV: {exc}")
        return

    if df_batch.empty:
        st.error("Uploaded CSV contains 0 rows.")
        return

    preds, report, warn_msgs, err_msg = _run_validated_prediction(pipeline, df_batch)
    if err_msg:
        st.error(f"Batch validation error: {err_msg}")
        return

    assert preds is not None and report is not None
    out_df = df_batch.copy()
    out_df["Predicted Rating"] = np.round(preds, 3)
    out_df["Predicted Tier"] = [rating_tier_from_score(float(p)) for p in preds]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows Scored", f"{len(out_df):,}")
    m2.metric("Mean Predicted Rating", f"{float(np.mean(preds)):.3f}")
    m3.metric("Latency (ms)", f"{report['latency_ms']:.1f}")
    m4.metric("Drift Alerts", f"{len(report['drift_alerts'])}")

    if report.get("small_batch_warning"):
        st.info("Small batch (< 20 rows): PSI and mean-shift drift metrics may be noisy.")

    if report["drift_alerts"]:
        with st.expander(f"Monitoring Drift Alerts ({len(report['drift_alerts'])})", expanded=True):
            for alert in report["drift_alerts"]:
                st.warning(alert)

    if warn_msgs:
        with st.expander(f"Unfamiliar Category Notices ({len(warn_msgs)})", expanded=False):
            for w in warn_msgs:
                st.info(w)

    st.dataframe(out_df.head(100), use_container_width=True)
    st.download_button(
        label="Download Scored Predictions CSV",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="predicted_restaurant_ratings.csv",
        mime="text/csv",
        type="primary",
    )


def _render_benchmarks_tab(reports: dict[str, Any]) -> None:
    st.subheader("Frozen Benchmark Results & Feature Interpretability")

    summary = reports.get("summary")
    if summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Track B Winner (Rated)", summary.get("best_rated_model", "LightGBM"))
        c2.metric("Track C Winner (Cold-Start)", summary.get("best_coldstart_model", "XGBoost"))
        c3.metric("Track A Winner (Full)", summary.get("best_full_model", "XGBoost"))
        c4.metric("SHAP Explained Model", summary.get("shap_model_explained", "LightGBM"))

    track_b = reports.get("track_b")
    if track_b is not None and not track_b.empty:
        st.markdown("#### Track B — Primary Rated Quality Benchmark (`Aggregate rating > 0`)")
        cols = [c for c in ["model", "val_rmse", "test_rmse", "test_mae", "test_r2", "train_sec"] if c in track_b.columns]
        st.dataframe(track_b[cols].round(4), use_container_width=True, hide_index=True)

        chart_df = track_b[["model", "test_r2"]].set_index("model")
        st.bar_chart(chart_df, height=260)

    shap_b = reports.get("shap_b")
    if shap_b is not None and not shap_b.empty:
        st.markdown("#### Top 15 Feature Associations (SHAP `TreeExplainer`)")
        top15 = shap_b.head(15).copy()
        st.bar_chart(top15.set_index("feature")[["mean_abs_shap"]], height=300)


def main() -> None:
    st.title("🍽️ Restaurant Rating Prediction Dashboard")
    st.caption(
        "Cognifyz ML Internship — Task 1 | Leakage-free 3-track inference with SHA-256 manifest verification & drift monitoring"
    )

    try:
        pipelines = load_all_pipelines()
    except Exception as exc:
        st.error(f"Failed to load verified model pipelines: {exc}")
        st.stop()

    reports = load_reports()
    _, pipeline, cfg = _render_sidebar(pipelines, reports)

    tab1, tab2, tab3 = st.tabs([
        "Single Restaurant Prediction",
        "Batch CSV & Drift Monitoring",
        "Model Benchmarks & SHAP",
    ])
    with tab1:
        _render_single_prediction_tab(pipeline, cfg)
    with tab2:
        _render_batch_prediction_tab(pipeline, cfg)
    with tab3:
        _render_benchmarks_tab(reports)


if __name__ == "__main__":
    main()
