"""Streamlit web application for Restaurant Rating Prediction (Cognifyz ML Internship — Task 1).

Integrates the canonical leakage-free inference pipelines (`src/inference.py`), SHA-256 manifest
integrity verification (`models/manifest.json`), and lightweight drift monitoring (`src/monitoring.py`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.inference import (
    RestaurantRatingPipeline,
    compute_file_sha256,
    load_pipeline,
    rating_tier_from_score,
)
from src.monitoring import evaluate_labeled_batch
import src.event_store as event_store_mod
from src.event_store import PredictionEventStore

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB limit for batch CSV uploads
MAX_BATCH_ROWS = 5_000
MAX_BATCH_COLUMNS = 50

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
            "No-Votes cold-start proxy evaluated on rated venues without `Votes` (not a separately validated "
            "new-opening cohort). Performance is strongest when geographic context is represented in training; "
            "predictions for entirely unseen cities are less reliable."
        ),
    },
    "Track A — Full Dataset Hurdle/Regime (XGBoost)": {
        "filename": "best_full_pipeline.joblib",
        "key": "track_a",
        "requires_votes": True,
        "range_label": "0.0 – 4.9",
        "description": (
            "Track A predicts the dataset's full rating regime, including unrated restaurants "
            "(0.0 when Votes <= 3). Its high R² reflects separating unrated vs. rated venues and "
            "should not be interpreted as equivalent to rated-restaurant quality prediction (Track B)."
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
        color: #0f172a;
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
        ("geo_rated", "geo_cv_5fold_rated.csv"),
        ("geo_rated_folds", "geo_cv_5fold_rated_folds.csv"),
        ("shap_b", "shap_importance_rated.csv"),
    ):
        p = REPORTS_DIR / fname
        if p.exists():
            data[key] = pd.read_csv(p)
    manifest_path = MODELS_DIR / "manifest.json"
    if manifest_path.exists():
        data["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return data


def _configured_event_store_url() -> str | None:
    """Read a managed event-store URL from Streamlit secrets, if configured."""
    try:
        value = st.secrets.get("PREDICTION_EVENT_STORE_URL")
        return str(value) if value else None
    except Exception:
        return None


@st.cache_resource
def _get_cached_event_store(database_url: str | None, sqlite_path_key: str) -> PredictionEventStore:
    """Initialize and cache one PredictionEventStore per backend target."""
    if database_url:
        return PredictionEventStore(database_url=database_url)
    return PredictionEventStore(sqlite_path=sqlite_path_key)


def _artifact_version_sha(artifact_filename: str, fallback_version: str) -> str:
    """Look up the cached manifest SHA-256 checksum without re-hashing the .joblib on every click."""
    reports = load_reports()
    manifest_sha = (
        reports.get("manifest", {})
        .get("artifacts", {})
        .get(artifact_filename, {})
        .get("sha256")
    )
    if manifest_sha:
        return str(manifest_sha)
    artifact_path = MODELS_DIR / artifact_filename
    return compute_file_sha256(artifact_path) if artifact_path.exists() else fallback_version


def _persist_prediction_events(
    pipeline: RestaurantRatingPipeline,
    df_input: pd.DataFrame,
    predictions: np.ndarray,
    artifact_filename: str,
    idempotency_key: str | None = None,
) -> tuple[list[str], str | None, str | None, pd.DataFrame | None]:
    """Capture metadata-only prediction events without blocking inference on store failure."""
    cache = st.session_state.setdefault("prediction_event_cache", {})
    if len(cache) > 50:
        cache.pop(next(iter(cache)))
    if idempotency_key and idempotency_key in cache:
        saved = cache[idempotency_key]
        return saved["ids"], None, saved["backend"], saved.get("support")

    try:
        support = pipeline.input_support_report(df_input)
        model_version = _artifact_version_sha(
            artifact_filename,
            str(pipeline.metadata.get("artifact_schema_version", "unversioned")),
        )
        db_url = _configured_event_store_url()
        sqlite_key = str(event_store_mod.DEFAULT_SQLITE_PATH)
        store = _get_cached_event_store(db_url, sqlite_key)
        ids = store.record_predictions(
            predictions,
            model_name=pipeline.model_name,
            track=pipeline.track,
            model_version=model_version,
            support_diagnostics=support.to_dict(orient="records"),
        )
        if idempotency_key:
            cache[idempotency_key] = {
                "ids": ids,
                "backend": store.backend_description,
                "support": support,
            }
        return ids, None, store.backend_description, support
    except Exception as exc:
        logger.exception("Could not persist prediction event metadata")
        return [], str(exc), None, None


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
    except Exception:
        logger.exception("Unexpected failure during validated pipeline prediction")
        return (
            None,
            None,
            captured_warnings,
            "An unexpected error occurred during prediction. Please verify your input data and try again.",
        )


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
    st.sidebar.success("SHA-256 Checksum Integrity: Verified")
    if manifest_sha:
        st.sidebar.caption(f"Artifact SHA-256: `{manifest_sha[:16]}...` (integrity check only, not publisher signature)")

    if compat["critical_mismatches"]:
        st.sidebar.error(f"Critical compatibility issues: {compat['critical_mismatches']}")
    elif compat["warnings"]:
        st.sidebar.warning(
            f"Compatible with {len(compat['warnings'])} version notice(s) | "
            f"Schema `{pipeline.metadata.get('artifact_schema_version', 'N/A')}` | Model: `{pipeline.model_name}`"
        )
    else:
        status_label = "Strictly compatible" if compat["strictly_compatible"] else "Compatible"
        st.sidebar.info(
            f"Environment: {status_label} | Schema `{pipeline.metadata.get('artifact_schema_version', 'N/A')}` | "
            f"Model: `{pipeline.model_name}`"
        )

    with st.sidebar.expander("Environment Compatibility Details", expanded=bool(compat["warnings"])):
        if compat["warnings"]:
            for w in compat["warnings"]:
                st.warning(w)
        elif compat["critical_mismatches"]:
            for c in compat["critical_mismatches"]:
                st.error(c)
        else:
            st.write("All tracked core and model-specific package versions match the artifact build environment.")
        for note in compat.get("info_notices", []):
            st.caption(note)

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
        "Demonstration example",
        options=list(PRESET_RESTAURANTS.keys()),
        index=0,
    )
    st.caption("These presets are demonstration examples with representative and unseen-category inputs.")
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
    artifact_hash = _artifact_version_sha(
        cfg["filename"],
        str(pipeline.metadata.get("artifact_schema_version", "unversioned")),
    )
    single_key = hashlib.sha256(
        json.dumps(row_dict, sort_keys=True).encode("utf-8")
        + pipeline.track.encode("utf-8")
        + pipeline.model_name.encode("utf-8")
        + artifact_hash.encode("ascii")
    ).hexdigest()
    prediction_ids, event_error, event_backend, support = _persist_prediction_events(
        pipeline, df_single, preds, cfg["filename"], idempotency_key=single_key
    )
    score = float(preds[0])
    tier = rating_tier_from_score(score)
    if prediction_ids:
        st.caption(f"Prediction ID: {prediction_ids[0]} | Event store: {event_backend}")
        if support is not None and support.iloc[0]["support_status"] != "supported":
            st.warning(
                "Input support needs review: "
                + ", ".join(
                    name for name, active in support.iloc[0].items()
                    if name in {"unseen_city", "unseen_currency", "coordinates_missing", "cost_missing"}
                    and bool(active)
                )
                + (f"; unseen cuisines: {int(support.iloc[0]['unseen_cuisine_count'])}"
                   if int(support.iloc[0]["unseen_cuisine_count"]) else "")
            )
        if event_backend and event_backend.startswith("SQLite"):
            st.caption("SQLite is local development storage; use a managed PostgreSQL URL for durable hosted event history.")
    elif event_error:
        st.warning(f"Prediction succeeded, but event logging was unavailable: {event_error}")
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
                <div style="font-size:1.1rem;font-weight:600;color:#0f172a;margin-top:0.35rem;">{pipeline.model_name}</div>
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

    test_rmse = float(pipeline.metadata.get("frozen_test_rmse", 0.0)) if pipeline.metadata else 0.0
    if test_rmse > 0:
        st.caption(
            f"This is an estimated rating. On the held-out test set, this model's typical prediction error, "
            f"measured by aggregate RMSE, was approximately **{test_rmse:.3f}** rating points "
            f"(aggregate RMSE is not an individual prediction confidence interval)."
        )
    if not cfg["requires_votes"]:
        st.info(
            "Cold-start note: Track C accuracy is strongest when geographic context (city/country) is "
            "represented in training; predictions for entirely unseen cities are less reliable."
        )


def validate_raw_csv_headers(raw_bytes: bytes) -> str | None:
    """Validate raw CSV header row before pandas.read_csv() renames duplicates (e.g. City.1)."""
    if not raw_bytes:
        return "Uploaded CSV file is empty."
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except Exception:
            return "Could not decode uploaded CSV text encoding."
    first_non_empty = ""
    for line in text.splitlines():
        if line.strip():
            first_non_empty = line
            break
    if not first_non_empty:
        return "Uploaded CSV file contains no header row."
    headers = [h.strip() for h in next(csv.reader(io.StringIO(first_non_empty)))]
    if not headers:
        return "Uploaded CSV file contains no columns."
    if len(headers) > MAX_BATCH_COLUMNS:
        return f"Uploaded CSV has {len(headers)} columns, exceeding the maximum limit of {MAX_BATCH_COLUMNS} columns."
    counts = Counter(headers)
    dups = [col for col, cnt in counts.items() if cnt > 1]
    if dups:
        return f"Uploaded CSV contains duplicate column header(s): {dups}. Please remove duplicate columns before uploading."
    return None


def sanitize_csv_export_df(df: pd.DataFrame) -> pd.DataFrame:
    """Escape formula-leading strings (=, +, -, @, tab, CR) on a copy before CSV export."""
    exported = df.copy()
    formula_prefixes = ("=", "+", "-", "@", "\t", "\r")
    for col in exported.columns:
        if pd.api.types.is_object_dtype(exported[col]) or pd.api.types.is_string_dtype(exported[col]):
            exported[col] = exported[col].map(
                lambda v: (f"'{v}" if isinstance(v, str) and v.lstrip().startswith(formula_prefixes) else v)
            )
    return exported


def validate_batch_upload_limits(
    df_batch: pd.DataFrame,
    file_size_bytes: int | None = None,
) -> str | None:
    """Enforce application-level resource limits on uploaded CSV batches."""
    if file_size_bytes is not None and file_size_bytes > MAX_UPLOAD_BYTES:
        mb = file_size_bytes / (1024 * 1024)
        return f"Uploaded file size ({mb:.2f} MB) exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
    if df_batch.empty:
        return "Uploaded CSV contains 0 rows."
    if len(df_batch) > MAX_BATCH_ROWS:
        return f"Uploaded CSV has {len(df_batch):,} rows, exceeding the maximum batch limit of {MAX_BATCH_ROWS:,} rows."
    if df_batch.shape[1] > MAX_BATCH_COLUMNS:
        return f"Uploaded CSV has {df_batch.shape[1]} columns, exceeding the maximum limit of {MAX_BATCH_COLUMNS} columns."
    return None


def _render_batch_prediction_tab(
    pipeline: RestaurantRatingPipeline,
    cfg: dict[str, Any],
) -> None:
    st.subheader("Batch CSV Scoring & Drift Monitoring")
    st.write(
        f"Upload a CSV containing restaurant records matching the inference schema "
        f"(limits: max **{MAX_UPLOAD_BYTES // (1024 * 1024)} MB**, **{MAX_BATCH_ROWS:,} rows**, **{MAX_BATCH_COLUMNS} columns**). "
        "Predictions are validated via `validate_inference_dataframe()` and monitored in-session against the training baseline."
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

    file_size = getattr(uploaded, "size", None)
    if file_size is not None and file_size > MAX_UPLOAD_BYTES:
        mb = file_size / (1024 * 1024)
        st.error(f"Uploaded file size ({mb:.2f} MB) exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
        return

    raw_bytes = uploaded.getvalue()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        st.error(f"Uploaded file size ({mb:.2f} MB) exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
        return

    header_err = validate_raw_csv_headers(raw_bytes)
    if header_err:
        st.error(header_err)
        return

    try:
        df_batch = pd.read_csv(io.BytesIO(raw_bytes), nrows=MAX_BATCH_ROWS + 1)
    except Exception as exc:
        st.error(f"Could not parse uploaded CSV: {exc}")
        return

    limit_err = validate_batch_upload_limits(df_batch, file_size_bytes=file_size)
    if limit_err:
        st.error(limit_err)
        return

    preds, report, warn_msgs, err_msg = _run_validated_prediction(pipeline, df_batch)
    if err_msg:
        st.error(f"Batch validation error: {err_msg}")
        return

    assert preds is not None and report is not None
    artifact_hash = _artifact_version_sha(
        cfg["filename"],
        str(pipeline.metadata.get("artifact_schema_version", "unversioned")),
    )
    batch_key = hashlib.sha256(
        raw_bytes
        + pipeline.track.encode("utf-8")
        + pipeline.model_name.encode("utf-8")
        + artifact_hash.encode("ascii")
    ).hexdigest()
    prediction_ids, event_error, event_backend, support = _persist_prediction_events(
        pipeline, df_batch, preds, cfg["filename"],
        idempotency_key=batch_key,
    )
    out_df = df_batch.copy()
    if prediction_ids:
        out_df["Prediction ID"] = prediction_ids
    if support is not None:
        out_df["Input Support Status"] = support["support_status"].to_numpy()
        out_df["Unseen City"] = support["unseen_city"].to_numpy()
        out_df["Unseen Currency"] = support["unseen_currency"].to_numpy()
        out_df["Unseen Cuisine Count"] = support["unseen_cuisine_count"].to_numpy()
        out_df["Coordinates Missing"] = support["coordinates_missing"].to_numpy()
        out_df["Cost Missing"] = support["cost_missing"].to_numpy()
    out_df["Predicted Rating"] = np.round(preds, 3)
    out_df["Predicted Tier"] = [rating_tier_from_score(float(p)) for p in preds]

    if "Aggregate rating" in df_batch.columns:
        raw_rating = df_batch["Aggregate rating"]
        has_bool = pd.api.types.is_bool_dtype(raw_rating) or raw_rating.apply(
            lambda v: isinstance(v, (bool, np.bool_))
        ).any()
        if has_bool:
            st.warning("Column `Aggregate rating` contains boolean values; ground-truth accuracy check skipped.")
        else:
            actual_num = pd.to_numeric(raw_rating, errors="coerce")
            valid_mask = actual_num.notna() & np.isfinite(actual_num.to_numpy(dtype=float))
            if valid_mask.any():
                y_true = actual_num[valid_mask].to_numpy(dtype=float)
                y_pred = preds[valid_mask.to_numpy()]
                try:
                    labeled_rep = evaluate_labeled_batch(y_true, y_pred)
                except ValueError as exc:
                    st.warning(f"Skipped ground-truth accuracy check on `Aggregate rating`: {exc}")
                else:
                    out_df["Actual Rating"] = actual_num
                    out_df["Error (Pred - Actual)"] = np.where(
                        valid_mask, np.round(preds - actual_num.to_numpy(dtype=float), 3), np.nan
                    )
                    m_eval = labeled_rep["metrics"]
                    tier_match = float(
                        np.mean(
                            [
                                rating_tier_from_score(float(a)) == rating_tier_from_score(float(b))
                                for a, b in zip(y_true, y_pred)
                            ]
                        )
                        * 100.0
                    )
                    st.success(
                        f"Ground-truth accuracy check ({int(valid_mask.sum()):,} rows with `Aggregate rating`): "
                        f"**RMSE = {m_eval['rmse']:.4f}** | **MAE = {m_eval['mae']:.4f}** | "
                        f"**Within ±0.50 ★ = {m_eval['within_0_50_pct']:.1f}%** | **Tier Match = {tier_match:.1f}%**"
                    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows Scored", f"{len(out_df):,}")
    m2.metric("Mean Predicted Rating", f"{float(np.mean(preds)):.3f}")
    m3.metric("Latency (ms)", f"{report['latency_ms']:.1f}")
    m4.metric("Drift Alerts", f"{len(report['drift_alerts'])}")

    if prediction_ids:
        st.caption(f"Recorded {len(prediction_ids):,} prediction event(s) | Event store: {event_backend}")
        if support is not None and (support["support_status"] != "supported").any():
            review_rows = int((support["support_status"] != "supported").sum())
            st.warning(f"{review_rows:,} row(s) have unfamiliar categories or missing support fields; inspect the Input Support Status columns.")
        if event_backend and event_backend.startswith("SQLite"):
            st.info("The default SQLite event store is local and may be ephemeral on hosted app restarts. Configure PREDICTION_EVENT_STORE_URL with managed PostgreSQL for durable history.")
    elif event_error:
        st.warning(f"Predictions succeeded, but event logging was unavailable: {event_error}")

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
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        safe_export_df = sanitize_csv_export_df(out_df)
        st.download_button(
            label="Download Scored Predictions CSV",
            data=safe_export_df.to_csv(index=False).encode("utf-8"),
            file_name="predicted_restaurant_ratings.csv",
            mime="text/csv",
            type="primary",
        )
    with dl_col2:
        st.download_button(
            label="Download Batch Drift Telemetry (JSON)",
            data=json.dumps(report, indent=2).encode("utf-8"),
            file_name="batch_monitoring_report.json",
            mime="application/json",
        )


def _render_benchmarks_tab(reports: dict[str, Any]) -> None:
    st.subheader("Latest Evaluation Reports & Feature Interpretability")
    st.caption(
        "Validation metrics guide model selection. Test metrics come from the held-out test set and are reported separately."
    )
    st.info(
        "These benchmark tables and SHAP results come from the latest full evaluation refresh. "
        "They may describe a newer validation-selected candidate than the frozen model artifacts "
        "used for live predictions. The sidebar identifies the actual loaded prediction model and "
        "its frozen test metrics."
    )

    summary = reports.get("summary")
    if summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Refresh-Run Track B Winner", summary.get("best_rated_model", "N/A"))
        c2.metric("Refresh-Run Track C Winner", summary.get("best_coldstart_model", "N/A"))
        c3.metric("Refresh-Run Track A Winner", summary.get("best_full_model", "N/A"))
        c4.metric("Refresh-Run SHAP Model", summary.get("shap_model_explained", "N/A"))

    track_b = reports.get("track_b")
    if track_b is not None and not track_b.empty:
        st.markdown("#### Track B — Primary Rated Quality Benchmark (`Aggregate rating > 0`)")
        cols = [c for c in ["model", "val_rmse", "test_rmse", "test_mae", "test_r2", "train_sec"] if c in track_b.columns]
        st.dataframe(track_b[cols].round(4), use_container_width=True, hide_index=True)

        chart_df = track_b[["model", "test_r2"]].set_index("model")
        st.bar_chart(chart_df, height=260)

    track_c = reports.get("track_c")
    if track_c is not None and not track_c.empty:
        st.markdown("#### Track C — Pre-Launch Cold-Start Benchmark (No-Votes Proxy)")
        st.caption(
            "Evaluates rated venues without `Votes` as a no-Votes cold-start proxy (not a separately validated "
            "new-opening cohort). Performance is strongest when geographic context appears in training; "
            "predictions for entirely unseen cities are less reliable."
        )
        cols_c = [c for c in ["model", "val_rmse", "test_rmse", "test_mae", "test_r2", "train_sec"] if c in track_c.columns]
        st.dataframe(track_c[cols_c].round(4), use_container_width=True, hide_index=True)

    track_a = reports.get("track_a")
    if track_a is not None and not track_a.empty:
        st.markdown("#### Track A — Full-Dataset Benchmark (Includes `0.0` Unrated Regime)")
        st.caption(
            "Track A predicts the dataset's full rating regime, including unrated restaurants (`Votes <= 3` -> `0.0`). "
            "Its high R² should not be interpreted as equivalent to rated-restaurant quality prediction (Track B)."
        )
        cols_a = [c for c in ["model", "val_rmse", "test_rmse", "test_mae", "test_r2", "rated_slice_rmse", "rated_slice_r2"] if c in track_a.columns]
        st.dataframe(track_a[cols_a].round(4), use_container_width=True, hide_index=True)

    geo_rated = reports.get("geo_rated")
    if geo_rated is not None and not geo_rated.empty:
        st.markdown("#### Geographic Holdout CV (5-Fold `GroupKFold` by Unseen Cities — Rated Only)")
        st.caption(
            "Note the substantial fold-to-fold variance across held-out city groups (R² std ≈ 0.158), "
            "reflecting differences between major metro markets and smaller cities."
        )
        st.dataframe(geo_rated.round(4), use_container_width=True, hide_index=True)
        geo_folds = reports.get("geo_rated_folds")
        if geo_folds is not None and not geo_folds.empty:
            with st.expander("View Fold-Level Geographic Holdout Results"):
                st.dataframe(geo_folds.round(4), use_container_width=True, hide_index=True)

    shap_b = reports.get("shap_b")
    if shap_b is not None and not shap_b.empty:
        shap_model_name = (
            summary.get("shap_model_explained", "selected tree model") if summary else "selected tree model"
        )
        st.markdown(f"#### Top 15 Feature Associations (SHAP `TreeExplainer` on {shap_model_name})")
        st.caption(
            "Mean absolute SHAP values summarize how much each feature shifts model output across examples. "
            "They describe associations, not causes or an individual prediction's uncertainty."
        )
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
