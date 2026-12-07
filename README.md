# Predict Restaurant Ratings (Task 1)

[![CI — Tests & Portable Linux Verification](https://github.com/subornoroychowdhury7-afk/task-1/actions/workflows/ci.yml/badge.svg)](https://github.com/subornoroychowdhury7-afk/task-1/actions/workflows/ci.yml)

A modular, leakage-free, and unit-tested **deployment-oriented ML pipeline** for **Cognifyz Technologies Machine Learning Internship — Task 1: Predict Restaurant Ratings**, supporting lightweight inference (`requirements-inference.txt`), a Streamlit dashboard (`app.py`), local Python CLI training, automated Linux CI via GitHub Actions + `pytest`, Jupyter Notebook exploration, and Google Colab execution from a single canonical source implementation in [`src/`](src/). *(Scope note: this repository includes the training/evaluation pipeline, SHA-256 artifact integrity manifest, validated inference CLI, and lightweight diagnostic monitoring.)*

---

## 1. Benchmark Architecture & Key Results

All primary benchmarks use a stratified **70% / 15% / 15% row-level** Train / Validation / Test split (`6,685 / 1,432 / 1,433` rows after removing 1 confirmed QA staging record). This estimates outlet-level generalization under a random row split; it is **not group-disjoint by restaurant name or geography**, so related outlets may appear across partitions. Unseen-brand and unseen-city generalization are evaluated separately with restaurant-name-grouped and `(Country Code, City)`-grouped CV below. All imputers, spatial densities, currency standardizers, encoders, and scalers are fit **exclusively on the relevant training partition/fold**. Models are selected by **Validation RMSE (`val_rmse`)** rather than test-set performance. After freezing all test and CV metrics, final saved inference artifacts are retrained on **Train + Val (`85%`)** using the validation-determined iteration budgets.

| Benchmark Track & Analytical Role | Validation-Selected Winner | Val RMSE | Test MSE | Test RMSE | Test MAE | Test $R^2$ | Brand-Cluster 95% CI ($R^2$) | Row 5-Fold CV $R^2$ | Brand-Grouped `GroupKFold` $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track B — Primary Quality Benchmark** (`Aggregate rating > 0`, $n=7,403$) | **LightGBM** *(XGBoost: Test `0.3152`, $R^2$ `0.6689`)* | `0.3262` | `0.0998` | `0.3160` | `0.2362` | **`0.6674`** | `[0.6312, 0.6988]` | `0.6621 ± 0.0297` | `0.6201 ± 0.0379` *(3×5 rep. GroupKFold, XGB)* |
| **Track C — No-Votes Cold-Start Proxy** (No `Votes`, $n=7,403$) | **XGBoost** | `0.3690` | `0.1259` | `0.3549` | `0.2755` | **`0.5804`** | `[0.5426, 0.6158]` | — | `0.5275 ± 0.0293` *(3×5 rep. GroupKFold, XGB)* |
| **Track A — Full-Dataset Benchmark** (Includes `0.0` Unrated, $n=9,550$) | **XGBoost** *(Hurdle: Test `0.2763`, $R^2$ `0.9666`)* | `0.2865` | `0.0768` | `0.2772` | `0.1834` | **`0.9664`** | `[0.9616, 0.9712]` | `0.9651 ± 0.0020` | `0.9611 ± 0.0049` *(5-fold GroupKFold)* |
| **Repeated Unseen-Brand Sensitivity** (5-split `GroupShuffleSplit` by normalized `Restaurant Name`) | **XGBoost** (mean `1,909.2` unseen outlets/split) | — | — | `0.3096 ± 0.0115` (all) / `0.3512 ± 0.0129` (rated) | — | — | — | — | `0.9579 ± 0.0039` (all) / `0.6047 ± 0.0331` (rated) |
| **Geographic Holdout CV** (5-fold `GroupKFold` by `(Country Code, City)`, rated only) | **HistGradientBoosting** *(unseen cities)* | — | — | `0.3864 ± 0.0215` (rated) | `0.2893 ± 0.0118` | — | — | — | `0.4068 ± 0.1582` (unseen cities) |


### Latest full evaluation refresh (2026-12-04)

The automated full rerun produced the following **refresh-run** held-out results (selected strictly by validation RMSE). These are reported separately from the frozen model artifacts currently committed under `models/`; the refresh workflow deliberately writes candidate artifacts to a temporary runner directory and does not replace the deployed artifact set.

| Track | Refresh-run winner | Validation RMSE | Test RMSE | Test MAE | Test R² |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Track B — Rated quality | XGBoost | 0.3247 | 0.3141 | 0.2334 | 0.6712 |
| Track C — Cold-start (no Votes) | XGBoost | 0.3671 | 0.3545 | 0.2755 | 0.5813 |
| Track A — Full dataset | XGBoost | 0.2868 | 0.2771 | 0.1832 | 0.9664 |

**Snapshot distinction:** the benchmark table above and the current Streamlit artifact set retain the previously frozen Track B LightGBM result (Test RMSE 0.3160, MAE 0.2362, R² 0.6674). The refresh rerun independently selected XGBoost by validation RMSE and its test result is recorded in `reports/track_b_rated_metrics.csv`. Do not imply that the currently deployed app has been switched to the refresh-run XGBoost candidate; tracked model artifacts were intentionally left unchanged.

### Refreshed pooled out-of-fold (OOF) generalization

Pooled OOF metrics below aggregate each held-out prediction once. They are distinct from fold-macro means and standard deviations, which weight folds equally. All rated OOF reports cover 7,403 rows; full-dataset reports cover 9,550 rows.

| Evaluation design (refresh run) | Model | Pooled OOF RMSE | Pooled OOF MAE | Pooled OOF R² | Coverage |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Restaurant-name GroupKFold, rated | XGBoost | 0.3416 | 0.2452 | 0.6173 | 7,403 rows / 5,692 name groups |
| Repeated restaurant-name GroupKFold, rated (3×5) | XGBoost | 0.3405 ± 0.0018 | 0.2454 ± 0.0015 | 0.6198 ± 0.0039 | 7,403 rows per repeat |
| Repeated restaurant-name GroupKFold, cold-start | XGBoost | 0.3791 ± 0.0013 | 0.2887 ± 0.0007 | 0.5285 ± 0.0031 | 7,403 rows per repeat |
| Geographic GroupKFold, rated | HistGradientBoosting | 0.4081 | 0.2996 | 0.4537 | 7,403 rows / 141 cities |

For repeated OOF rows, the ± values are the standard deviation across the three repeat-level pooled estimates—not fold-level dispersion and not a confidence interval. Restaurant Name remains a proxy for chain identity, not a verified chain identifier. Geographic pooled OOF metrics should be preferred over a simple macro-average of fold R² when fold sizes differ substantially.


### Baseline Comparison (Frozen Test Split)

A training-fold mean predictor (scikit-learn DummyRegressor with strategy="mean") is evaluated through the same benchmark pipeline and frozen test split. This establishes the minimum reference that each learned model must beat.

| Track | Mean-baseline Test RMSE | Selected model | Model Test RMSE | RMSE reduction vs baseline | Model Test MAE | Model Test R² |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Track B — Rated quality** | 0.5479 | LightGBM | **0.3160** | **42.3%** | 0.2362 | 0.6674 |
| **Track C — Cold-start** | 0.5479 | XGBoost | **0.3549** | **35.2%** | 0.2755 | 0.5804 |
| **Track A — Full dataset** | 1.5122 | XGBoost | **0.2772** | **81.7%** | 0.1834 | 0.9664 |

The baseline rows are already included in the frozen per-track CSV reports (Naive Mean Baseline). This table surfaces them for quick evaluator review. Track A's large improvement is not a like-for-like measure of rated-quality prediction because the full target contains the unrated/rated regime split described below; Track B remains the primary quality benchmark.


### Interpreting the Three Tracks & Group Validation Correctly
1. **Why Track B (`R² = 0.6674`) is the Primary Quality Benchmark**: Across all `9,551` raw rows, **100.0%** of the `2,148` unrated restaurants (`Aggregate rating == 0.0`) have `Votes <= 3`, while **100.0%** of the `7,403` rated restaurants (`1.8`–`4.9`) have `Votes >= 4` with zero exceptions. Much of Track A's `R² = 0.9664` reflects detecting that exact rating-status threshold; Track B isolates true quality prediction among rated venues.
2. **Why Track C (`R² = 0.5804`) Matters for No-Votes Inference**: `Votes` reflects customer engagement and may be unavailable at inference time. Track C evaluates a no-Votes proxy using geography, cuisines, currency-normalized pricing, and operational attributes. It is not an independently sampled or externally validated cohort of genuinely new restaurants, so interpret it as a cold-start-style benchmark rather than proven pre-launch performance.
3. **Why Grouped and Geographic Validation Complement Row-Level CV**: Row-level CV can place outlets with the same restaurant name in both training and validation folds. The frozen benchmark table reports fold-macro grouped-CV summaries (Track B: `0.6201 ± 0.0379`; Track C: `0.5275 ± 0.0293`), while the 2026-12-04 refresh section reports repeat-level pooled OOF R² (`0.6198 ± 0.0039` and `0.5285 ± 0.0031`, respectively). These are different aggregation summaries and must not be substituted for one another. Repeated GroupKFold reuses the same dataset/groups and does not represent 15 independent experiments. Restaurant Name is a proxy for chain identity, not a verified chain identifier. Geographic GroupKFold by `(Country Code, City)` excludes each evaluated city from that fold's training data.
   > **Fold-macro vs pooled OOF metrics**: Fold-level CV summaries give every fold equal weight, while pooled out-of-fold (OOF) metrics concatenate held-out predictions and weight each row once. This distinction matters when GroupKFold folds have unequal row counts. The training functions now emit pooled OOF RMSE, MAE, and R² for restaurant-name-grouped CV (group_oof_*), repeated restaurant-name-grouped CV (repeat-level pooled estimates and dispersion in repeated_group_oof_*), and geographic holdout CV (geo_oof_*). The 2026-12-04 full refresh has now regenerated the checked-in CSVs on the review branch. The pooled values are measured outputs from that run; see the refresh table above and the matching CSV columns.
   > **Geographic evaluation caveat**: The geographic fold file has highly unequal test sizes. The refresh reports both fold-macro R² (0.4068 ± 0.1582) and pooled OOF R² (0.4537); these are different estimands. Prefer pooled OOF for an overall row-weighted summary, while retaining fold-macro dispersion to show geographic variability.
   > **Brand-proxy limitation**: Restaurant Name is only a proxy for real-world chain identity because the dataset has no explicit chain identifier. Unrelated restaurants may share generic names, and a chain may use different naming conventions across outlets. Interpret these results as unseen-restaurant-name-group generalization.
4. **Metric Scope & Uncertainty Clarification**: Conventional Adjusted $R^2$ is computed strictly for linear models (`LinearRegression`, `RidgeCV`), while nonlinear models are compared using RMSE, MAE, $R^2$, 5-fold row + restaurant-name-group cross-validation, and 95% bootstrap CIs. Note the distinction between **row-level bootstrap 95% CIs** (which assume independent rows) and **restaurant-name-cluster** / **geographic-cluster** bootstrap 95% CIs (which account for within-chain or within-city correlation); neither is a guaranteed prediction interval for an individual restaurant.


### Validation Scope & What the Dataset Cannot Prove

The supplied 9,551-row dataset has no observation date/time field and no separate external evaluation dataset is included. A defensible temporal holdout or external-dataset validation therefore cannot be claimed from the supplied material. The project instead reports (1) a stratified held-out test split, (2) restaurant-name-grouped validation, (3) unseen-city geographic GroupKFold, and (4) CI checks that reload the saved artifacts and evaluate them on the fixed held-out split. The last item verifies serialization and inference reproducibility; it is **not** independent external validation. A future external validation should use a separately sourced, permissioned dataset with compatible feature definitions and documented provenance.


---

## 2. Critical Engineering & Statistical Safeguards

- **Single Canonical Implementation**: All cleaning, feature engineering, model classes, evaluation, and inference live in [`src/`](src/). [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) imports directly from `src/` (cloning automatically in Google Colab) so notebook and CLI cannot drift.
- **Optional Heavy Frameworks & Lightweight Inference**: [`src/models.py`](src/models.py) imports `xgboost`, `lightgbm`, `torch`, and `tensorflow`/`keras` optionally so saved pipelines and core `scikit-learn` models run cleanly using [`requirements-inference.txt`](requirements-inference.txt) without installing TensorFlow, PyTorch, or Jupyter.
- **Artifact Compatibility, SHA-256 Integrity Manifest & Strict Inference Validation**: Every saved `.joblib` pipeline stores `artifact_schema_version` (`2.0.0`), `feature_schema_version`, `feature_schema_fingerprint`, `model_class`, and Python/package versions. `models/manifest.json` stores SHA-256 checksums for **checksum-based integrity verification** before `joblib.load()` deserialization (`load_pipeline(..., require_trusted_manifest=True)`), confirming the model matches the manifest (note: cryptographic proof of publisher authenticity requires signing the manifest or storing its expected hash in a separately trusted location). `strict_compatibility=True` enforces all schema and version metadata, while `validate_inference_dataframe()` and `validate_raw_training_dataframe()` reject duplicate columns, out-of-bounds coordinates, malformed/non-finite costs, boolean-as-numeric values, and negative/fractional `Country Code` or `Votes`.
- **Lightweight Operational Monitoring (`src/monitoring.py`)**: `build_reference_profile()` and `monitor_inference_batch()` provide a lightweight diagnostic baseline (held-out validation prediction reference, numeric PSI, categorical PSI with sparse/unseen categories pooled into a tail bucket, Z-score mean shifts, missingness spikes, and optional JSONL logging) rather than a full production alerting platform. The categorical tail pooling reduces high-cardinality sampling noise; PSI remains a distribution-shift diagnostic, not a measure of model accuracy.
- **Prediction Events & Delayed-Label Quality Monitoring**: `src/event_store.py` assigns stable Prediction IDs, stores prediction/model metadata and input-support flags, attaches later labels by ID, and computes retrospective quality metrics. It stores no raw restaurant inputs or labels included in the original scoring request. See [VALIDATION_ROADMAP.md](VALIDATION_ROADMAP.md). Local SQLite is not durable on ephemeral hosting; configure managed PostgreSQL for retained hosted history.
- **Input-Support Diagnostics**: `RestaurantRatingPipeline.input_support_report()` flags unseen cities, currencies and cuisines plus missing coordinates/cost. These are out-of-domain review signals, not confidence scores or calibrated prediction intervals.
- **Explicit Artifact Registry**: `models/model_registry.json` distinguishes active frozen artifacts from unpromoted candidate evaluations. See [MODEL_REGISTRY.md](MODEL_REGISTRY.md) for promotion and rollback rules.
- **Deterministic Neural Reproducibility**: `PyTorchTabularRegressor` seeds Python, NumPy, PyTorch, CuDNN, deterministic algorithms (`warn_only=True`), and an explicit `torch.Generator` for `DataLoader(..., shuffle=True)`; `KerasTabularRegressor` seeds Keras and enables `tf.config.experimental.enable_op_determinism()`.
- **Vectorized Preprocessing & Composite Geography Keys**: Coordinate and cost lookups in [`src/preprocessing.py`](src/preprocessing.py) are fully vectorized via composite `(Country Code, City)`, `(Country Code, City, Locality)`, and `(Currency, Price range)` maps, preventing cross-country city/locality collisions and cross-currency median mixing.
- **Associational Interpretability**: SHAP (`TreeExplainer`) and permutation importance quantify how the model associates features (such as correlated engagement features `{Votes, log_votes, votes_rel_to_city}` and geographic encodings) with predicted ratings rather than implying causal effects.



### Delayed-label quality check

After a downstream system has joined actual ratings to their original predictions by a unique stable prediction ID, evaluate the matched batch:

```bash
python -m scripts.evaluate_labeled_batch labeled_predictions.csv \
  --id-col "Prediction ID" \
  --actual-col "Aggregate rating" \
  --prediction-col "Predicted Rating" \
  --max-mae 0.35 --max-rmse 0.45 \
  --output reports/labeled_batch_metrics.json
```

The configured thresholds are examples only and must be selected from a documented business objective. Read [POST_DEPLOYMENT_MONITORING.md](POST_DEPLOYMENT_MONITORING.md) for the required data contract and limitations.

### Prediction event capture and delayed labels

The Streamlit dashboard now adds a stable `Prediction ID` to scored CSV rows and writes metadata-only events to the configured event store. For local development, SQLite is used by default:

```bash
python -m src.event_store --sqlite-path data/prediction_events.sqlite3 evaluate
```

For durable shared hosted storage, install the optional PostgreSQL driver and configure a managed database URL through the deployment's secret manager:

```bash
pip install -e ".[postgres]"
export PREDICTION_EVENT_STORE_URL="postgresql://USER:PASSWORD@HOST:5432/DATABASE"
```

Attach future labels exported with the original `Prediction ID`:

```bash
python -m src.event_store ingest-labels delayed_labels.csv \
  --id-col "Prediction ID" --actual-col "Aggregate rating"
python -m src.event_store evaluate --output reports/delayed_label_store_metrics.json
```

SQLite files are local development storage and may be lost on hosted app restarts. The event store records prediction metadata and support flags, not raw restaurant inputs; use a governed upstream data system if a separate input audit trail is required. See [VALIDATION_ROADMAP.md](VALIDATION_ROADMAP.md).

---

## 3. Repository Structure

```text
task-1/
├── .devcontainer/devcontainer.json            # Python 3.12 Codespaces/Dev Container configuration
├── .github/workflows/ci.yml                   # Linux GitHub Actions CI (tests, Ruff lint, AppTest, notebook & holdout eval)
├── .github/workflows/refresh-evaluation-reports.yml # Manual full report refresh; model artifacts remain untouched
├── .github/workflows/refresh-presentation-snapshot.yml # Synchronize presentation & text audit snapshots
├── Dataset .csv                               # Raw restaurant dataset (9,551 rows x 21 cols)
├── Machine Learning.pdf                       # Cognifyz Task List & Guidelines
├── DATASET_PROVENANCE.md                      # Dataset source history, age & reuse boundaries
├── Task1_Predict_Restaurant_Ratings.ipynb     # Narrative EDA & evaluation notebook (imports src/)
├── PROJECT_SCHEDULE.md                        # Synchronized WBS, timeline, risk register & checklist
├── README.md                                  # Architecture, benchmark summary & usage guide
├── MODEL_REGISTRY.md                          # Frozen artifact registry and promotion policy
├── VALIDATION_ROADMAP.md                      # External validation protocol, OOD support & event capture
├── POST_DEPLOYMENT_MONITORING.md               # Delayed-label monitoring contract and limitations
├── app.py                                     # Streamlit interactive prediction & monitoring dashboard
├── pyproject.toml                             # Packaging metadata, Ruff lint & optional extras
├── requirements-inference.txt                 # Minimal portable inference dependencies (no TF/PyTorch/Jupyter)
├── requirements-inference-linux.lock          # Pinned Linux (x86_64, Py3.12) inference lockfile via uv
├── requirements-app-linux.lock                # Pinned Linux (x86_64, Py3.12) Streamlit runtime lockfile via uv
├── requirements.txt                           # Runtime dependencies for Streamlit Cloud & portable tabular inference
├── requirements-lock.txt                      # Windows (win_amd64, Py3.12) frozen snapshot (NOT cross-platform)
├── conda/environment.yml                      # Conda / Anaconda specification (kept out of root for fast Streamlit Cloud builds)
├── LICENSE                                    # MIT License for repository code
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                       # Cleaning, raw validation, Unicode name normalization & RestaurantFeatureEngineer
│   ├── models.py                              # Optional-import model zoo, neural determinism & cluster bootstrap
│   ├── train_evaluate.py                      # Portable CLI training, repeated GroupKFold, geo holdout CV & train+val retrain
│   ├── monitoring.py                          # Input/prediction drift plus delayed-label quality metrics
│   ├── event_store.py                          # Prediction IDs, SQLite/PostgreSQL event capture & label ingestion
│   └── inference.py                           # Validated RestaurantRatingPipeline, SHA-256 manifest & compatibility checks
├── scripts/
│   ├── create_demo_batches.py                  # Reproducible stable/controlled-shift 500-row CSV demo batches
│   ├── evaluate_labeled_batch.py               # Retrospective labeled-batch CLI quality evaluation
│   ├── extract_presentation_text.py            # Extract editable slide text for final content audit
│   └── refresh_presentation_snapshot.py        # Update deck snapshot numbers and post-save verify
├── EVALUATOR_WALKTHROUGH.md                    # Live evaluator walkthrough; no recording required
├── tests/
│   ├── __init__.py
│   ├── test_app.py                            # Streamlit AppTest UI, upload limit, CSV sanitization & track tests
│   ├── test_pipeline.py                       # Core leakage, preprocessing, inference & artifact tests
│   ├── test_new_functionality.py              # Repeated GroupKFold, manifest tampering, monitoring, Unicode & validation tests
│   ├── test_event_store.py                    # Prediction event persistence and delayed-label tests
│   ├── test_input_support.py                  # Out-of-domain support diagnostic tests
│   ├── test_labeled_monitoring.py             # Labeled-batch evaluation CLI & threshold alert tests
│   └── test_model_registry.py                 # Registry-to-manifest SHA-256 consistency tests
├── models/                                    # Train+Val pipelines, manifest.json and model_registry.json
└── reports/                                   # Frozen test/CV/GroupKFold/geo-holdout CSVs, summary.json & figures/
```

---

## 4. Quickstart: Installation, Training, Testing & Inference

### 1. Core / Lightweight Inference Setup (Recommended for Deployment / CI)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements-inference.txt
# Or core-only (no XGBoost/LightGBM): pip install -r requirements.txt
```

### 2. Full Training & Notebook Setup (`venv` or `conda`)
```bash
# Option A: Full editable install with all extras (boost, dl, explain, notebook, dev)
pip install -e ".[boost,dl,explain,notebook,dev]"

# Option B: Conda / Anaconda
conda env create -f conda/environment.yml
conda activate cognifyz-task1-restaurant-ratings
```
> **Dependency Strategy (`requirements-inference-linux.lock` vs `requirements-lock.txt` vs `requirements.txt`)**:
> - **`requirements-inference-linux.lock`**: Pinned Linux (`x86_64`, Python 3.12) lockfile generated via `uv pip compile` and enforced in the Python 3.12 Linux inference CI job for reproducible inference installs.
> - **`requirements-app-linux.lock`**: Pinned Linux (`x86_64`, Python 3.12) Streamlit runtime lockfile generated via `uv pip compile` and enforced in the `streamlit-app-linux` CI job.
> - **`requirements-lock.txt`**: Platform-specific `uv pip compile` snapshot captured on **Windows (`win_amd64`, Python 3.12)** for exact Windows full-environment reproduction only.
> - **`requirements.txt`**: Portable lower-bounded runtime specification consumed automatically by Streamlit Community Cloud (`app.py`).
> - **`pyproject.toml` extras**: Use `pip install -e ".[boost,dl,explain,notebook,dev,app]"` for full training, notebook execution, and development across Linux, macOS, Windows, and Colab.

### 3. Run Automated Tests
```bash
pytest -v tests/
```

### 4. Reproduce Training & Evaluation (Portable Paths)
```bash
python -m src.train_evaluate --csv "Dataset .csv" --out-dir reports --model-dir models
```
*(Pass `--skip-keras` to skip TensorFlow/Keras MLP training in lightweight environments.)*

### 5. Validated Inference Example
```python
import pandas as pd
from src.inference import load_pipeline

pipeline = load_pipeline(
    "models/best_rated_pipeline.joblib",
    require_trusted_manifest=True,
    strict_compatibility=False,
)
print("Compatible:", pipeline.compatibility_report()["compatible"])

new_restaurants = pd.DataFrame([{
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
}])
predictions = pipeline.predict(new_restaurants)
print(predictions)
```
For no-Votes inference scenarios, use `load_pipeline("models/best_coldstart_pipeline.joblib")`. You can also test the validated inference CLI directly via `python -m src.inference`.

### 6. Streamlit Web Dashboard (Live App & Local Run)
- **Live App**: [https://task001.streamlit.app/](https://task001.streamlit.app/)

| Track B — Rated Quality (`LightGBM`) | Track C — No-Votes Proxy (`XGBoost`) | Track A — Full Dataset (`XGBoost`) |
| :---: | :---: | :---: |
| ![Track B Live Prediction](reports/figures/streamlit_track_b_2026-12-04.png) | ![Track C Live Prediction](reports/figures/streamlit_track_c_2026-12-04.png) | ![Track A Live Prediction](reports/figures/streamlit_track_a_2026-12-04.png) |

Run the interactive dashboard locally on Windows/macOS/Linux:
```bash
pip install -r requirements.txt
streamlit run app.py
```
`app.py` integrates all three SHA-256-verified frozen prediction pipelines (`models/manifest.json`), single-restaurant prediction with coordinate map and validation error handling, batch CSV scoring with PSI drift monitoring (`src/monitoring.py`), and the latest report-driven benchmark/SHAP views. The benchmark views identify the refreshed evaluation snapshot separately from the frozen artifacts used for live predictions.

To deploy to **Streamlit Community Cloud**:
1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
2. Click **New app**, select repository `subornoroychowdhury7-afk/task-1`, branch `main`, and main file path `app.py`.
3. In **Advanced settings**, select **Python 3.12**. The saved model artifacts were built and validated with Python 3.12, and the pinned runtime dependencies in `requirements.txt` match the tracked Python 3.12 application lockfile.
4. Click **Deploy!** (Streamlit Cloud installs `requirements.txt` and uses `.streamlit/config.toml`).
5. After deployment, verify the app loads all three model artifacts and that the sidebar reports successful SHA-256 integrity checks and no critical compatibility errors.
6. For an existing deployment, check its configured Python version before making changes. Do not delete the working app until a replacement deployment has been verified and its URL, secrets, and settings have been accounted for.
7. The currently configured deployment URL is listed above. After any replacement deployment, update the URL and screenshots only after verifying all three predictions, SHA-256 checks, and batch-scoring behavior.


### 7. Evaluator Walkthrough (Live Application; No Video Required)

See [EVALUATOR_WALKTHROUGH.md](EVALUATOR_WALKTHROUGH.md) for a short, reproducible sequence an evaluator can follow directly in the deployed application and repository. No video recording is required.

Generate deterministic 500-row demonstration batches locally:

```bash
python scripts/create_demo_batches.py --rows 500
```

Upload `stable_batch_500.csv` to demonstrate ordinary batch scoring and `controlled_shift_batch_500.csv` to demonstrate deliberate PSI alerts. The shifted file is a synthetic stress test, not evidence of naturally occurring production drift or accuracy degradation.


### 8. Refreshing Full Evaluation Evidence

The **Refresh Full Evaluation Reports** GitHub Actions workflow runs automatically when evaluation source code or the notebook changes on `main` (and can also be dispatched manually). It reruns the canonical training/evaluation CLI on the complete supplied dataset, regenerates row-level, restaurant-name-grouped, repeated-grouped, and geographic pooled OOF metrics, writes held-out residual/subgroup diagnostics for all three tracks, and extracts editable text from the presentation for a consistency audit.

1. After an evaluation-code or notebook change is merged to `main`, open the workflow run under **Actions → Refresh Full Evaluation Reports**. You can also select **Run workflow** to request a fresh run manually.
2. Wait for the full evaluation and automated report-integrity checks to complete.
3. The workflow creates a review branch containing regenerated `reports/*.csv`, `reports/summary.json`, and `reports/presentation_text_audit.md`; open a pull request from that branch and review the measured outputs before merging.
4. The workflow writes deployment model artifacts only to the runner's temporary directory. It does **not** replace the tracked `models/*.joblib` files or `models/manifest.json`.

The workflow checks complete pooled OOF row coverage for the full and rated datasets across restaurant-name, repeated-grouped, and geographic CV (including the no-Votes cold-start track), verifies residual diagnostics for Tracks A, B, and C, and captures the slide deck's editable text in `reports/presentation_text_audit.md` for final consistency review. The existing headline benchmark values must not be changed unless the refreshed reports support the change.


### 9. Google Colab
Open [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) in Google Colab and run **Runtime -> Run all**. Cell 1 clones this repository automatically and installs `.[boost,dl,explain,notebook,dev]` so the notebook executes the exact canonical `src/` pipeline.

---

## 5. Dataset Provenance, Attribution & Licensing

- **Task input**: `Dataset .csv` was supplied to the project as the Cognifyz Technologies Machine Learning Internship Task 1 dataset (9,551 rows × 21 columns before the documented removal of one QA staging row).
- **Upstream reference**: Its schema and dimensions match the public [Zomato Restaurants Data dataset by Shruti Mehta on Kaggle](https://www.kaggle.com/datasets/shrutimehta/zomato-restaurants-data). This is an upstream reference based on the matching dataset description and schema; this repository does **not** claim that the Cognifyz-provided file has been verified byte-for-byte against a particular Kaggle revision.
- **Source age and scope**: Treat these records as a historical snapshot, not current restaurant inventory, prices, ratings, or market conditions. The dataset has no observation timestamp, so temporal validation and current-market claims are not supported.
- **Rights and redistribution**: The MIT [code license](LICENSE) applies only to first-party source code, tests, dashboard, and documentation. It does not grant rights to the CSV or to Zomato-originated content. The public Kaggle listing and the original data-source terms should be checked directly before reuse or redistribution; the fact that the file was supplied for this internship task is not, by itself, a general redistribution license. No commercial-use or sublicensing rights are asserted here.
- **Reproducibility**: The CSV is retained as the task input expected by the training and notebook workflows. If a reviewer cannot access it through this repository, place the authorized task-provided copy at the documented `Dataset .csv` path before running the pipeline. Do not replace it with a different Kaggle revision without rerunning the full evaluation and recording the new source/version.

For the detailed source-status record and limitations, see [DATASET_PROVENANCE.md](DATASET_PROVENANCE.md).
