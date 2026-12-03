# Predict Restaurant Ratings (Task 1)

[![CI — Tests & Portable Linux Verification](https://github.com/subornoroychowdhury7-afk/task-1/actions/workflows/ci.yml/badge.svg)](https://github.com/subornoroychowdhury7-afk/task-1/actions/workflows/ci.yml)

A modular, leakage-free, and unit-tested **production-oriented ML pipeline** for **Cognifyz Technologies Machine Learning Internship — Task 1: Predict Restaurant Ratings**, supporting lightweight inference (`requirements-inference.txt`), an HTTP/JSON REST API (`src/api.py`) + container (`Dockerfile`), a Streamlit dashboard (`app.py`), local Python CLI training, automated Linux CI via GitHub Actions + `pytest`, Jupyter Notebook exploration, and Google Colab execution from a single canonical source implementation in [`src/`](src/). *(Scope note: this repository includes the training/evaluation pipeline, SHA-256 artifact integrity manifest, validated inference CLI, REST serving endpoint, Dockerfile, and lightweight diagnostic monitoring.)*

---

## 1. Benchmark Architecture & Key Results

All benchmarks use a strictly leakage-free stratified **70% / 15% / 15%** Train / Validation / Test split (`6,685 / 1,432 / 1,433` rows after removing 1 confirmed QA staging record) with all imputers, spatial densities, currency standardizers, encoders, and scalers fit **exclusively on training folds**. Models are selected by **Validation RMSE (`val_rmse`)** rather than test-set performance. After freezing all test and CV metrics, final saved inference artifacts are retrained on **Train + Val (`85%`)** using the validation-determined iteration budgets.

| Benchmark Track & Analytical Role | Validation-Selected Winner | Val RMSE | Test MSE | Test RMSE | Test MAE | Test $R^2$ | Brand-Cluster 95% CI ($R^2$) | Row 5-Fold CV $R^2$ | Brand-Grouped `GroupKFold` $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track B — Primary Quality Benchmark** (`Aggregate rating > 0`, $n=7,403$) | **LightGBM** *(XGBoost: Test `0.3152`, $R^2$ `0.6689`)* | `0.3262` | `0.0998` | `0.3160` | `0.2362` | **`0.6674`** | `[0.6312, 0.6988]` | `0.6621 ± 0.0297` | `0.6195 ± 0.0377` *(3×5 rep. GroupKFold, XGB)* |
| **Track C — Pre-Launch Cold-Start** (No `Votes`, $n=7,403$) | **XGBoost** | `0.3690` | `0.1259` | `0.3549` | `0.2755` | **`0.5804`** | `[0.5426, 0.6158]` | — | `0.5275 ± 0.0293` *(3×5 rep. GroupKFold, XGB)* |
| **Track A — Full-Dataset Benchmark** (Includes `0.0` Unrated, $n=9,550$) | **XGBoost** *(Hurdle: Test `0.2763`, $R^2$ `0.9666`)* | `0.2865` | `0.0768` | `0.2772` | `0.1834` | **`0.9664`** | `[0.9616, 0.9712]` | `0.9651 ± 0.0020` | `0.9611 ± 0.0049` *(5-fold GroupKFold)* |
| **Repeated Unseen-Brand Sensitivity** (5-split `GroupShuffleSplit` by normalized `Restaurant Name`) | **XGBoost** (mean `1,909.2` unseen outlets/split) | — | — | `0.3096 ± 0.0115` (all) / `0.3512 ± 0.0129` (rated) | — | — | — | — | `0.9579 ± 0.0039` (all) / `0.6047 ± 0.0331` (rated) |
| **Geographic Holdout CV** (5-fold `GroupKFold` by `(Country Code, City)`, rated only) | **HistGradientBoosting** *(unseen cities)* | — | — | `0.3864 ± 0.0215` (rated) | `0.2893 ± 0.0118` | — | — | — | `0.4068 ± 0.1582` (unseen cities) |

### Interpreting the Three Tracks & Group Validation Correctly
1. **Why Track B (`R² = 0.6674`) is the Primary Quality Benchmark**: Across all `9,551` raw rows, **100.0%** of the `2,148` unrated restaurants (`Aggregate rating == 0.0`) have `Votes <= 3`, while **100.0%** of the `7,403` rated restaurants (`1.8`–`4.9`) have `Votes >= 4` with zero exceptions. Much of Track A's `R² = 0.9664` reflects detecting that exact rating-status threshold; Track B isolates true quality prediction among rated venues.
2. **Why Track C (`R² = 0.5804`) Matters for New Openings**: `Votes` accrues only *after* customer engagement and cannot be assumed for a newly opening restaurant. Track C evaluates cold-start predictive accuracy solely from geography, cuisines, currency-normalized pricing, and operational attributes.
3. **Why Brand-Grouped `GroupKFold` (`0.6195`) and Geographic Holdout CV (`0.4068`) Complement Row-Level CV (`0.6621`)**: Row-level CV can place outlets from the same restaurant chain in both training and validation folds. Shuffled repeated `GroupKFold` (`3 × 5` folds; note that the 3 repeats reuse the same dataset/groups rather than being 15 independent experiments, so both repeat-level `std` and fold-level dispersion plus per-fold audit logs `*_folds.csv` are saved) and `GroupShuffleSplit` by Unicode-normalized `Restaurant Name` strictly hold out entire restaurant-name groups for both **Track B** and **Track C** (`0.5275 ± 0.0293`). Separately, **Geographic Holdout CV** (`GroupKFold` by `(Country Code, City)`) evaluates generalization to entirely unseen cities—distinct from city/country cluster bootstrap CIs (`geo_cluster_*`), which estimate geographic cluster uncertainty on the row-split test set.
   > **Important Limitation**: `Restaurant Name` is used as a *proxy* for real-world brand/chain identity because the dataset lacks an explicit chain identifier. Two unrelated restaurants may share a generic name (e.g., "Cafe Delhi"), and a single chain may use different naming conventions across outlets. Results labeled "unseen-brand generalization" should be interpreted as "unseen-restaurant-name-group generalization."
4. **Metric Scope & Uncertainty Clarification**: Conventional Adjusted $R^2$ is computed strictly for linear models (`LinearRegression`, `RidgeCV`), while nonlinear models are compared using RMSE, MAE, $R^2$, 5-fold row + restaurant-name-group cross-validation, and 95% bootstrap CIs. Note the distinction between **row-level bootstrap 95% CIs** (which assume independent rows) and **restaurant-name-cluster** / **geographic-cluster** bootstrap 95% CIs (which account for within-chain or within-city correlation); neither is a guaranteed prediction interval for an individual restaurant.

---

## 2. Critical Engineering & Statistical Safeguards

- **Single Canonical Implementation**: All cleaning, feature engineering, model classes, evaluation, and inference live in [`src/`](src/). [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) imports directly from `src/` (cloning automatically in Google Colab) so notebook and CLI cannot drift.
- **Optional Heavy Frameworks & Lightweight Inference**: [`src/models.py`](src/models.py) imports `xgboost`, `lightgbm`, `torch`, and `tensorflow`/`keras` optionally so saved pipelines and core `scikit-learn` models run cleanly using [`requirements-inference.txt`](requirements-inference.txt) without installing TensorFlow, PyTorch, or Jupyter.
- **Artifact Compatibility, SHA-256 Integrity Manifest & Strict Inference Validation**: Every saved `.joblib` pipeline stores `artifact_schema_version` (`2.0.0`), `feature_schema_version`, `feature_schema_fingerprint`, `model_class`, and Python/package versions. `models/manifest.json` stores SHA-256 checksums for **checksum-based integrity verification** before `joblib.load()` deserialization (`load_pipeline(..., require_trusted_manifest=True)`), confirming the model matches the manifest (note: cryptographic proof of publisher authenticity requires signing the manifest or storing its expected hash in a separately trusted location). `strict_compatibility=True` enforces all schema and version metadata, while `validate_inference_dataframe()` and `validate_raw_training_dataframe()` reject duplicate columns, out-of-bounds coordinates, malformed/non-finite costs, boolean-as-numeric values, and negative/fractional `Country Code` or `Votes`.
- **Lightweight Operational Monitoring (`src/monitoring.py`)**: `build_reference_profile()` and `monitor_inference_batch()` provide a lightweight diagnostic baseline (held-out validation prediction reference, numeric & categorical PSI, Z-score mean shifts, missingness spikes, and optional JSONL logging) rather than a full production alerting platform.
- **Deterministic Neural Reproducibility**: `PyTorchTabularRegressor` seeds Python, NumPy, PyTorch, CuDNN, deterministic algorithms (`warn_only=True`), and an explicit `torch.Generator` for `DataLoader(..., shuffle=True)`; `KerasTabularRegressor` seeds Keras and enables `tf.config.experimental.enable_op_determinism()`.
- **Vectorized Preprocessing & Composite Geography Keys**: Coordinate and cost lookups in [`src/preprocessing.py`](src/preprocessing.py) are fully vectorized via composite `(Country Code, City)`, `(Country Code, City, Locality)`, and `(Currency, Price range)` maps, preventing cross-country city/locality collisions and cross-currency median mixing.
- **Associational Interpretability**: SHAP (`TreeExplainer`) and permutation importance quantify how the model associates features (such as correlated engagement features `{Votes, log_votes, votes_rel_to_city}` and geographic encodings) with predicted ratings rather than implying causal effects.

---

## 3. Repository Structure

```text
task-1/
├── .github/workflows/ci.yml                   # Linux GitHub Actions CI (lightweight inference + PyTorch determinism)
├── Dataset .csv                               # Raw restaurant dataset (9,551 rows x 21 cols)
├── Machine Learning.pdf                       # Cognifyz Task List & Guidelines
├── Task1_Predict_Restaurant_Ratings.ipynb     # Narrative EDA & evaluation notebook (imports src/)
├── PROJECT_SCHEDULE.md                        # Synchronized WBS, timeline, risk register & checklist
├── README.md                                  # Architecture, benchmark summary & usage guide
├── pyproject.toml                             # Packaging metadata & optional extras (inference, boost, dl, dev)
├── requirements-inference.txt                 # Minimal portable inference dependencies (no TF/PyTorch/Jupyter)
├── requirements-inference-linux.lock          # Pinned Linux (x86_64, Py3.12) inference lockfile via uv
├── requirements-app-linux.lock                # Pinned Linux (x86_64, Py3.12) Streamlit runtime lockfile via uv
├── requirements.txt                           # Runtime dependencies for Streamlit Cloud & portable tabular inference
├── requirements-lock.txt                      # Windows (win_amd64, Py3.12) frozen snapshot (NOT cross-platform)
├── conda/environment.yml                      # Conda / Anaconda specification (kept out of root for fast Streamlit Cloud builds)
├── Dockerfile                                 # Slim Python 3.12 container image serving src.api on port 8000
├── .dockerignore                              # Container build context exclusions
├── LICENSE                                    # MIT License for repository code
├── src/
│   ├── __init__.py
│   ├── api.py                                 # Zero-dependency REST JSON server (/health, /predict/{track})
│   ├── preprocessing.py                       # Cleaning, raw validation, Unicode name normalization & RestaurantFeatureEngineer
│   ├── models.py                              # Optional-import model zoo, neural determinism & cluster bootstrap
│   ├── train_evaluate.py                      # Portable CLI training, repeated GroupKFold, geo holdout CV & train+val retrain
│   ├── monitoring.py                          # Lightweight diagnostic drift monitoring (numeric/categorical PSI & NA-safe missingness)
│   └── inference.py                           # Validated RestaurantRatingPipeline, SHA-256 manifest & compatibility checks
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py                       # Core leakage, preprocessing, inference & artifact tests
│   └── test_new_functionality.py              # Repeated GroupKFold, manifest tampering, monitoring, Unicode & validation tests
├── models/                                    # Train+Val retrained pipelines (.joblib) + SHA-256 manifest.json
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
> - **`requirements-inference-linux.lock`**: Pinned Linux (`x86_64`, Python 3.12) lockfile generated via `uv pip compile` and enforced in the Python 3.12 Linux inference CI job for reproducible container/server installs.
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
For pre-launch restaurants without `Votes`, use `load_pipeline("models/best_coldstart_pipeline.joblib")`. You can also test the CLI entrypoint directly via `python -m src.inference`, or start the containerized/local REST inference server:
```bash
# Local REST API (GET /health, POST /predict/track_b | track_c | track_a)
python -m src.api --host 127.0.0.1 --port 8000

# Containerized serving with pinned Linux lockfile
docker build -t task1-restaurant-api .
docker run --rm -p 8000:8000 task1-restaurant-api
```

### 6. Streamlit Web Dashboard (Live App & Local Run)
- **Live App**: [https://task001.streamlit.app/](https://task001.streamlit.app/)

| Track B — Rated Quality (`LightGBM`) | Track C — Cold-Start (`XGBoost`, No Votes) | Track A — Full Dataset (`XGBoost`) |
| :---: | :---: | :---: |
| ![Track B Live Prediction](reports/figures/streamlit_track_b.jpg) | ![Track C Live Prediction](reports/figures/streamlit_track_c.jpg) | ![Track A Live Prediction](reports/figures/streamlit_track_a.jpg) |

Run the interactive dashboard locally on Windows/macOS/Linux:
```bash
pip install -r requirements.txt
streamlit run app.py
```
`app.py` integrates all three SHA-256-verified pipelines (`models/manifest.json`), single-restaurant prediction with coordinate map & validation error handling, batch CSV scoring with PSI drift monitoring (`src/monitoring.py`), and frozen benchmark/SHAP visualizations.

To deploy to **Streamlit Community Cloud**:
1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
2. Click **New app**, select repository `subornoroychowdhury7-afk/task-1`, branch `main`, and main file path `app.py`.
3. Click **Deploy!** (Streamlit Cloud automatically installs `requirements.txt` and uses `.streamlit/config.toml`).
4. Once live, add your deployed app URL and screenshots below.

### 7. Google Colab
Open [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) in Google Colab and run **Runtime -> Run all**. Cell 1 clones this repository automatically and installs `.[boost,dl,explain,notebook,dev]` so the notebook executes the exact canonical `src/` pipeline.

---

## 5. Dataset Provenance, Attribution & Licensing

- **Code License (MIT)**: The [MIT License](LICENSE) in this repository applies **strictly to the first-party Python source code, tests, dashboard (`app.py`), and documentation**. It does **not** re-license `Dataset .csv`.
- **Dataset Attribution & Usage Terms (`Dataset .csv`)**:
  - **Source**: Distributed as `Dataset .csv` (`9,551` rows × `21` columns) by **Cognifyz Technologies** for the Machine Learning Internship Program (Task 1) and derived from the public **Zomato Restaurant Dataset**.
  - **Ownership & Terms**: All original data copyrights, trademarks, and downstream usage terms belong to Zomato / the original dataset creators and Cognifyz Technologies. Use `Dataset .csv` strictly for educational, evaluation, and non-commercial portfolio purposes in accordance with the original provider's terms.
