# Predict Restaurant Ratings — Cognifyz ML Internship (Task 1)

[![CI — Tests & Portable Linux Verification](https://github.com/subornoroychowdhury7-afk/task-1/actions/workflows/ci.yml/badge.svg)](https://github.com/subornoroychowdhury7-afk/task-1/actions/workflows/ci.yml)

A modular, leakage-free, and unit-tested machine learning pipeline for **Cognifyz Technologies Machine Learning Internship — Task 1: Predict Restaurant Ratings**, supporting lightweight inference (`requirements-inference.txt`), local Python CLI training, automated Linux CI via GitHub Actions + `pytest`, Jupyter Notebook exploration, and Google Colab execution from a single canonical source implementation in [`src/`](src/).

---

## 1. Benchmark Architecture & Key Results

All benchmarks use a strictly leakage-free stratified **70% / 15% / 15%** Train / Validation / Test split (`6,685 / 1,432 / 1,433` rows after removing 1 confirmed QA staging record) with all imputers, spatial densities, currency standardizers, encoders, and scalers fit **exclusively on training folds**. Models are selected by **Validation RMSE (`val_rmse`)** rather than test-set performance. After freezing all test and CV metrics, final saved inference artifacts are retrained on **Train + Val (`85%`)** using the validation-determined iteration budgets.

| Benchmark Track & Analytical Role | Validation-Selected Winner | Val RMSE | Test MSE | Test RMSE | Test MAE | Test $R^2$ | Brand-Cluster 95% CI ($R^2$) | Row 5-Fold CV $R^2$ | Brand-Grouped `GroupKFold` $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track B — Primary Quality Benchmark** (`Aggregate rating > 0`, $n=7,403$) | **LightGBM** *(XGBoost: Test `0.3152`, $R^2$ `0.6689`)* | `0.3262` | `0.0998` | `0.3160` | `0.2362` | **`0.6674`** | `[0.6312, 0.6988]` | `0.6621 ± 0.0297` | `0.6207 ± 0.0303` *(XGB: `0.6233 ± 0.0312`)* |
| **Track C — Pre-Launch Cold-Start** (No `Votes`, $n=7,403$) | **XGBoost** | `0.3690` | `0.1259` | `0.3549` | `0.2755` | **`0.5804`** | `[0.5426, 0.6158]` | — | — |
| **Track A — Full-Dataset Benchmark** (Includes `0.0` Unrated, $n=9,550$) | **XGBoost** *(Hurdle: Test `0.2763`, $R^2$ `0.9666`)* | `0.2865` | `0.0768` | `0.2772` | `0.1834` | **`0.9664`** | `[0.9616, 0.9712]` | `0.9651 ± 0.0020` | `0.9611 ± 0.0049` *(LGBM: `0.9613 ± 0.0043`)* |
| **Repeated Unseen-Brand Sensitivity** (5-split `GroupShuffleSplit` by `Restaurant Name`) | **XGBoost** (mean `1,996.6` unseen outlets/split) | — | — | `0.3103 ± 0.0189` (all) / `0.3498 ± 0.0198` (rated) | — | — | — | — | `0.9562 ± 0.0065` (all) / `0.5936 ± 0.0468` (rated) |

### Interpreting the Three Tracks & Group Validation Correctly
1. **Why Track B (`R² = 0.6674`) is the Primary Quality Benchmark**: Across all `9,551` raw rows, **100.0%** of the `2,148` unrated restaurants (`Aggregate rating == 0.0`) have `Votes <= 3`, while **100.0%** of the `7,403` rated restaurants (`1.8`–`4.9`) have `Votes >= 4` with zero exceptions. Much of Track A's `R² = 0.9664` reflects detecting that exact rating-status threshold; Track B isolates true quality prediction among rated venues.
2. **Why Track C (`R² = 0.5804`) Matters for New Openings**: `Votes` accrues only *after* customer engagement and cannot be assumed for a newly opening restaurant. Track C evaluates cold-start predictive accuracy solely from geography, cuisines, currency-normalized pricing, and operational attributes.
3. **Why Brand-Grouped `GroupKFold` (`0.6207–0.6233`) Complements Row-Level CV (`0.6621`)**: Row-level CV can place outlets from the same restaurant chain in both training and validation folds. `GroupKFold` and repeated 5-split `GroupShuffleSplit` by `Restaurant Name` strictly hold out entire restaurant brands, and brand-cluster bootstrap CIs resample entire brand clusters rather than assuming outlet independence.
   > **Important Limitation**: `Restaurant Name` is used as a *proxy* for real-world brand/chain identity because the dataset lacks an explicit chain identifier. Two unrelated restaurants may share a generic name (e.g., "Cafe Delhi"), and a single chain may use different naming conventions across outlets. Results labeled "unseen-brand generalization" should be interpreted as "unseen-restaurant-name-group generalization."
4. **Metric Scope**: Conventional Adjusted $R^2$ is computed strictly for linear models (`LinearRegression`, `RidgeCV`), while nonlinear models are compared using RMSE, MAE, $R^2$, row + brand-cluster 95% bootstrap CIs, and 5-fold row + group cross-validation.

---

## 2. Critical Engineering & Statistical Safeguards

- **Single Canonical Implementation**: All cleaning, feature engineering, model classes, evaluation, and inference live in [`src/`](src/). [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) imports directly from `src/` (cloning automatically in Google Colab) so notebook and CLI cannot drift.
- **Optional Heavy Frameworks & Lightweight Inference**: [`src/models.py`](src/models.py) imports `xgboost`, `lightgbm`, `torch`, and `tensorflow`/`keras` optionally so saved pipelines and core `scikit-learn` models run cleanly using [`requirements-inference.txt`](requirements-inference.txt) without installing TensorFlow, PyTorch, or Jupyter.
- **Artifact Compatibility & Strict Inference Validation**: Every saved `.joblib` pipeline stores `artifact_schema_version` (`2.0.0`), `feature_schema_version`, and Python/package versions. `load_pipeline()` verifies compatibility on load (`strict_compatibility=True` supported), while `validate_inference_dataframe()` rejects duplicate columns, out-of-bounds coordinates, boolean-as-numeric values, negative costs, and negative/fractional `Country Code` or `Votes`, while warning cleanly on unfamiliar currencies, cities, and cuisines.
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
├── requirements.txt                           # Full portable direct dependencies for training & notebooks
├── requirements-lock.txt                      # Windows (win_amd64, Py3.12) frozen snapshot (NOT cross-platform)
├── environment.yml                            # Conda / Anaconda specification
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                       # Cleaning & vectorized RestaurantFeatureEngineer
│   ├── models.py                              # Optional-import model zoo, neural determinism & cluster bootstrap
│   ├── train_evaluate.py                      # Portable CLI training, GroupKFold CV, repeated GSS & train+val retrain
│   └── inference.py                           # Validated RestaurantRatingPipeline & artifact compatibility checks
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py                       # Automated pytest suite (18 verification tests)
├── models/                                    # Train+Val retrained RestaurantRatingPipeline artifacts (.joblib)
└── reports/                                   # Frozen test/CV/GroupKFold CSVs, summary.json & figures/
```

---

## 4. Quickstart: Installation, Training, Testing & Inference

### 1. Lightweight Inference Setup (Recommended for Deployment / CI)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements-inference.txt
```

### 2. Full Training & Notebook Setup (`venv` or `conda`)
```bash
# Option A: Portable full direct dependencies (Linux, macOS, Windows, Colab)
pip install -r requirements.txt

# Option B: Conda / Anaconda
conda env create -f environment.yml
conda activate cognifyz-task1-restaurant-ratings
```
> **Note on `requirements-lock.txt`**: `requirements-lock.txt` is a `uv pip compile` snapshot captured on **Windows (`win_amd64`, Python 3.12)** for exact Windows reproduction only. On Linux, macOS, or Google Colab, use `requirements-inference.txt` or `requirements.txt` (verified automatically on `ubuntu-latest` in GitHub Actions CI).

### 3. Run Automated Tests
```bash
pytest -v tests/test_pipeline.py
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

pipeline = load_pipeline("models/best_rated_pipeline.joblib", strict_compatibility=False)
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
For pre-launch restaurants without `Votes`, use `load_pipeline("models/best_coldstart_pipeline.joblib")`. You can also test the CLI entrypoint directly via `python -m src.inference`.

### 6. Google Colab
Open [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) in Google Colab and run **Runtime -> Run all**. Cell 1 clones this repository automatically and installs `requirements.txt` so the notebook executes the exact canonical `src/` pipeline.
