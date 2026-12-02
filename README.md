# Predict Restaurant Ratings — Cognifyz ML Internship (Task 1)

A modular, leakage-free, and unit-tested machine learning pipeline for **Cognifyz Technologies Machine Learning Internship — Task 1: Predict Restaurant Ratings**, supporting local Python CLI execution, automated testing via `pytest`, Jupyter Notebook exploration, and Google Colab execution from a single canonical source implementation in [`src/`](src/).

---

## 1. Benchmark Architecture & Key Results

All benchmarks use a strictly leakage-free stratified **70% / 15% / 15%** Train / Validation / Test split (`6,685 / 1,432 / 1,433` rows after removing 1 confirmed QA staging record) with all imputers, spatial densities, currency standardizers, encoders, and scalers fit **exclusively on training folds**. Models are selected by **Validation RMSE (`val_rmse`)** rather than test-set performance.

| Benchmark Track & Analytical Role | Validation-Selected Winner | Val RMSE | Test MSE | Test RMSE | Test MAE | Test $R^2$ | 5-Fold CV $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track B — Primary Quality Benchmark** (`Aggregate rating > 0`, $n=7,403$) | **LightGBM** *(XGBoost: Val `0.3264`, Test `0.3152`, $R^2$ `0.6689`)* | `0.3262` | `0.0998` | `0.3160` | `0.2362` | **`0.6674`** | `0.6611 ± 0.0284` |
| **Track C — Pre-Launch Cold-Start** (No `Votes`, $n=7,403$) | **XGBoost** | `0.3690` | `0.1259` | `0.3549` | `0.2755` | **`0.5804`** | — |
| **Track A — Full-Dataset Benchmark** (Includes `0.0` Unrated, $n=9,550$) | **XGBoost** *(Hurdle: Val `0.2879`, Test `0.2763`, $R^2$ `0.9666`)* | `0.2865` | `0.0768` | `0.2772` | `0.1834` | **`0.9664`** | `0.9651 ± 0.0020` |
| **Unseen-Brand Sensitivity** (`GroupShuffleSplit` by `Restaurant Name`) | **XGBoost** (`2,094` unseen brand outlets) | — | — | `0.3291` (all) / `0.3689` (rated) | — | `0.9495` (all) / `0.5760` (rated) | — |

### Interpreting the Three Tracks Correctly
1. **Why Track B (`R² = 0.6674`) is the Primary Quality Benchmark**: Across all `9,551` raw rows, **100.0%** of the `2,148` unrated restaurants (`Aggregate rating == 0.0`) have `Votes <= 3`, while **100.0%** of the `7,403` rated restaurants (`1.8`–`4.9`) have `Votes >= 4` with zero exceptions. Much of Track A's `R² = 0.9664` reflects detecting that exact rating-status threshold; Track B isolates true quality prediction among rated venues.
2. **Why Track C (`R² = 0.5804`) Matters for New Openings**: `Votes` accrues only *after* customer engagement and cannot be assumed for a newly opening restaurant. Track C evaluates cold-start predictive accuracy solely from geography, cuisines, currency-normalized pricing, and operational attributes.
3. **Metric Scope**: Conventional Adjusted $R^2$ is computed strictly for linear models (`LinearRegression`, `RidgeCV`), while nonlinear models are compared using RMSE, MAE, $R^2$, 95% bootstrap confidence intervals, and 5-fold cross-validation.

---

## 2. Critical Engineering & Statistical Safeguards

- **Single Canonical Implementation**: All cleaning, feature engineering, model classes, evaluation, and inference live in [`src/`](src/). [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) imports directly from `src/` (cloning the repository automatically in Google Colab if needed) so notebook and CLI cannot drift.
- **Deterministic Target Leakage Excluded**: `Rating color` and `Rating text` map cleanly onto six non-overlapping buckets of `Aggregate rating` (`R² = 0.9873` if leaked); both are excluded alongside constant `Switch to order menu`, surrogate `Restaurant ID`, and 1 QA staging record (`Test Restaruants for Medio`, coords `(34.0, 35.0)`).
- **Composite Geography Keys**: All city- and locality-level statistics (`city_coord_meds_`, `city_log_cost_meds_`, `city_log_votes_mean_`, `OneHotEncoder`, and `TargetEncoder`) key on `(Country Code, City)` and `(Country Code, City, Locality)`, preventing collisions across 40 shared locality names.
- **Currency-Independent Cost Fallback**: Missing costs are imputed strictly within `(Currency, Price range)` $\to$ `Currency`. Unseen currencies never fall back to raw cross-currency medians; instead, `cost_unavailable = 1.0`, standardized `log_cost` stays neutral (`0.0`), and `cost_z_within_currency` falls back to a currency-invariant `Price range` z-score lookup.
- **Associational Interpretability**: SHAP (`TreeExplainer`) and permutation importance quantify how the model associates features (such as correlated engagement features `{Votes, log_votes, votes_rel_to_city}` and geographic encodings) with predicted ratings rather than implying causal effects.

---

## 3. Repository Structure

```text
task-1/
├── Dataset .csv                               # Raw restaurant dataset (9,551 rows x 21 cols)
├── Machine Learning.pdf                       # Cognifyz Task List & Guidelines
├── Task1_Predict_Restaurant_Ratings.ipynb     # Narrative EDA & evaluation notebook (imports src/)
├── PROJECT_SCHEDULE.md                        # Synchronized WBS, timeline, risk register & checklist
├── README.md                                  # Architecture, benchmark summary & usage guide
├── requirements.txt                           # Portable direct dependencies (UTF-8)
├── requirements-lock.txt                      # Compiled cross-reference dependency lockfile
├── environment.yml                            # Conda / Anaconda specification
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                       # Cleaning & RestaurantFeatureEngineer (composite keys)
│   ├── models.py                              # Sklearn, XGB, LGBM, PyTorch, Keras & Hurdle models
│   ├── train_evaluate.py                      # Portable-path CLI training, CV, slices & SHAP
│   └── inference.py                           # Validated RestaurantRatingPipeline & load_pipeline()
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py                       # Automated pytest suite (11 verification tests)
├── models/                                    # Saved RestaurantRatingPipeline artifacts (.joblib)
└── reports/                                   # Evaluation CSVs, summary.json & figures/
```

---

## 4. Quickstart: Installation, Training, Testing & Inference

### 1. Portable Setup (`venv` or `conda`)
```bash
# Option A: Virtual environment + portable requirements.txt
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Option B: Conda / Anaconda
conda env create -f environment.yml
conda activate cognifyz-task1-restaurant-ratings
```

### 2. Run Automated Tests
```bash
pytest -v tests/test_pipeline.py
```

### 3. Reproduce Training & Evaluation (Portable Paths)
```bash
python -m src.train_evaluate --csv "Dataset .csv" --out-dir reports --model-dir models
```

### 4. Validated Inference Example
```python
import pandas as pd
from src.inference import load_pipeline

pipeline = load_pipeline("models/best_rated_pipeline.joblib")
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

### 5. Google Colab
Open [Task1_Predict_Restaurant_Ratings.ipynb](Task1_Predict_Restaurant_Ratings.ipynb) in Google Colab and run **Runtime -> Run all**. Cell 1 clones this repository automatically and installs `requirements.txt` so the notebook executes the exact canonical `src/` pipeline.
