# Predict Restaurant Ratings — Cognifyz ML Internship (Task 1)

A production-grade, leakage-free machine learning and deep learning solution for **Cognifyz Technologies Machine Learning Internship — Task 1: Predict Restaurant Ratings**, built for both **Jupyter Notebook** and **Google Colab**.

---

## 1. Key Results Summary

All experiments use a strictly leakage-free stratified **70% / 15% / 15%** Train / Validation / Test split (`6,685 / 1,432 / 1,433` after removing 1 confirmed QA staging record) with all imputers, spatial densities, currency standardizers, encoders, and scalers fit **exclusively on training folds**.

| Benchmark Track | Best Model | Test MSE | Test RMSE | Test MAE | Test $R^2$ | 5-Fold CV $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Track A: Full Dataset ($n=9,550$)** | **Two-Stage Hurdle (XGB)** / **XGBoost** | `0.0767–0.0769` | **`0.2770–0.2773`** | **`0.1823`** | **`0.9664`** | `0.9652 ± 0.0021` |
| **Track B: Rated Quality Only ($n=7,403$, $>0$)** | **LightGBM** / **XGBoost** | `0.0987–0.1001` | **`0.3142–0.3163`** | **`0.2357`** | **`0.6711`** | `0.6625 ± 0.0300` |
| **Track C: Cold-Start Pre-Launch (No `Votes`)** | **XGBoost** / **LightGBM** | `0.1267–0.1276` | **`0.3559–0.3572`** | **`0.2770`** | **`0.5778`** | — |
| **Chain-Group Sensitivity (`Restaurant Name`)** | **XGBoost** (`2,094` unseen brands) | — | `0.3317` (all) / `0.3718` (rated) | — | `0.9487` (all) / `0.5693` (rated) | — |

### Frameworks Covered
- **scikit-learn (`1.9.1`)**: `DummyRegressor`, `LinearRegression`, `RidgeCV`, `DecisionTreeRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, `TargetEncoder`, `OneHotEncoder`, `OrdinalEncoder`, `StandardScaler`, `BallTree`
- **Gradient Boosted Trees**: `XGBoost (3.4.1)` & `LightGBM (4.7.0)` + custom `TwoStageHurdleRegressor`
- **Deep Learning**: `PyTorch (2.15.0+cpu)` Residual Tabular MLP & `TensorFlow (2.22.0) / Keras (3.15.1)` Functional MLP
- **Interpretability**: `SHAP (0.54.1)` (`TreeExplainer`), Permutation Importance, and Standardized Linear Coefficients

---

## 2. Critical Data & Engineering Discoveries

1. **Deterministic Target Leakage Excluded**: `Rating color` and `Rating text` partition `Aggregate rating` into 6 zero-overlap intervals (`White/Not rated = 0.0` up to `Dark Green/Excellent = 4.5–4.9`). Keeping them produces an invalid `R² = 0.9873`; excluding both is mandatory.
2. **Exact Zero-Inflation Threshold (`Votes >= 4`)**: Across all `9,551` raw rows, `100.0%` of `0.0` ratings (`2,148` rows) have `Votes <= 3`, while `100.0%` of rated restaurants (`7,403` rows) have `Votes >= 4` with zero violations.
3. **Sentinel & QA Anomalies Fixed**: Converted `499` sentinel `0.0` coordinates and `18` sentinel `0` costs to `NaN` with explicit missingness flags, imputed `9` missing `Cuisines` as `"Unknown"`, dropped constant `Switch to order menu` and surrogate `Restaurant ID`, and removed 1 QA dummy record (`Test Restaruants for Medio`, coordinates `(34.0, 35.0)`).
4. **Simpson's Paradox Uncovered**: Online delivery and chain status appear positive on raw averages (`3.25` vs `2.47`) because unrated venues rarely offer delivery; among rated venues, non-delivery (`3.47` vs `3.38`) and independent restaurants (`3.49` vs `3.34`) score higher.

---

## 3. Repository Structure

```text
task-1/
├── Dataset .csv                               # Raw restaurant dataset (9,551 rows x 21 cols)
├── Machine Learning.pdf                       # Cognifyz Task List & Guidelines
├── Task1_Predict_Restaurant_Ratings.ipynb     # Flagship self-contained Jupyter & Colab notebook
├── PROJECT_SCHEDULE.md                        # WBS, timeline, risk register & submission checklist
├── README.md                                  # Project documentation & reproduction guide
├── requirements.txt                           # Exact pip-frozen environment dependencies
├── environment.yml                            # Conda / Anaconda environment specification
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                       # Leakage-free cleaning & RestaurantFeatureEngineer
│   ├── models.py                              # Sklearn, XGB, LGBM, PyTorch, Keras & Hurdle models
│   └── train_evaluate.py                      # CLI training, CV, slice analysis & SHAP pipeline
├── models/                                    # Saved joblib pipelines (best_full & best_rated)
└── reports/                                   # CSV benchmark metrics, summary.json & figures/
```

---

## 4. Quickstart (Jupyter, Anaconda & Google Colab)

### Option A: Local Virtual Environment (`.venv`)
```powershell
# Activate the configured Python 3.12 virtual environment
.\.venv\Scripts\Activate.ps1

# Launch Jupyter Notebook or JupyterLab on the registered 'task1-ml' kernel
jupyter notebook Task1_Predict_Restaurant_Ratings.ipynb

# Or run the modular CLI pipeline end-to-end
python -m src.train_evaluate
```

### Option B: Anaconda / Conda
```bash
conda env create -f environment.yml
conda activate cognifyz-task1-restaurant-ratings
jupyter notebook Task1_Predict_Restaurant_Ratings.ipynb
```

### Option C: Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `Task1_Predict_Restaurant_Ratings.ipynb`.
2. Upload `Dataset .csv` to the Colab session (or run Cell 1 — it prompts an automatic upload dialog if `Dataset .csv` is not found).
3. Select **Runtime -> Run all** (the notebook is 100% self-contained with zero external local-module imports).
