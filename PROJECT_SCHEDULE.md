# Project Schedule & Execution Plan — Task 1: Predict Restaurant Ratings

**Program:** Cognifyz Technologies Machine Learning Internship Program  
**Project:** Task 1 — Predict Restaurant Ratings  
**Target Variable:** `Aggregate rating` (continuous `0.0` to `4.9`)  
**Dataset:** `Dataset .csv` (`9,551` raw rows, `21` columns)  
**Target Completion Standard:** Production-grade, leakage-free, reproducible multi-framework ML pipeline (`scikit-learn`, `XGBoost`, `LightGBM`, `TensorFlow/Keras`, `PyTorch`) packaged for both **Jupyter Notebook** and **Google Colab**.

---

## 1. Work Breakdown Structure (WBS) & Timeline

| Phase | Milestone | Key Deliverables & Technical Gates | Planned Duration | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Environment & Governance** | Tooling, dependencies & reproducibility | • Create isolated Python 3.12 `.venv` & register Jupyter kernel (`task1-ml`)<br>• Install `scikit-learn`, `xgboost`, `lightgbm`, `tensorflow`/`keras`, `torch`, `shap`, `pandas`, `seaborn`, `jupyter`<br>• Export `requirements.txt` & `environment.yml` (Anaconda compatible)<br>• Verify Google Colab & local Jupyter path resolution | Day 1 (0.5 day) | **In Progress** |
| **Phase 2: Deep Data Audit & EDA** | Schema, anomalies, leakage & EDA visuals | • Audit encoding (`UTF-8-SIG` BOM + upstream `\ufffd` artifact), duplicates, & data types<br>• Flag & handle sentinel missing values (`Longitude/Latitude == 0.0` on 499 rows, `Average Cost for two == 0` on 18 rows, explicit `NaN` in `Cuisines` on 9 rows)<br>• Detect & remove QA dummy record (`Test Restaruants for Medio`, `34.0, 35.0`)<br>• Prove deterministic target leakage (`Rating color`, `Rating text`) & exclude from features<br>• Discover bimodal regime rule (`Votes <= 3` $\iff$ `Aggregate rating == 0.0`) & Simpson's Paradox in delivery/chain flags | Day 1 (1.0 day) | **Completed** |
| **Phase 3: Preprocessing & Feature Engineering** | Leakage-free split & feature pipeline | • Stratified 70% / 15% / 15% Train / Validation / Test split **before** fitting any transformers<br>• Hierarchical train-only geospatial imputation (`City` $\to$ `Country` $\to$ global median) + `has_valid_coords`<br>• Currency-normalized log cost (`log1p(cost)` z-scored within `Currency` on train fold)<br>• `log1p(Votes)`, cuisine count, top-K multi-hot cuisines, & regularized out-of-fold / train-fit target encoding for `City`, `Locality`, `Country Code`<br>• `OrdinalEncoder` for `Price range`, `OneHotEncoder` for nominal flags, `StandardScaler` for numeric features | Day 2 (1.0 day) | **In Progress** |
| **Phase 4: Multi-Framework Modeling & Tuning** | Train & compare 8+ regression models | • **Track A (Full Dataset, $n = 9,550$)** & **Track B (Rated Only, $n = 7,403$)** + **Cold-Start Ablation** (without `Votes`) + **Chain-Group Sensitivity Check** (`GroupShuffleSplit` by `Restaurant Name`)<br>• Baselines: Mean Baseline, Linear Regression, RidgeCV<br>• Tree / Ensemble Models (`scikit-learn`, `XGBoost`, `LightGBM`): Decision Tree, Random Forest, HistGradientBoosting, XGBoost, LightGBM<br>• Deep Learning: TensorFlow/Keras MLP & PyTorch Tabular Residual MLP with EarlyStopping | Day 2–3 (1.5 days) | **Pending** |
| **Phase 5: Evaluation, Error Analysis & Interpretability** | Quantitative & qualitative verification | • Hold-out Test MSE, RMSE, MAE, $R^2$, Adjusted $R^2$ + 5-fold CV + 95% Bootstrap CIs<br>• Actual vs. Predicted & Residual diagnostics on Train, Validation, and Test<br>• Slice-based error analysis (Rated vs. Unrated, Country, Price Range)<br>• Feature importance: Linear coefficients, Tree MDI, Permutation Importance, & SHAP summary/dependence plots | Day 3–4 (1.0 day) | **Pending** |
| **Phase 6: Packaging, Documentation & Submission** | Polished notebook, artifacts & video prep | • Execute end-to-end `Task1_Predict_Restaurant_Ratings.ipynb` cleanly with embedded outputs<br>• Save serialized models & metrics (`models/`, `reports/`)<br>• Write `README.md` with Google Colab / Jupyter / Conda setup instructions<br>• Prepare LinkedIn demo walkthrough points (`#cognifyz #cognifyzTech #cognifyzTechnologies`) | Day 4 (0.5 day) | **Pending** |

**Total Estimated Effort:** 4–5 working days (including buffer for hyperparameter refinement, SHAP computation, and end-to-end notebook verification).

---

## 2. Risk Register & Mitigation Strategy

| Risk Identified | Impact | Mitigation Applied |
| :--- | :--- | :--- |
| **Target Leakage via `Rating color` / `Rating text`** | Artificially inflates $R^2 \approx 0.985$, model fails in real inference | Proven deterministically (`0` overlap across intervals) and strictly excluded from predictors |
| **Surrogate ID Leakage (`Restaurant ID`)** | Model memorizes ingestion timestamps/regions instead of culinary/venue quality | Excluded from model features; documented correlation reversal (`-0.326` overall vs. `+0.193` rated) |
| **Zero-Inflated Bimodal Target (`Votes <= 3` $\implies$ `0.0`)** | Single-metric full-dataset $R^2$ hides true quality prediction error on rated restaurants | Dual-track evaluation: Full Dataset + Rated-Only Quality Track + Rated-slice metrics on full test set |
| **Null-Island Coordinates (`0.0, 0.0`) & Multi-Currency Cost** | Corrupts spatial distances and mixes IDR ($10^5$) with USD ($10^1$) | Sentinel `0` replacement with `NaN`, missingness indicators, train-only hierarchical imputation, and currency-normalized log cost |
| **Chain Restaurant Overlap Across Splits** | Same chain in train & test could slightly overstate generalization | Additional `GroupShuffleSplit` check grouped by `Restaurant Name` to verify generalization to unseen brands |

---

## 3. Cognifyz Submission Checklist
- [x] Deep audit of `Dataset .csv` completed
- [ ] Dedicated standalone file for Task 1 (`Task1_Predict_Restaurant_Ratings.ipynb` + modular `src/` scripts)
- [ ] Verified in isolated Python virtual environment (`requirements.txt` + `environment.yml`) and Colab-compatible
- [ ] All code cells executed cleanly with narrative Markdown analysis and inline visualizations
- [ ] Ready for LinkedIn project demonstration video (`#cognifyz #cognifyzTech #cognifyzTechnologies`)
