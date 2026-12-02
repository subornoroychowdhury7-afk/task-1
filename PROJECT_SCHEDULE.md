# Project Schedule & Execution Plan — Task 1: Predict Restaurant Ratings

**Program:** Cognifyz Technologies Machine Learning Internship Program  
**Project:** Task 1 — Predict Restaurant Ratings  
**Target Variable:** `Aggregate rating` (`0.0` to `4.9`)  
**Dataset:** `Dataset .csv` (`9,551` raw rows, `21` columns)  
**Engineering Standard:** Modular, leakage-free, unit-tested Python package (`src/`) paired with a synchronized Jupyter/Colab report notebook (`Task1_Predict_Restaurant_Ratings.ipynb`).

---

## 1. Work Breakdown Structure (WBS) & Timeline

| Phase | Milestone | Key Deliverables & Technical Gates | Planned Effort | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Environment & Portable Packaging** | Reproducible tooling | • Isolated Python 3.12 `.venv` & Jupyter kernel (`task1-ml`)<br>• Portable direct dependencies in `requirements.txt` + `requirements-lock.txt` + `environment.yml` (Conda)<br>• Google Colab repository bootstrap without duplicating source code | 0.5 Day | **Completed** |
| **Phase 2: Deep Data Audit & EDA** | Schema, anomalies, leakage & EDA visuals | • Audited encoding (`UTF-8-SIG` BOM), duplicates, & zero-variance `Switch to order menu`<br>• Handled sentinel zeros (`499` coords, `18` cost) & `9` missing `Cuisines` rows without data loss<br>• Removed 1 QA staging record (`Test Restaruants for Medio`, `34.0, 35.0`)<br>• Proved deterministic target leakage (`Rating color`, `Rating text`) & `Votes <= 3` zero-rating threshold (`0` exceptions) + Simpson's Paradox | 1.0 Day | **Completed** |
| **Phase 3: Canonical Preprocessing (`src/preprocessing.py`)** | Leakage-free split & feature pipeline | • Stratified 70% / 15% / 15% Train / Validation / Test split before fitting any transformers<br>• Composite `(Country Code, City)` and `(Country Code, City, Locality)` grouping keys<br>• Currency-independent `Price range` z-score fallback + `cost_unavailable` flag for unseen currencies<br>• BallTree 2 km spatial density, `log1p(Votes)`, top-35 multi-hot cuisines, 5-fold cross-fitted `TargetEncoder`, `OrdinalEncoder`, `OneHotEncoder`, `StandardScaler` | 1.0 Day | **Completed** |
| **Phase 4: Multi-Framework Modeling (`src/models.py`, `src/train_evaluate.py`)** | Train & evaluate 10+ models across 3 tracks | • **Track B (Primary Quality Benchmark, $n=7,403$)**, **Track C (Pre-Launch Cold-Start without `Votes`)**, **Track A (Full Dataset, $n=9,550$)**<br>• `scikit-learn` baselines/trees, `XGBoost`, `LightGBM`, `PyTorch` Residual MLP, `TensorFlow/Keras` MLP, & `Two-Stage Hurdle (XGB)`<br>• Validation-RMSE (`val_rmse`) model selection + linear-only Adjusted $R^2$ | 1.5 Days | **Completed** |
| **Phase 5: Validation, Automated Tests & Inference** | `tests/test_pipeline.py` & `src/inference.py` | • `pytest` suite covering schema, missing values, QA removal, leakage protection, train/test isolation, `Country+City` grouping, currency fallback, reproducibility, serialization & inference validation<br>• Validated `load_pipeline()` / `predict()` inference wrapper with serialized `.joblib` models<br>• 5-fold CV, brand `GroupShuffleSplit`, slice diagnostics, Permutation Importance & associational SHAP analysis | 1.0 Day | **Completed** |
| **Phase 6: Documentation & Submission Packaging** | Synchronized docs & GitHub delivery | • Notebook refactored to import canonically from `src/` and re-executed cleanly<br>• Synchronized `README.md` & `PROJECT_SCHEDULE.md`<br>• Clean environment installation & fresh inference verified; pushed to GitHub | 0.5 Day | **Completed** |

---

## 2. Risk Register & Mitigation Strategy

| Risk Identified | Impact | Mitigation Applied |
| :--- | :--- | :--- |
| **Target Leakage via `Rating color` / `Rating text`** | Artificially inflates $R^2$ to `0.9873`; model fails in real inference | Proven deterministically (`0` overlap across intervals) and excluded; enforced by automated leakage unit test |
| **Surrogate ID Leakage (`Restaurant ID`)** | Model memorizes ingestion IDs instead of restaurant attributes | Excluded from predictors and guarded by automated test |
| **Zero-Inflated Bimodal Target (`Votes <= 3` $\iff$ `0.0`)** | Full-dataset $R^2 \approx 0.966$ exaggerates true quality prediction accuracy | Track B (rated only) established as primary quality benchmark; Track C isolates pre-launch prediction without `Votes` |
| **Cross-Country City/Locality Collisions & Currency Mixing** | Duplicate city/locality names (`40` localities across cities) or raw global cost fallback distort international inference | Consistent `(Country Code, City)` / `(Country Code, City, Locality)` composite keys + currency-independent `Price range` z-score fallback |
| **Duplicate Pipeline Logic Across Notebook & CLI** | Divergent predictions if notebook and `src/` drift | Single canonical implementation in `src/`; notebook imports directly from `src/` |

---

## 3. Verification & Delivery Status
- [x] Deep data audit, leakage exclusion, and sentinel handling completed
- [x] Single canonical `src/` pipeline (`preprocessing`, `models`, `train_evaluate`, `inference`) implemented
- [x] Automated `pytest` suite (`tests/test_pipeline.py`) passing
- [x] Saved `.joblib` models and `reports/` verified in fresh Python subprocess
- [x] Portable `requirements.txt`, `requirements-lock.txt`, and `environment.yml` verified
- [x] Executed `Task1_Predict_Restaurant_Ratings.ipynb` synced with `src/` and documentation
- [x] All deliverables pushed to GitHub (`https://github.com/subornoroychowdhury7-afk/task-1`)

*Note: External Cognifyz internship submission actions (recording a personal LinkedIn demo video and submitting the external program form once released) remain with the intern.*
