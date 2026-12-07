# Project Schedule & Execution Plan — Task 1: Predict Restaurant Ratings

**Program:** Cognifyz Technologies Machine Learning Internship Program  
**Project:** Task 1 — Predict Restaurant Ratings  
**Target Variable:** `Aggregate rating` (`0.0` to `4.9`)  
**Dataset:** `Dataset .csv` (`9,551` raw rows, `21` columns)  
**Engineering Standard:** Modular, leakage-free, CI-tested Python package (`src/`) paired with a synchronized Jupyter/Colab report notebook (`Task1_Predict_Restaurant_Ratings.ipynb`).

---

## 1. Work Breakdown Structure (WBS) & Timeline

| Phase | Milestone | Key Deliverables & Technical Gates | Planned Effort | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Environment & Portable Packaging** | Reproducible tooling | • Isolated Python 3.12 `.venv`, `pyproject.toml`, & minimal `requirements-inference.txt` (no TF/PyTorch/Jupyter)<br>• Portable `requirements.txt`, `environment.yml`, & clearly labeled Windows-only `requirements-lock.txt` snapshot<br>• GitHub Actions Linux CI (`.github/workflows/ci.yml`) + Colab bootstrap | 0.5 Day | **Completed** |
| **Phase 2: Deep Data Audit & EDA** | Schema, anomalies, leakage & EDA visuals | • Audited encoding (`UTF-8-SIG` BOM), duplicates, & zero-variance `Switch to order menu`<br>• Handled sentinel zeros (`499` coords, `18` cost) & `9` missing `Cuisines` rows without data loss<br>• Removed 1 QA staging record (`Test Restaruants for Medio`, `34.0, 35.0`)<br>• Proved deterministic target leakage (`Rating color`, `Rating text`) & `Votes <= 3` zero-rating threshold (`0` exceptions) + Simpson's Paradox | 1.0 Day | **Completed** |
| **Phase 3: Canonical Preprocessing (`src/preprocessing.py`)** | Leakage-free split & vectorized feature pipeline | • Stratified 70% / 15% / 15% Train / Validation / Test split before fitting any transformers<br>• Fully vectorized coordinate & cost lookups using composite `(Country Code, City)`, `(Country Code, City, Locality)`, and `(Currency, Price range)` keys<br>• Currency-independent `Price range` z-score fallback + `cost_unavailable` flag for unseen currencies<br>• BallTree 2 km spatial density, `log1p(Votes)`, top-35 multi-hot cuisines, 5-fold cross-fitted `TargetEncoder`, `OrdinalEncoder`, `OneHotEncoder`, `StandardScaler` | 1.0 Day | **Completed** |
| **Phase 4: Multi-Framework Modeling (`src/models.py`, `src/train_evaluate.py`)** | Optional-import model zoo & 3-track evaluation | • **Track B (Primary Quality Benchmark, $n=7,403$)**, **Track C (Pre-Launch Cold-Start without `Votes`)**, **Track A (Full Dataset, $n=9,550$)**<br>• Optional imports for `xgboost`, `lightgbm`, `torch`, `tensorflow`/`keras`<br>• Deterministic `DataLoader` generator + op determinism for PyTorch & Keras<br>• Validation-RMSE selection + linear-only Adjusted $R^2$ + Train+Val (`85%`) deployment retraining after freezing test metrics | 1.5 Days | **Completed** |
| **Phase 5: Robustness, CI Tests & Inference (`tests/`, `src/inference.py`)** | Automated tests, brand/geo CV & strict inference checks | • 5-fold row CV + 5-fold & 3×5 repeated shuffled `GroupKFold` (Tracks B, C, A) using Unicode-normalized `Restaurant Name` + 5-fold geographic holdout CV (`Country Code`, `City`) + brand/geo cluster 95% bootstrap CIs<br>• Strict inference & raw training validation, SHA-256 `models/manifest.json` verification, strict artifact compatibility checks & lightweight drift monitoring (`src/monitoring.py`)<br>• Automated `pytest` suite (`tests/test_pipeline.py` & `tests/test_new_functionality.py`) + GitHub Actions CI | 1.0 Day | **Completed** |
| **Phase 6: Documentation & Submission Packaging** | Synchronized docs & GitHub delivery | • Notebook refactored to import canonically from `src/` and re-executed cleanly<br>• Synchronized `README.md` & `PROJECT_SCHEDULE.md`<br>• Verified fresh CLI training, notebook execution, inference, tests & pushed to GitHub | 0.5 Day | **Completed** |

---

## 2. Risk Register & Mitigation Strategy

| Risk Identified | Impact | Mitigation Applied |
| :--- | :--- | :--- |
| **Target Leakage via `Rating color` / `Rating text`** | Artificially inflates $R^2$ to `0.9873`; model fails in real inference | Proven deterministically (`0` overlap across intervals) and excluded; enforced by automated leakage unit test |
| **Surrogate ID Leakage (`Restaurant ID`)** | Model memorizes ingestion IDs instead of restaurant attributes | Excluded from predictors and guarded by automated test |
| **Zero-Inflated Bimodal Target (`Votes <= 3` $\iff$ `0.0`)** | Full-dataset $R^2 \approx 0.966$ exaggerates true quality prediction accuracy | Track B (rated only) established as primary quality benchmark; Track C isolates pre-launch prediction without `Votes` |
| **Brand Overlap in Row-Level CV & Single-Split Variance** | Row-level CV leaks chain identity; single `GroupShuffleSplit` depends on one random draw | Added 5-fold `GroupKFold` by `Restaurant Name`, repeated 5-split `GroupShuffleSplit`, and brand-cluster bootstrap CIs |
| **Cross-Country City/Locality Collisions & Currency Mixing** | Duplicate city/locality names (`40` localities across cities) or raw global cost fallback distort international inference | Consistent `(Country Code, City)` / `(Country Code, City, Locality)` composite keys + currency-independent `Price range` z-score fallback |
| **Artifact Drift & Mandatory Heavy Dependencies** | Unchecked `.joblib` deserialization mismatches or forcing TF/PyTorch on inference servers | Optional imports + `requirements-inference.txt` + `artifact_schema_version` / package compatibility verification in `load_pipeline()` |

---

## 3. Verification & Delivery Status
- [x] Deep data audit, leakage exclusion, and sentinel handling completed
- [x] Single canonical vectorized `src/` pipeline (`preprocessing`, `models`, `train_evaluate`, `inference`) implemented
- [x] Optional ML/DL framework imports + `requirements-inference.txt` + `pyproject.toml` configured
- [x] 5-fold row CV, 5-fold & 3×5 repeated shuffled `GroupKFold` (Tracks B, C, A), geographic holdout CV, and cluster bootstrap CIs verified
- [x] Artifact compatibility checks, SHA-256 `models/manifest.json` verification, strict validation, monitoring baseline, and neural reproducibility verified
- [x] Automated `pytest` suite (`tests/test_pipeline.py` & `tests/test_new_functionality.py`) and GitHub Actions CI workflow (`.github/workflows/ci.yml`) added
- [x] Executed `Task1_Predict_Restaurant_Ratings.ipynb` synced with `src/` and documentation
- [x] All deliverables committed and pushed to GitHub (`https://github.com/subornoroychowdhury7-afk/task-1`)

*Note: External Cognifyz program steps (completing 2 additional tasks from the 4-task list, recording a LinkedIn showcase video per `Machine Learning.pdf` Slides 3–5, and submitting the completion form) remain with the intern. For technical repository review, `EVALUATOR_WALKTHROUGH.md` provides a live reproducible inspection guide.*
