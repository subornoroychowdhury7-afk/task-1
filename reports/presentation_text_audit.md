# Presentation text audit: Task1_Restaurant_Rating_Presentation.pptx

Slide count: 10

> **Snapshot note:** Slides 6, 8, 9, and 10 retain figures and model labels from the previously frozen benchmark/deployment snapshot (including Track B LightGBM and its SHAP explanation). The 2026-12-04 full refresh independently selected XGBoost for Track B and identifies XGBoost as the refreshed SHAP model; it also regenerated pooled OOF results. The README's “Latest full evaluation refresh” section and refreshed CSV/JSON reports are authoritative for that rerun. Do not interpret the deck's older figures as the new refresh-run results. The tracked model artifacts were intentionally not replaced. The slide deck itself remains a historical snapshot pending a future presentation refresh; this extracted audit makes that limitation explicit.

## Slide 1

Restaurant Rating Prediction System
An End-to-End, Leakage-Free Machine Learning Solution & Live Web DashboardCognifyz Technologies Machine Learning Internship — Task 1
Live Dashboard: https://task001.streamlit.app/Repository: https://github.com/subornoroychowdhury7-afk/task-1

## Slide 2

1. Business Objective & Real-World Impact
Forecasting customer ratings (0.0 – 4.9) accurately before and after launch

What Problem Does This Solve?
•  Food platforms and restaurateurs need reliable estimates of expected customer ratings based on restaurant attributes.
•  Using 9,551 real restaurant records across 15 countries, we predict ratings from location, cuisine, pricing, and service options.
•  We separate already-rated venues from brand-new pre-launch venues (which have no customer votes yet) so forecasts match real business use cases.

Key Stakeholders & Decisions Supported
•  New Restaurant Launch Planning: Estimate likely quality tier before opening using Track C (no customer votes required).
•  Marketplace Ranking & Discovery: Benchmark established venues using Track B (typical error ~0.316 rating points).
•  Engineering & Operations: Deployed as a validated Streamlit web dashboard with upload limits, integrity checks, and drift monitoring.

## Slide 3

2. Understanding the Data: Two Distinct Rating Regimes
Every restaurant with <= 3 votes is unrated (0.0); every restaurant with >= 4 votes is rated (1.8–4.9)

Why Separating Regimes Matters
•  Out of 9,550 clean records, 2,147 restaurants sit at exactly 0.0 ('Not rated').
•  100% of unrated rows have 3 or fewer votes, while 100% of rated rows have 4 or more votes.
•  Combining both groups creates an artificially high accuracy score (R² = 0.966) just from spotting the 4-vote threshold.
•  Evaluating rated venues separately gives an honest measure of quality prediction.

Distribution of Aggregate Ratings (left) and relationship between customer Votes and Ratings (right).

## Slide 4

3. Data Cleaning & Leakage Prevention
Ensuring the model learns real business signals rather than post-hoc labels

Disciplined Data Preparation
•  Removed 1 verified QA staging record ('Test Restaruants for Medio'), leaving 9,550 clean restaurants.
•  Preserved 499 records with (0, 0) coordinates and 18 records with zero cost as explicit missing indicators instead of dropping data.
•  Normalized meal costs within each currency (z-score & city ratio) so Rupees, Dollars, and Pounds are never mixed on the same raw scale.

Zero Target Leakage Guarantee
•  'Rating color' (e.g., Dark Green) and 'Rating text' (e.g., Excellent) are derived directly from the final rating.
•  Including them artificially inflates R² to 0.9873, which is unusable in real prediction because those labels do not exist beforehand.
•  Both columns and surrogate IDs are strictly excluded and verified by automated unit tests.

## Slide 5

4. Global Geography, Price Tiers & Cuisine Trends
Market location, local purchasing power, and cuisine mix strongly shape ratings

Geographic coverage across 15 countries (India represents ~90.6% of records, with distinct international markets).

Higher price tiers correlate with higher median ratings; top cuisines show clear average score differences.

## Slide 6

5. Three Evaluation Tracks for Honest Benchmarking
Each track answers a distinct business question with fair, leak-free splits

Track B: Primary Quality Model
•  Scope: Rated restaurants only (1.8 – 4.9 stars, n = 7,403).
•  Inputs: Votes, geography, cuisines, normalized pricing, and service flags.
•  Winner (by Validation RMSE): LightGBM.
•  Held-out Test R²: 0.6674 | Test RMSE: 0.3160.

Track C: Pre-Launch Cold-Start
•  Scope: Rated restaurants WITHOUT Votes (for new openings).
•  Inputs: Geography, cuisines, pricing, and operations only.
•  Winner (by Validation RMSE): XGBoost.
•  Held-out Test R²: 0.5804 (strongest in known cities; lower in unseen cities).

Track A: Full-Dataset Regime
•  Scope: All 9,550 restaurants (unrated 0.0 when Votes <= 3 + rated 1.8 – 4.9).
•  High R² (0.9664) is driven primarily by distinguishing unrated vs. rated status.
•  Not equivalent to rated-restaurant quality prediction (Track B is the quality benchmark).
•  Winner (by Validation RMSE): XGBoost (Test RMSE: 0.2772).

## Slide 7

6. Model Selection Across 8 Candidate Architectures
Linear baselines, random forests, gradient-boosted trees, PyTorch & Keras neural nets

Strict Split & Selection Protocol
•  Stratified 70% Train / 15% Validation / 15% Test split.
•  All encoders, scalers, and spatial densities fit strictly on training data.
•  Winners selected solely by Validation RMSE before touching the Test set.
•  Gradient-boosted trees (LightGBM, XGBoost) consistently outperformed linear and neural models.

Model benchmark comparison across Tracks A, B, and C alongside deep learning convergence curves.

## Slide 8

7. What Drives Predictions? (Model Explainability)
SHAP attribution and permutation importance on the winning LightGBM model

Both SHAP and permutation importance identify Votes, city/locality encoding, cuisine, and chain scale as top drivers.

SHAP beeswarm plot showing how higher engagement and premium locality signals push predicted ratings upward.

## Slide 9

8. Generalization Stress Tests & Error Diagnostics
Validating unseen restaurant chains, unseen cities, and residual stability

Beyond Standard Row-Level Testing
•  Restaurant-Name-Group Proxy (3×5 Repeated GroupKFold): Track B R² = 0.6195; Track C R² = 0.5275 (proxy for chain identity).
•  Unseen Cities (5-Fold Geographic Holdout CV): Rated R² = 0.4068 ± 0.1582 (5 folds: 0.2214, 0.2983, 0.3868, 0.5175, 0.6101; RMSE = 0.3864).
•  Uncertainty Scope: Row-based and cluster-based bootstrap 95% CIs reflect aggregate test dispersion—not guaranteed per-restaurant intervals.
•  Automated QA: 35+ pytest checks covering leakage, validation, tampering, UI & drift.

Actual vs. Predicted ratings and residual distribution showing unbiased, well-calibrated errors.

## Slide 10

9. Live Web Application & Production-Oriented Safeguards
https://task001.streamlit.app/ — Interactive scoring, batch monitoring, and integrity checks

Operational Controls Built In
•  SHA-256 Integrity Check: Verifies model checksums against manifest.json before deserialization.
•  Resource & Schema Guards: Enforces 5 MB / 5,000-row upload limits and strict input validation.
•  Diagnostic Drift Monitoring: Computes numeric & categorical PSI on uploaded CSV batches.
•  Cross-Platform CI: Verified on Linux (Python 3.11 & 3.12) and Windows.

Track B (LightGBM): 3.81 / 4.9

Track C (Cold-Start XGBoost): 3.87 / 4.9

Track A (Full Dataset XGBoost): 3.82 / 4.9
