# Evaluator Walkthrough (No Recording Required)

**Live application:** https://task001.streamlit.app/  
**Source repository:** https://github.com/subornoroychowdhury7-afk/task-1

This guide lets an evaluator inspect the working application and supporting evidence directly without a screen recording. *(For official Cognifyz internship completion, `Machine Learning.pdf` Slides 3–5 additionally specify completing any 3 of 4 tasks and sharing a LinkedIn showcase video alongside the submission form.)*

## 1. Verify the project and reproducibility

1. Open the repository README and review the three prediction tracks and their separate intended use cases.
2. Open **Actions** and confirm the latest workflow on `main` completed successfully.
3. Review the test suite under `tests/`, the canonical implementation under `src/`, and the saved-artifact manifest at `models/manifest.json`.
4. Review [DATASET_PROVENANCE.md](DATASET_PROVENANCE.md) for the task-supplied dataset's source status and reuse boundaries. The supplied data has no timestamp or independent external dataset, so temporal and external validation are not claimed.

## 2. Inspect the live application

Open the Streamlit application and confirm that all three saved pipelines load with successful integrity/compatibility checks.

- **Track B — Rated quality:** use a restaurant with a valid Votes value. This is the primary quality-prediction benchmark.
- **Track C — No-Votes cold-start proxy:** select the no-Votes pipeline and provide the remaining required restaurant attributes. This measures performance when Votes are unavailable. It is a proxy for pre-launch inference, not an independently sampled cohort of genuinely new restaurants.
- **Track A — Full dataset:** inspect the all-record prediction track. Its high R² must be interpreted carefully because the dataset contains a strong rated/unrated regime split.

A single prediction demonstrates inference functionality, not predictive accuracy. Accuracy claims should come from the held-out and cross-validation reports. For the December 4 refresh-run candidate metrics, use the README's latest-refresh tables and refreshed CSV reports; do not infer those candidate metrics from the live app, which still loads the frozen deployed artifacts.

## 3. Inspect batch scoring, support diagnostics, and event IDs

Score the sample batch and inspect the generated `Prediction ID`, `Input Support Status`, `Unseen City`, and `Unseen Currency` columns. These IDs are the join keys for delayed labels. The support fields indicate unfamiliar or missing inputs; they are not prediction confidence intervals.

The dashboard records metadata-only prediction events. Local runs use SQLite by default. A hosted deployment should configure a managed PostgreSQL URL through Streamlit Secrets before treating the event history as durable.


Generate the demonstration CSVs from the repository root:

```bash
python scripts/create_demo_batches.py --rows 500
```

Upload `demo_data/stable_batch_500.csv` for ordinary batch scoring. Then upload `demo_data/controlled_shift_batch_500.csv` to inspect the controlled distribution-shift alerts.

The second batch is deliberately synthetic. It tests whether the monitoring logic detects known changes; it is not evidence of naturally occurring production drift or model accuracy degradation. PSI measures distribution shift, not model performance.

## 4. Inspect model quality and limitations

Prioritize these repository artifacts:

- `reports/track_b_rated_metrics.csv`: primary rated-quality benchmark and model comparison.
- `reports/repeated_group_cv_5fold_rated.csv`: repeated unseen-restaurant-name grouped evaluation.
- `reports/geo_cv_5fold_rated.csv`: unseen-city geographic evaluation.
- `reports/slice_analysis_best_rated.csv`: held-out performance across geography and price ranges.
- `reports/residual_diagnostics_best_rated.csv`: held-out bias, RMSE, MAE, median and 90th-percentile absolute error, and within-tolerance rates.
- `reports/summary.json`: compact machine-readable evaluation summary.
- `reports/presentation_text_audit.md`: automatically regenerated editable slide text plus a snapshot interpretation. Slide 6 presents December 4 refresh-run candidate metrics; slide 7 labels its comparison visual as the frozen benchmark snapshot; slide 8 identifies the SHAP explanation as the frozen deployed LightGBM model while noting that the refresh-run candidate is XGBoost; slide 9 reports refreshed pooled OOF metrics; slide 10 labels its example predictions as frozen deployed artifacts. The live app continues to use the tracked artifacts in `models/`. The text audit does not inspect image pixels or independently verify visual-asset provenance.

Use pooled OOF columns when comparing grouped evaluation with unequal fold sizes. Fold-macro metrics give each fold equal weight; pooled OOF metrics combine held-out predictions row by row. Repeated GroupKFold repeats reuse the same dataset and groups and are not independent experiments.

## 5. Interpretation checklist

- Track B is the primary rated-quality benchmark; do not substitute Track A's R² for it.
- Track C measures a no-Votes cold-start proxy on rated restaurants; it does not independently validate performance on a cohort of newly opened restaurants.
- Restaurant-name grouping is a proxy for chain identity, not a verified chain identifier.
- Geographic holdout tests unseen `(Country Code, City)` groups.
- The fixed test split, grouped CV, and CI artifact checks are distinct evidence types.
- Do not claim temporal validation, independent external validation, causal feature effects, or production accuracy monitoring from the supplied data.
