# Delayed-label model-quality monitoring

The existing inference monitor reports input, prediction-distribution, PSI, missingness, and latency signals. Those are useful drift diagnostics, but they do not tell you whether predictions remain accurate after real ratings become available.

Task 1 now includes a separate retrospective helper, `evaluate_labeled_batch()`, for that later quality check.

## Required data contract

Create a CSV only after joining actual outcomes to their original predictions using a **non-null unique prediction ID**. The CLI defaults to a `Prediction ID` column; configure `--id-col` for another stable key.

For example:

| Prediction ID | Restaurant ID | Aggregate rating | Predicted Rating |
|---|---:|---:|---:|
| pred-0001 | 10001 | 4.2 | 4.0 |
| pred-0002 | 10002 | 3.7 | 3.9 |

Do not join by row order, and do not assume an aggregate rating collected today is necessarily the correct label for an older prediction. Record the prediction timestamp and define the label-observation window in the upstream data pipeline.

## Run the quality check

```bash
python -m scripts.evaluate_labeled_batch labeled_predictions.csv \
  --id-col "Prediction ID" \
  --actual-col "Aggregate rating" \
  --prediction-col "Predicted Rating" \
  --exclude-unrated \
  --max-mae 0.35 \
  --max-rmse 0.45 \
  --min-within-0-50-pct 80 \
  --output reports/labeled_batch_metrics.json
```

Use `--exclude-unrated` when measuring rated quality (Track B-like scope). This option excludes only rows whose actual rating is exactly `0.0`, the dataset's explicit unrated sentinel. Missing or non-numeric labels, non-finite values, negative ratings, and ratings above `4.9` are rejected before any rows are filtered; malformed rows must not be silently treated as unrated. Predictions are also checked for finite values and the `[0.0, 4.9]` range. Keep valid zero-valued target rows only when the operational question explicitly concerns the full-data regime (Track A-like scope). Thresholds are optional business-policy inputs, not universal defaults. Set them from a documented service objective and a stable baseline. The command exits with status 2 if a configured threshold is breached, making it suitable for a scheduled job or monitoring wrapper.

The report includes MSE, RMSE, MAE, R² (when mathematically defined), prediction bias, median/p90/p95 absolute error, and percentages within 0.25 and 0.50 rating points. Small batches are flagged; they should not be treated as statistically stable evidence.

## Important limitations

- The evaluate_labeled_batch() helper is a retrospective metric calculator. The dashboard now writes prediction metadata with stable Prediction IDs through src/event_store.py, and the event-store CLI can attach delayed labels by ID. The event store does not itself collect labels from a third-party source, authenticate their provenance, schedule checks, or deliver alerts.
- The CLI verifies IDs are non-null and unique within the supplied CSV; it cannot prove that the upstream join is semantically correct.
- The default SQLite event store is not durable on ephemeral hosts. Hosted deployments must configure managed PostgreSQL to retain prediction/label history across restarts; the Prediction ID is the auditable join key.
- Ratings can change over time. Define a label window before interpreting error as model degradation.
- Distribution drift and model-quality degradation are different signals. Continue to inspect both.
- These metrics describe the labeled batch; they are not per-restaurant prediction intervals or a substitute for temporal/external validation.


## Prediction event capture added

The Streamlit app now emits a stable Prediction ID for each scored row and persists model/track/version metadata, timestamp, predicted rating, and input-support flags. It intentionally does not persist raw restaurant names, addresses, other input values, or a rating that happens to be present in the scoring upload.

The default SQLite database is suitable for local development. Hosted deployments with ephemeral filesystems should configure managed PostgreSQL using PREDICTION_EVENT_STORE_URL and install the optional postgres extra. See VALIDATION_ROADMAP.md for setup and operational boundaries.

Delayed-label import example:

```bash
python -m src.event_store ingest-labels delayed_labels.csv \
  --id-col "Prediction ID" --actual-col "Aggregate rating"
python -m src.event_store evaluate --output reports/delayed_label_store_metrics.json
```

Labels must be joined upstream using the exact Prediction ID, with a documented label-observation window. The importer rejects duplicates, unknown IDs, repeat labelling, non-finite ratings and values outside [0.0, 4.9].
