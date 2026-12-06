# Validation and production-readiness roadmap

## What the supplied dataset can and cannot support

The supplied 9,551-row dataset has no observation timestamp and the project has no separately sourced external evaluation set. A temporal holdout, future-period validation, and independent external validation therefore cannot be claimed from the current material. Do not manufacture timestamps from row order, Git commit dates, or file modification times. Do not present a second copy or a matching-schema Kaggle mirror as an independent test set.

The project already reports:
- A stratified random train/validation/test split.
- Restaurant-name-grouped cross-validation, where normalized names are only a proxy for chain identity.
- Geographic GroupKFold by (Country Code, City).
- A no-Votes proxy benchmark, which is not an independently sampled new-opening cohort.

These answer useful but different questions. Geographic pooled OOF R² is lower than the random-split rated benchmark, so unseen-city predictions require extra caution.

## External and temporal validation protocol

Before collecting new data:
1. Confirm written permission, licensing, permitted use, and a documented source for every external field.
2. Define the prediction timestamp and label timestamp. A feature must be available at prediction time; a rating observed later cannot be used as an input.
3. Define a stable restaurant/outlet identifier, source revision, currency semantics, geography normalization and rating-scale mapping.
4. Store the raw source file in a controlled location, record its SHA-256, acquisition time and schema version, and retain a reproducible transformation script.
5. Freeze the model and thresholds before looking at the external test labels.

For temporal evaluation:
- Use a date-based split with training data strictly earlier than validation/calibration/test periods.
- Group related outlets by a verified chain or outlet identifier where possible.
- Report the time window, number of restaurants, number of groups, data coverage and missingness for every partition.
- Measure RMSE, MAE, R², bias, median/p90 absolute error, and within-0.25/within-0.50 rating-point rates.
- Report performance separately for familiar and unseen cities, currencies, cuisine groups, and rating ranges.
- Compare against a naive baseline and the frozen currently deployed model.
- Do not tune using the final external or future-period test labels.

For external validation:
- Prefer a separately governed source with a compatible definition of aggregate rating.
- Verify restaurant identity and duplicate/near-duplicate overlap before evaluation.
- Document schema mapping and feature availability at scoring time.
- Report any population or country coverage differences and avoid pooling highly different regimes without slice analysis.

## Input-support diagnostics

The inference pipeline now exposes `input_support_report()`. It flags unseen (Country Code, City) pairs, unseen currencies, unseen cuisines, missing/sentinel coordinates, and missing/sentinel cost. The dashboard includes these flags in batch output and warns when records need review.

These are support diagnostics, not a calibrated confidence score, prediction interval, or guarantee of error. No individual prediction interval is displayed because the current artifacts do not carry a separately held-out uncertainty-calibration set. A future interval should be calibrated on data not used for model selection, ideally with time-aware or group-aware calibration matching the target deployment setting.

## Event capture and delayed labels

The dashboard assigns a Prediction ID to every scored row and stores model name, track, artifact SHA-256, prediction, timestamp and input-support flags. Raw restaurant inputs and labels included in a scoring upload are not copied to the event store.

The default SQLite store is suitable for local development only. A hosted app with ephemeral filesystem must use managed PostgreSQL to retain events across restarts. Install the optional driver:
```bash
pip install -e ".[postgres]"
```

For Streamlit Community Cloud, add this to the app's Secrets settings (TOML); do not commit credentials:
```toml
PREDICTION_EVENT_STORE_URL = "postgresql://USER:PASSWORD@HOST:5432/DATABASE"
```

Export or obtain delayed outcomes with columns `Prediction ID` and `Aggregate rating`, then attach them:
```bash
python -m src.event_store ingest-labels delayed_labels.csv \
  --id-col "Prediction ID" --actual-col "Aggregate rating"
python -m src.event_store evaluate \
  --max-mae 0.35 --max-rmse 0.45 \
  --output reports/delayed_label_store_metrics.json
```

Thresholds above are examples only. Set operational alert thresholds from a documented service objective and a representative baseline. The importer rejects duplicate IDs, unknown IDs, previously labelled events and ratings outside [0.0, 4.9]. Ensure the upstream label join is semantically correct and has the intended observation window.

The database stores prediction metadata, not a complete raw-input audit log. Access control, retention, backups, encryption, label-source authentication, scheduled evaluation and alert delivery still belong to the deployed infrastructure.

## Remaining production controls

- Configure managed database secrets and access controls; do not place credentials in the repository.
- Use database backups, retention rules and an operational migration process.
- Add a signed artifact manifest or separately trusted provenance attestation.
- Add deployment rollback and model-promotion approvals.
- Add request authentication, rate limiting, service-level monitoring and load testing before serving production traffic.
