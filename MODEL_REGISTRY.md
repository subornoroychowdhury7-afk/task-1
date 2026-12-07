# Model registry and promotion policy

The machine-readable registry is [models/model_registry.json](models/model_registry.json). It distinguishes currently tracked inference artifacts from later evaluation candidates. The SHA-256 values in the registry must match the artifact manifest before an artifact is loaded.

## Rules

1. A model is deployed only when its artifact is present in `models/`, its checksum is present in `models/manifest.json`, and it is listed under `active_artifacts` in the registry.
2. A better validation or test score does not automatically promote a candidate. Candidate evaluation reports and frozen artifacts are separate.
3. Promotion requires: a reviewed model card, a reproducible training run, frozen holdout metrics, grouped/geographic results, compatibility smoke tests, a regenerated checksum manifest, a registry update, and a rollback artifact.
4. Never update the frozen test metrics after using the test set for tuning. A new independent dataset or future time period is a new evaluation snapshot.
5. The registry is a traceability document, not a cryptographic signature. SHA-256 detects mismatch against the committed manifest; it does not prove publisher identity if an attacker can replace both files. Use a signed manifest or an independently trusted artifact attestation before handling untrusted artifacts.

## Current snapshot

The tracked artifact manifest was created at `2026-12-03T06:17:03Z`. Track B is the rated-quality benchmark and currently points to LightGBM. The December 4 refresh selected XGBoost for all three evaluation tracks, but those refresh candidates were not promoted to the checked-in deployed artifacts.

The SHA-256 checksum of the supplied `Dataset .csv` (`a6dd60a62021bf7e227a7998eb242b4039b1893c541bf33d`) is recorded under `training_snapshot.dataset_sha256`. Whenever a new authorized input file is received, update this hash and regenerate the registry as part of artifact publication.
