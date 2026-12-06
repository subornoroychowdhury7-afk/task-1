"""Evaluate a CSV of delayed ground-truth ratings against stored predictions.

Example:
    python -m scripts.evaluate_labeled_batch labeled_predictions.csv \
        --id-col "Prediction ID" \
        --actual-col "Aggregate rating" --prediction-col "Predicted Rating" \
        --max-mae 0.35 --max-rmse 0.45 --output reports/labeled_batch_metrics.json

The input file must already join each prediction to its eventual label by a
non-null unique prediction ID. Do not align rows by position across independently
sorted files. Set --exclude-unrated for the rated-quality track.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring import evaluate_labeled_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing matched IDs, actual ratings and predictions.")
    parser.add_argument("--id-col", default="Prediction ID")
    parser.add_argument("--actual-col", default="Aggregate rating")
    parser.add_argument("--prediction-col", default="Predicted Rating")
    parser.add_argument("--exclude-unrated", action="store_true", help="Exclude only rows whose actual rating is exactly 0 (the unrated sentinel).")
    parser.add_argument("--max-mae", type=float, default=None)
    parser.add_argument("--max-rmse", type=float, default=None)
    parser.add_argument("--min-within-0-50-pct", type=float, default=None)
    parser.add_argument("--min-batch-size", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report destination.")
    args = parser.parse_args()

    if not args.csv.is_file():
        parser.error(f"Input CSV does not exist: {args.csv}")

    frame = pd.read_csv(args.csv)
    required = (args.id_col, args.actual_col, args.prediction_col)
    missing = [col for col in required if col not in frame.columns]
    if missing:
        parser.error(f"Input CSV is missing required column(s): {missing}")
    if frame[args.id_col].isna().any():
        parser.error(f"ID column {args.id_col!r} contains null values.")
    if frame[args.id_col].duplicated().any():
        parser.error(
            f"ID column {args.id_col!r} must be unique; duplicate IDs indicate an ambiguous label/prediction join."
        )

    actual = pd.to_numeric(frame[args.actual_col], errors="coerce")
    predicted = pd.to_numeric(frame[args.prediction_col], errors="coerce")

    # Validate the complete input before filtering. Otherwise NaN and negative
    # labels also compare false to "> 0" and can silently disappear as "unrated".
    for column_name, values in (
        (args.actual_col, actual),
        (args.prediction_col, predicted),
    ):
        numeric_values = values.to_numpy(dtype=float)
        if not np.isfinite(numeric_values).all():
            parser.error(
                f"Column {column_name!r} must contain only finite numeric values."
            )

    if ((actual < 0.0) | (actual > 4.9)).any():
        parser.error(
            f"Column {args.actual_col!r} must contain ratings within [0.0, 4.9]; "
            "only exactly 0.0 is the unrated sentinel."
        )
    if ((predicted < 0.0) | (predicted > 4.9)).any():
        parser.error(
            f"Column {args.prediction_col!r} must contain predictions within [0.0, 4.9]."
        )

    if args.exclude_unrated:
        # The actual rating is validated above; only the explicit 0.0 sentinel
        # is excluded. Missing, malformed, negative, and out-of-range values fail.
        rated = actual != 0.0
        actual = actual.loc[rated]
        predicted = predicted.loc[rated]

    report = evaluate_labeled_batch(
        actual,
        predicted,
        max_mae=args.max_mae,
        max_rmse=args.max_rmse,
        min_within_0_50_pct=args.min_within_0_50_pct,
        min_batch_size=args.min_batch_size,
    )
    report["id_column"] = args.id_col
    report["rated_only"] = bool(args.exclude_unrated)
    payload = json.dumps(report, indent=2, allow_nan=False)

    if args.output is None:
        print(payload)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"Saved labeled-batch metrics to {args.output}")

    if report["alerts"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
