"""Create reproducible 500-row CSVs for the Streamlit batch-monitoring demo.

The shifted file deliberately changes Votes and City. It is synthetic drift
for demonstrating diagnostics, not evidence of naturally occurring production drift.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.inference import OPTIONAL_TEXT_COLUMNS, REQUIRED_BASE_COLUMNS
from src.preprocessing import clean_raw_dataset, load_raw_dataset


def create_demo_batches(
    csv_path: str | Path = "Dataset .csv",
    output_dir: str | Path = "demo_data",
    rows: int = 500,
    random_state: int = 42,
) -> tuple[Path, Path]:
    """Write a stable sample and a controlled-shift copy with inference columns only."""
    if rows < 20:
        raise ValueError("rows must be at least 20 so monitoring is not in small-batch mode.")

    raw = load_raw_dataset(csv_path)
    clean, _ = clean_raw_dataset(raw, drop_qa_rows=True)
    input_columns = [
        *REQUIRED_BASE_COLUMNS,
        *OPTIONAL_TEXT_COLUMNS.keys(),
        "Votes",
    ]
    missing = [column for column in input_columns if column not in clean.columns]
    if missing:
        raise ValueError(f"Dataset is missing inference input columns: {missing}")
    if rows > len(clean):
        raise ValueError(f"Requested {rows} rows, but only {len(clean)} clean rows are available.")

    stable = (
        clean.sample(n=rows, random_state=random_state)
        .loc[:, input_columns]
        .reset_index(drop=True)
    )
    shifted = stable.copy()
    shifted["Votes"] = (
        pd.to_numeric(shifted["Votes"], errors="coerce").fillna(0).mul(10).round().astype("int64")
    )
    shifted["City"] = "Synthetic Drift City"

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stable_path = out / f"stable_batch_{rows}.csv"
    shifted_path = out / f"controlled_shift_batch_{rows}.csv"
    stable.to_csv(stable_path, index=False)
    shifted.to_csv(shifted_path, index=False)
    return stable_path, shifted_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="Dataset .csv", help="Path to the supplied restaurant dataset.")
    parser.add_argument("--output-dir", default="demo_data", help="Directory for generated demo CSVs.")
    parser.add_argument("--rows", type=int, default=500, help="Number of rows per CSV (minimum 20).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    args = parser.parse_args()

    stable_path, shifted_path = create_demo_batches(
        csv_path=args.csv,
        output_dir=args.output_dir,
        rows=args.rows,
        random_state=args.seed,
    )
    print(f"Stable batch: {stable_path}")
    print(f"Controlled-shift batch: {shifted_path}")
    print("The shifted file is a synthetic monitoring demonstration, not production drift evidence.")


if __name__ == "__main__":
    main()
