"""Prediction event capture and delayed-label evaluation.

SQLite is the zero-configuration local backend. Set PREDICTION_EVENT_STORE_URL to a
PostgreSQL URL (and install the postgres extra) for shared persistent storage.
Only prediction metadata and support diagnostics are stored; raw restaurant inputs
and labels supplied in the prediction request are deliberately not persisted.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd

from src.monitoring import evaluate_labeled_batch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / "prediction_events.sqlite3"


class PredictionEventStore:
    """Persist prediction IDs and model metadata, then join labels by stable ID."""

    def __init__(self, database_url: str | None = None, *, sqlite_path: str | Path | None = None) -> None:
        self.database_url = database_url or os.getenv("PREDICTION_EVENT_STORE_URL")
        self.backend = "postgresql" if self.database_url and self.database_url.startswith(
            ("postgresql://", "postgres://")
        ) else "sqlite"
        self.sqlite_path: Path | None = None

        if self.backend == "postgresql":
            try:
                import psycopg  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL event storage requires the optional dependency. "
                    "Install with: pip install -e '.[postgres]'"
                ) from exc
        else:
            raw_path = str(sqlite_path) if sqlite_path is not None else None
            if self.database_url:
                if not self.database_url.startswith("sqlite:///"):
                    raise ValueError("Event store URL must use sqlite:///... or postgresql://...")
                raw_path = unquote(self.database_url[len("sqlite:///"):])
            if raw_path is None:
                raw_path = str(DEFAULT_SQLITE_PATH)
            if raw_path == ":memory:":
                raise ValueError("Use a file-backed SQLite path.")
            self.sqlite_path = Path(raw_path)
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        self._initialize()

    @property
    def backend_description(self) -> str:
        return "PostgreSQL" if self.backend == "postgresql" else f"SQLite ({self.sqlite_path})"

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self.backend == "postgresql":
            import psycopg
            with psycopg.connect(self.database_url) as conn:
                yield conn
        else:
            assert self.sqlite_path is not None
            conn = sqlite3.connect(self.sqlite_path, timeout=30)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA foreign_keys=ON")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _sql(self, statement: str) -> str:
        return statement.replace("?", "%s") if self.backend == "postgresql" else statement

    def _initialize(self) -> None:
        with self._connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prediction_events (
                    prediction_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    track TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    predicted_rating DOUBLE PRECISION NOT NULL,
                    support_status TEXT NOT NULL,
                    support_diagnostics_json TEXT NOT NULL,
                    actual_rating DOUBLE PRECISION,
                    label_observed_at TEXT,
                    label_source TEXT
                )
            """)

    def record_predictions(
        self,
        predictions: list[float] | np.ndarray,
        *,
        model_name: str,
        track: str,
        model_version: str = "unversioned",
        support_diagnostics: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Append events and return stable IDs; raw inputs and request-supplied labels are not stored."""
        values = np.asarray(predictions, dtype=float).ravel()
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Predictions must be a non-empty finite numeric sequence.")
        if ((values < 0.0) | (values > 4.9)).any():
            raise ValueError("Predictions must lie within [0.0, 4.9].")
        if not model_name.strip() or not track.strip() or not model_version.strip():
            raise ValueError("model_name, track and model_version must be non-empty.")
        diagnostics = support_diagnostics or [{} for _ in values]
        if len(diagnostics) != len(values):
            raise ValueError("support_diagnostics length must match the prediction count.")

        now = datetime.now(UTC).isoformat()
        ids = [str(uuid.uuid4()) for _ in values]
        rows = []
        for prediction_id, value, diagnostic in zip(ids, values, diagnostics):
            if not isinstance(diagnostic, dict):
                raise TypeError("Each support diagnostic must be a dictionary.")
            status = str(diagnostic.get("support_status", "not_checked"))
            rows.append((
                prediction_id, now, model_name, track, model_version, float(value),
                status, json.dumps(diagnostic, sort_keys=True, default=str),
            ))
        sql = self._sql("""
            INSERT INTO prediction_events (
                prediction_id, created_at, model_name, track, model_version,
                predicted_rating, support_status, support_diagnostics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """)
        with self._connection() as conn:
            with closing(conn.cursor()) as cur:
                cur.executemany(sql, rows)
        return ids

    def attach_labels(
        self,
        labels: pd.DataFrame,
        *,
        id_column: str = "Prediction ID",
        actual_column: str = "Aggregate rating",
    ) -> int:
        """Attach delayed labels to existing IDs; reject unknown, duplicate or already-labelled IDs."""
        if not isinstance(labels, pd.DataFrame) or labels.empty:
            raise ValueError("Labels must be a non-empty pandas DataFrame.")
        missing = [name for name in (id_column, actual_column) if name not in labels.columns]
        if missing:
            raise ValueError(f"Label file is missing required column(s): {missing}.")
        if labels[id_column].isna().any():
            raise ValueError("Prediction IDs cannot be null.")
        ids = labels[id_column].astype(str).str.strip()
        if (ids == "").any() or ids.duplicated().any():
            raise ValueError("Prediction IDs must be non-empty and unique within the label batch.")
        if pd.api.types.is_bool_dtype(labels[actual_column]) or labels[actual_column].apply(
            lambda v: isinstance(v, (bool, np.bool_))
        ).any():
            raise ValueError("Actual ratings must be finite numeric values, not boolean values.")
        actual = pd.to_numeric(labels[actual_column], errors="coerce")
        if actual.isna().any() or not np.isfinite(actual.to_numpy(dtype=float)).all():
            raise ValueError("Actual ratings must be finite numeric values.")
        if ((actual < 0.0) | (actual > 4.9)).any():
            raise ValueError("Actual ratings must lie within [0.0, 4.9].")

        observed_at = datetime.now(UTC).isoformat()
        id_list = ids.tolist()
        existing_labels: dict[str, float | None] = {}
        chunk_size = 500
        with self._connection() as conn:
            for start in range(0, len(id_list), chunk_size):
                chunk = id_list[start : start + chunk_size]
                placeholders = ", ".join("?" for _ in chunk)
                select_sql = self._sql(
                    f"SELECT prediction_id, actual_rating FROM prediction_events WHERE prediction_id IN ({placeholders})"
                )
                for row in conn.execute(select_sql, tuple(chunk)).fetchall():
                    pid = row["prediction_id"] if hasattr(row, "keys") else row[0]
                    old_val = row["actual_rating"] if hasattr(row, "keys") else row[1]
                    existing_labels[str(pid)] = old_val

            for prediction_id in id_list:
                if prediction_id not in existing_labels:
                    raise ValueError(f"Unknown Prediction ID: {prediction_id}")
                if existing_labels[prediction_id] is not None:
                    raise ValueError(f"Prediction ID already has an attached label: {prediction_id}")

            update_sql = self._sql("""
                UPDATE prediction_events
                SET actual_rating = ?, label_observed_at = ?, label_source = ?
                WHERE prediction_id = ? AND actual_rating IS NULL
            """)
            update_rows = [
                (float(value), observed_at, "delayed_label_import", prediction_id)
                for prediction_id, value in zip(id_list, actual.to_numpy(dtype=float))
            ]
            with closing(conn.cursor()) as cur:
                cur.executemany(update_sql, update_rows)
        return len(id_list)

    def get_labeled_events(self) -> pd.DataFrame:
        query = """
            SELECT prediction_id, created_at, model_name, track, model_version,
                   predicted_rating, actual_rating, label_observed_at, label_source
            FROM prediction_events
            WHERE actual_rating IS NOT NULL
            ORDER BY label_observed_at, prediction_id
        """
        with self._connection() as conn:
            cursor = conn.execute(query)
            rows = cursor.fetchall()
            if not rows:
                return pd.DataFrame(columns=[
                    "prediction_id", "created_at", "model_name", "track", "model_version",
                    "predicted_rating", "actual_rating", "label_observed_at", "label_source",
                ])
            if self.backend == "postgresql":
                return pd.DataFrame(rows, columns=[column.name for column in cursor.description])
            return pd.DataFrame([dict(row) for row in rows])

    def evaluate_labeled_events(
        self,
        *,
        max_mae: float | None = None,
        max_rmse: float | None = None,
        min_within_0_50_pct: float | None = None,
    ) -> dict[str, Any]:
        frame = self.get_labeled_events()
        if frame.empty:
            raise ValueError("No delayed labels have been attached to prediction events.")
        report = evaluate_labeled_batch(
            frame["actual_rating"].to_numpy(dtype=float),
            frame["predicted_rating"].to_numpy(dtype=float),
            max_mae=max_mae,
            max_rmse=max_rmse,
            min_within_0_50_pct=min_within_0_50_pct,
        )
        group_reports = []
        group_cols = ["track", "model_name", "model_version"]
        for keys, group in frame.groupby(group_cols, dropna=False):
            metrics = evaluate_labeled_batch(
                group["actual_rating"].to_numpy(dtype=float),
                group["predicted_rating"].to_numpy(dtype=float),
                max_mae=max_mae,
                max_rmse=max_rmse,
                min_within_0_50_pct=min_within_0_50_pct,
            )
            group_reports.append({
                "track": str(keys[0]),
                "model_name": str(keys[1]),
                "model_version": str(keys[2]),
                "metrics": metrics["metrics"],
                "alerts": metrics["alerts"],
                "batch_size": metrics["batch_size"],
            })
        report["grouping"] = {
            "model_versions": sorted(frame["model_version"].astype(str).unique().tolist()),
            "tracks": sorted(frame["track"].astype(str).unique().tolist()),
            "models": sorted(frame["model_name"].astype(str).unique().tolist()),
            "by_track_model_version": group_reports,
        }
        report["source"] = "prediction_event_store"
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and evaluate delayed labels for stored predictions.")
    parser.add_argument("--database-url", default=os.getenv("PREDICTION_EVENT_STORE_URL"))
    parser.add_argument("--sqlite-path", default=str(DEFAULT_SQLITE_PATH))
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest-labels", help="Attach a CSV of delayed labels to prediction IDs.")
    ingest.add_argument("csv", type=Path)
    ingest.add_argument("--id-col", default="Prediction ID")
    ingest.add_argument("--actual-col", default="Aggregate rating")

    evaluate = subparsers.add_parser("evaluate", help="Evaluate all stored events with attached labels.")
    evaluate.add_argument("--output", type=Path, default=Path("reports/delayed_label_store_metrics.json"))
    evaluate.add_argument("--max-mae", type=float, default=None)
    evaluate.add_argument("--max-rmse", type=float, default=None)
    evaluate.add_argument("--min-within-0-50-pct", type=float, default=None)

    args = parser.parse_args()
    store = PredictionEventStore(args.database_url, sqlite_path=args.sqlite_path)
    if args.command == "ingest-labels":
        count = store.attach_labels(
            pd.read_csv(args.csv), id_column=args.id_col, actual_column=args.actual_col
        )
        print(f"Attached delayed labels to {count} prediction event(s) in {store.backend_description}.")
        return

    report = store.evaluate_labeled_events(
        max_mae=args.max_mae,
        max_rmse=args.max_rmse,
        min_within_0_50_pct=args.min_within_0_50_pct,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["alerts"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
