"""Lightweight production REST API for Restaurant Rating Prediction (stdlib ThreadingHTTPServer).

Serves SHA-256-verified inference pipelines across all three benchmark tracks without
adding heavy web-framework dependencies to `requirements-inference.txt`:
- GET  /health
- POST /predict            (defaults to Track B: rated restaurant quality)
- POST /predict/{track}    (track in: track_b, track_c, track_a)
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.inference import RestaurantRatingPipeline, load_pipeline, rating_tier_from_score

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
MAX_REQUEST_BYTES = 2 * 1024 * 1024  # 2 MB payload cap
MAX_API_BATCH_ROWS = 5_000

TRACK_ARTIFACTS: dict[str, str] = {
    "track_b": "best_rated_pipeline.joblib",
    "track_c": "best_coldstart_pipeline.joblib",
    "track_a": "best_full_pipeline.joblib",
}


def load_api_pipelines(models_dir: Path = DEFAULT_MODELS_DIR) -> dict[str, RestaurantRatingPipeline]:
    """Load and SHA-256-verify all three serving pipelines from disk."""
    manifest_path = models_dir / "manifest.json"
    return {
        track: load_pipeline(
            model_path=models_dir / filename,
            manifest_path=manifest_path,
            require_trusted_manifest=True,
            strict_compatibility=False,
        )
        for track, filename in TRACK_ARTIFACTS.items()
    }


def _parse_records_payload(raw_bytes: bytes) -> pd.DataFrame:
    """Parse JSON request body into a normalized inference DataFrame."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed JSON payload: {exc}") from exc

    if isinstance(payload, dict) and "records" in payload:
        records = payload["records"]
    elif isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Payload must be a JSON object, a list of objects, or {'records': [...]}.")

    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError("Payload 'records' must be a non-empty list of JSON objects.")
    if len(records) > MAX_API_BATCH_ROWS:
        raise ValueError(f"Batch size {len(records)} exceeds API limit of {MAX_API_BATCH_ROWS} records.")
    return pd.DataFrame(records)


class InferenceRequestHandler(BaseHTTPRequestHandler):
    """HTTP JSON request handler backed by pre-loaded SHA-256-verified pipelines."""

    server_version = "Task1RestaurantAPI/2.0"

    def __init__(self, *args: Any, pipelines: dict[str, RestaurantRatingPipeline], **kwargs: Any) -> None:
        self.pipelines = pipelines
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path != "/health":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            return

        models_info = {}
        for track, pipe in self.pipelines.items():
            compat = pipe.compatibility_report()
            models_info[track] = {
                "model_name": pipe.model_name,
                "include_votes": pipe.include_votes,
                "compatible": compat["compatible"],
                "artifact_schema_version": pipe.metadata.get("artifact_schema_version"),
                "frozen_test_r2": pipe.metadata.get("frozen_test_r2"),
                "frozen_test_rmse": pipe.metadata.get("frozen_test_rmse"),
            }
        self._send_json(
            HTTPStatus.OK,
            {"status": "ok", "manifest_verified": True, "tracks": models_info},
        )

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/predict":
            track = "track_b"
        elif path.startswith("/predict/"):
            track = path.split("/predict/", 1)[1]
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            return

        if track not in self.pipelines:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": f"Unknown track '{track}'. Choose from {sorted(self.pipelines.keys())}."},
            )
            return

        content_length_raw = self.headers.get("Content-Length")
        if content_length_raw is None:
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length header is required."})
            return
        try:
            content_length = int(content_length_raw)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return
        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE if content_length > MAX_REQUEST_BYTES else HTTPStatus.BAD_REQUEST,
                {"error": f"Request payload must be between 1 byte and {MAX_REQUEST_BYTES} bytes."},
            )
            return

        raw_bytes = self.rfile.read(content_length)
        try:
            df_input = _parse_records_payload(raw_bytes)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        pipeline = self.pipelines[track]
        try:
            preds, report = pipeline.predict_and_monitor(df_input, warn_unseen=False)
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
            return
        except Exception:
            logger.exception("Unexpected REST API inference failure")
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal prediction error."})
            return

        scores = [round(float(p), 4) for p in np.asarray(preds, dtype=float)]
        self._send_json(
            HTTPStatus.OK,
            {
                "track": track,
                "model_name": pipeline.model_name,
                "n_records": len(scores),
                "predictions": scores,
                "tiers": [rating_tier_from_score(s) for s in scores],
                "latency_ms": round(float(report["latency_ms"]), 3),
                "drift_alerts": report["drift_alerts"],
            },
        )


def create_api_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> ThreadingHTTPServer:
    """Instantiate a configured HTTP serving instance without starting the blocking loop."""
    pipelines = load_api_pipelines(models_dir=models_dir)
    handler_cls = partial(InferenceRequestHandler, pipelines=pipelines)
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start REST inference server for restaurant rating prediction.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = create_api_server(host=args.host, port=args.port, models_dir=args.models_dir)
    logger.info("Serving REST inference API at http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
