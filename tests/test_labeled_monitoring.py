"""Tests for delayed-label quality and inference telemetry monitoring."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_labeled_batch import main as evaluate_labeled_batch_cli
from src.monitoring import evaluate_labeled_batch, monitor_inference_batch


def test_evaluate_labeled_batch_reports_regression_metrics_and_thresholds():
    y_true = np.array([3.0, 4.0, 4.5])
    y_pred = np.array([3.2, 3.8, 4.9])

    report = evaluate_labeled_batch(
        y_true,
        y_pred,
        max_mae=0.20,
        max_rmse=0.25,
        min_within_0_50_pct=100.0,
        min_batch_size=5,
    )

    metrics = report["metrics"]
    assert report["scope"] == "retrospective_labeled_batch"
    assert report["batch_size"] == 3
    assert report["small_batch_warning"] is True
    assert metrics["mae"] == pytest.approx(0.8 / 3.0)
    assert metrics["mse"] == pytest.approx(0.08)
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.08))
    assert metrics["bias_pred_minus_actual"] == pytest.approx(0.4 / 3.0)
    assert metrics["within_0_50_pct"] == pytest.approx(100.0)
    assert metrics["r2"] == pytest.approx(1.0 - 0.24 / (7.0 / 6.0))
    assert len(report["alerts"]) == 2
    assert any("MAE" in alert for alert in report["alerts"])
    assert any("RMSE" in alert for alert in report["alerts"])


def test_evaluate_labeled_batch_handles_constant_target_without_fake_r2():
    report = evaluate_labeled_batch([3.5, 3.5], [3.4, 3.6])
    assert report["metrics"]["r2"] is None


@pytest.mark.parametrize(
    ("y_true", "y_pred", "match"),
    [
        ([], [], "at least one row"),
        ([3.0], [3.0, 3.1], "identical row counts"),
        ([3.0, np.nan], [3.0, 3.1], "finite"),
        ([5.0], [4.0], "within"),
        ([3.0], [np.inf], "finite"),
        ([True], [3.5], "boolean"),
        ([3.5], [False], "boolean"),
    ],
)
def test_evaluate_labeled_batch_rejects_invalid_inputs(y_true, y_pred, match):
    with pytest.raises(ValueError, match=match):
        evaluate_labeled_batch(y_true, y_pred)


def test_evaluate_labeled_batch_validates_policy_thresholds():
    with pytest.raises(ValueError, match="max_mae"):
        evaluate_labeled_batch([3.0], [3.1], max_mae=-0.1)
    with pytest.raises(ValueError, match="min_within_0_50_pct"):
        evaluate_labeled_batch([3.0], [3.1], min_within_0_50_pct=101.0)
    with pytest.raises(ValueError, match="min_batch_size"):
        evaluate_labeled_batch([3.0], [3.1], min_batch_size=0)


@pytest.mark.parametrize(
    ("df", "preds", "latency", "match"),
    [
        (pd.DataFrame(), [], 1.0, "empty"),
        (pd.DataFrame({"x": [1, 2]}), [3.0], 1.0, "count"),
        (pd.DataFrame({"x": [1]}), [np.nan], 1.0, "finite"),
        (pd.DataFrame({"x": [1]}), [5.0], 1.0, "within"),
        (pd.DataFrame({"x": [1]}), [3.0], -1.0, "latency_ms"),
    ],
)
def test_inference_monitor_rejects_invalid_batches(df, preds, latency, match):
    with pytest.raises(ValueError, match=match):
        monitor_inference_batch(df, preds, latency_ms=latency)



def _run_labeled_batch_cli(tmp_path, monkeypatch, frame, extra_args):
    csv_path = tmp_path / "labeled_predictions.csv"
    report_path = tmp_path / "metrics.json"
    frame.to_csv(csv_path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_labeled_batch",
            str(csv_path),
            *extra_args,
            "--output",
            str(report_path),
        ],
    )
    evaluate_labeled_batch_cli()
    return json.loads(report_path.read_text(encoding="utf-8"))


def test_cli_excludes_only_explicit_zero_unrated_rows(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "Prediction ID": ["unrated-1", "rated-1"],
            "Aggregate rating": [0.0, 4.0],
            "Predicted Rating": [3.5, 3.8],
        }
    )

    report = _run_labeled_batch_cli(
        tmp_path, monkeypatch, frame, ["--exclude-unrated"]
    )

    assert report["rated_only"] is True
    assert report["batch_size"] == 1
    assert report["metrics"]["mae"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("invalid_actual", "error_message"),
    [
        (-0.1, "within [0.0, 4.9]"),
        (5.0, "within [0.0, 4.9]"),
        (np.nan, "finite numeric values"),
        (np.inf, "finite numeric values"),
        ("not-a-rating", "finite numeric values"),
    ],
)
def test_cli_rejects_invalid_actuals_instead_of_dropping_them_as_unrated(
    tmp_path, monkeypatch, capsys, invalid_actual, error_message
):
    frame = pd.DataFrame(
        {
            "Prediction ID": ["unrated-1", "invalid-1"],
            "Aggregate rating": [0.0, invalid_actual],
            "Predicted Rating": [3.5, 3.8],
        }
    )
    csv_path = tmp_path / "labeled_predictions.csv"
    frame.to_csv(csv_path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_labeled_batch",
            str(csv_path),
            "--exclude-unrated",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        evaluate_labeled_batch_cli()

    assert exc_info.value.code == 2
    assert error_message in capsys.readouterr().err


def test_cli_rejects_invalid_prediction_even_on_unrated_row(
    tmp_path, monkeypatch, capsys
):
    frame = pd.DataFrame(
        {
            "Prediction ID": ["unrated-1"],
            "Aggregate rating": [0.0],
            "Predicted Rating": [np.nan],
        }
    )
    csv_path = tmp_path / "labeled_predictions.csv"
    frame.to_csv(csv_path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_labeled_batch",
            str(csv_path),
            "--exclude-unrated",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        evaluate_labeled_batch_cli()

    assert exc_info.value.code == 2
    assert "Predicted Rating" in capsys.readouterr().err
