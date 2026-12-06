"""Tests for delayed-label quality and inference telemetry monitoring."""

import numpy as np
import pandas as pd
import pytest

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
