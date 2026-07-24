from __future__ import annotations

import numpy as np

from transport_selective.metrics import (
    aurc,
    expected_calibration_error,
    probability_metrics,
    selective_metrics,
)


def test_aurc_uses_high_to_low_confidence_cumulative_risk() -> None:
    outcomes = np.array([1, 0, 1, 0])
    probabilities = np.array([0.90, 0.80, 0.60, 0.55])
    expected = np.mean([0.0, 0.5, 1 / 3, 0.5])
    assert aurc(outcomes, probabilities) == expected


def test_ece_and_undefined_selective_metrics() -> None:
    outcomes = np.array([0, 1])
    probabilities = np.array([0.25, 0.75])
    assert expected_calibration_error(outcomes, probabilities, bins=2) == 0.25

    metrics = selective_metrics(outcomes, probabilities, [False, False])
    assert metrics["coverage"] == 0.0
    assert np.isnan(metrics["selective_risk"])
    assert np.isnan(metrics["accepted_false_negative_rate"])


def test_probability_metrics_handle_single_class_without_crashing() -> None:
    metrics = probability_metrics([1, 1, 1], [0.6, 0.7, 0.8])
    assert np.isnan(metrics["auroc"])
    assert np.isnan(metrics["calibration_slope"])
    assert metrics["sensitivity"] == 1.0

