from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import log_loss

from transport_selective.calibration import PlattCalibrator, logits


def test_platt_scaling_recovers_a_monotone_logistic_distortion() -> None:
    rng = np.random.default_rng(112)
    raw = rng.uniform(0.03, 0.97, size=4000)
    true_probability = 1 / (1 + np.exp(-(-1.0 + 0.65 * logits(raw))))
    outcomes = rng.binomial(1, true_probability)

    fitted = PlattCalibrator().fit(raw, outcomes).predict(raw)

    assert log_loss(outcomes, fitted) < log_loss(outcomes, raw)
    assert np.all((fitted > 0) & (fitted < 1))


def test_platt_scaling_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="both outcome classes"):
        PlattCalibrator().fit([0.2, 0.7], [1, 1])

