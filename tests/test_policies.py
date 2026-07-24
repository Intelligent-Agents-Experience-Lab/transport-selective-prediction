from __future__ import annotations

import numpy as np

from transport_selective.policies import (
    coverage_threshold,
    evaluate_policy,
    fixed_threshold,
    risk_threshold,
)


def test_coverage_threshold_selects_nearest_attainable_coverage() -> None:
    probabilities = np.array([0.99, 0.90, 0.80, 0.70, 0.60])
    outcomes = np.ones(5, dtype=int)

    policy = coverage_threshold(outcomes, probabilities, 0.60)

    assert policy.threshold == 0.80
    assert policy.source_coverage == 0.60


def test_empirical_risk_maximises_coverage_and_ucb_is_conservative() -> None:
    probabilities = np.array([0.99, 0.98, 0.90, 0.80, 0.70])
    outcomes = np.array([1, 1, 1, 0, 0])

    empirical = risk_threshold(
        outcomes, probabilities, 0.05, use_upper_bound=False
    )
    upper_bound = risk_threshold(
        outcomes, probabilities, 0.50, use_upper_bound=True
    )

    assert empirical.feasible
    assert empirical.source_coverage == 0.60
    assert empirical.source_risk == 0.0
    assert not upper_bound.feasible
    assert upper_bound.failure_reason == "no_threshold_satisfies_source_risk_target"


def test_zero_accepted_cases_are_not_successful() -> None:
    outcomes = np.array([0, 1])
    probabilities = np.array([0.4, 0.6])
    policy = fixed_threshold(outcomes, probabilities, 0.9)
    evaluated = evaluate_policy(outcomes, probabilities, policy)

    assert not policy.feasible
    assert evaluated["coverage"] == 0.0
    assert evaluated["selective_risk"] is None

