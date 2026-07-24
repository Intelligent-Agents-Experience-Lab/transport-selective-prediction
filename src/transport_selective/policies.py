from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class PolicyThreshold:
    kind: str
    target: float | None
    threshold: float
    feasible: bool
    source_coverage: float
    source_risk: float | None
    risk_upper_bound: float | None = None
    failure_reason: str | None = None

    def to_dict(self):
        return asdict(self)


def confidence(probabilities) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    return np.maximum(values, 1 - values)


def accepted_mask(confidences, threshold: float) -> np.ndarray:
    return np.asarray(confidences) >= float(threshold)


def _risk(outcomes, predictions, accepted) -> float | None:
    count = int(np.sum(accepted))
    if count == 0:
        return None
    return float(np.mean(np.asarray(outcomes)[accepted] != np.asarray(predictions)[accepted]))


def fixed_threshold(outcomes, probabilities, target: float) -> PolicyThreshold:
    conf = confidence(probabilities)
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    accepted = accepted_mask(conf, target)
    return PolicyThreshold(
        kind="fixed_confidence",
        target=float(target),
        threshold=float(target),
        feasible=bool(np.any(accepted)),
        source_coverage=float(np.mean(accepted)),
        source_risk=_risk(outcomes, predictions, accepted),
        failure_reason=None if np.any(accepted) else "zero_accepted_cases",
    )


def coverage_threshold(outcomes, probabilities, target: float) -> PolicyThreshold:
    conf = confidence(probabilities)
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    candidates: list[tuple[float, float, float | None]] = []
    for threshold in np.unique(conf):
        accepted = accepted_mask(conf, threshold)
        candidates.append(
            (float(threshold), float(np.mean(accepted)), _risk(outcomes, predictions, accepted))
        )
    candidates.sort(
        key=lambda item: (
            abs(item[1] - target),
            0 if item[1] <= target else 1,
            -item[0],
        )
    )
    threshold, coverage, risk = candidates[0]
    return PolicyThreshold(
        kind="coverage", target=float(target), threshold=threshold, feasible=True,
        source_coverage=coverage, source_risk=risk
    )


def clopper_pearson_upper(errors: int, accepted: int, alpha: float = 0.05) -> float:
    if accepted <= 0:
        return float("nan")
    if errors >= accepted:
        return 1.0
    return float(beta.ppf(1 - alpha, errors + 1, accepted - errors))


def risk_threshold(
    outcomes, probabilities, target: float, *, use_upper_bound: bool, alpha: float = 0.05
) -> PolicyThreshold:
    y = np.asarray(outcomes)
    probs = np.asarray(probabilities)
    conf = confidence(probs)
    predictions = (probs >= 0.5).astype(int)
    feasible: list[tuple[float, float, float, float]] = []
    for threshold in np.unique(conf):
        accepted = accepted_mask(conf, threshold)
        accepted_n = int(np.sum(accepted))
        if accepted_n == 0:
            continue
        errors = int(np.sum(predictions[accepted] != y[accepted]))
        observed = errors / accepted_n
        upper = clopper_pearson_upper(errors, accepted_n, alpha)
        criterion = upper if use_upper_bound else observed
        if criterion <= target:
            feasible.append((float(threshold), accepted_n / len(y), observed, upper))
    kind = "risk_ucb" if use_upper_bound else "risk_empirical"
    if not feasible:
        return PolicyThreshold(
            kind=kind, target=float(target), threshold=float("inf"), feasible=False,
            source_coverage=0.0, source_risk=None, risk_upper_bound=None,
            failure_reason="no_threshold_satisfies_source_risk_target",
        )
    feasible.sort(key=lambda item: (-item[1], item[0]))
    threshold, coverage, observed, upper = feasible[0]
    return PolicyThreshold(
        kind=kind, target=float(target), threshold=threshold, feasible=True,
        source_coverage=coverage, source_risk=observed, risk_upper_bound=upper
    )


def evaluate_policy(outcomes, probabilities, policy: PolicyThreshold) -> dict[str, object]:
    y = np.asarray(outcomes)
    probs = np.asarray(probabilities)
    predictions = (probs >= 0.5).astype(int)
    conf = confidence(probs)
    accepted = (
        accepted_mask(conf, policy.threshold)
        if policy.feasible else np.zeros(len(y), dtype=bool)
    )
    return {
        "predicted_class": predictions,
        "confidence": conf,
        "accepted": accepted,
        "coverage": float(np.mean(accepted)),
        "selective_risk": _risk(y, predictions, accepted),
    }
