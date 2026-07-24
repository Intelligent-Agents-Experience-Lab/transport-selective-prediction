from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression


def clip_probabilities(probabilities, epsilon: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(probabilities, dtype=float), epsilon, 1 - epsilon)


def logits(probabilities, epsilon: float = 1e-6) -> np.ndarray:
    clipped = clip_probabilities(probabilities, epsilon)
    return np.log(clipped / (1 - clipped))


def fit_platt_parameters(
    probabilities, outcomes, *, epsilon: float = 1e-6, max_iter: int = 50
) -> tuple[float, float]:
    scores = logits(probabilities, epsilon)
    y = np.asarray(outcomes, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("Platt scaling requires both outcome classes")
    design = np.column_stack([np.ones_like(scores), scores])
    beta = np.array([0.0, 1.0])
    ridge = np.diag([epsilon, epsilon])
    for _ in range(max_iter):
        linear = design @ beta
        fitted = 1 / (1 + np.exp(-np.clip(linear, -40, 40)))
        weights = np.maximum(fitted * (1 - fitted), epsilon)
        hessian = design.T @ (weights[:, None] * design) + ridge
        gradient = design.T @ (y - fitted) - ridge @ beta
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[0]), float(beta[1])


@dataclass
class PlattCalibrator:
    epsilon: float = 1e-6
    intercept_: float | None = None
    slope_: float | None = None

    def fit(self, probabilities, outcomes) -> "PlattCalibrator":
        self.intercept_, self.slope_ = fit_platt_parameters(
            probabilities, outcomes, epsilon=self.epsilon
        )
        return self

    def predict(self, probabilities) -> np.ndarray:
        if self.intercept_ is None or self.slope_ is None:
            raise RuntimeError("Calibrator has not been fitted")
        linear = self.intercept_ + self.slope_ * logits(probabilities, self.epsilon)
        return clip_probabilities(
            1 / (1 + np.exp(-np.clip(linear, -40, 40))), self.epsilon
        )


@dataclass
class IsotonicCalibrator:
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        self.model = IsotonicRegression(out_of_bounds="clip")

    def fit(self, probabilities, outcomes) -> "IsotonicCalibrator":
        self.model.fit(np.asarray(probabilities), np.asarray(outcomes))
        return self

    def predict(self, probabilities) -> np.ndarray:
        return clip_probabilities(
            self.model.predict(np.asarray(probabilities)), self.epsilon
        )

