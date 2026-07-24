from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CohortManifest:
    cohort_id: str
    source_file: str
    sha256: str
    parser: str
    rows_raw: int
    rows_harmonised: int
    columns: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentSpec:
    target_cohort: str
    seed: int
    feature_panel: str
    model: str
    calibration: str
    policy_kind: str
    policy_target: float | None

    @property
    def experiment_id(self) -> str:
        target = "none" if self.policy_target is None else f"{self.policy_target:.3f}"
        return (
            f"{self.target_cohort}__s{self.seed:03d}__{self.feature_panel}__"
            f"{self.model}__{self.calibration}__{self.policy_kind}__{target}"
        )


@dataclass(frozen=True)
class PredictionRecord:
    experiment_id: str
    patient_key: str
    true_outcome: int
    probability: float
    confidence: float
    predicted_class: int
    accepted: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricRecord:
    experiment_id: str
    target_cohort: str
    seed: int
    calibration: str
    policy_kind: str
    policy_target: float | None
    subgroup: str
    metric: str
    estimate: float | None
    status: str
    failure_reason: str | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

