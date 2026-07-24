from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd

from transport_selective.config import load_config
from transport_selective.reporting import _bootstrap_primary


def test_bootstrap_draws_are_paired_across_methods_and_deterministic() -> None:
    config = copy.deepcopy(
        load_config(Path(__file__).parents[1] / "config" / "analysis.yaml")
    )
    config["analysis"]["bootstrap"]["repetitions"] = 30
    rows = []
    probabilities = [0.1, 0.2, 0.3, 0.4, 0.45, 0.49, 0.51, 0.6, 0.7, 0.8, 0.9, 0.95]
    outcomes = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    for seed in (0, 1, 2):
        for patient, (probability, outcome) in enumerate(
            zip(probabilities, outcomes, strict=True)
        ):
            for calibration, policy_kind, policy_target in (
                ("uncalibrated", "nonselective", None),
                ("platt", "nonselective", None),
                ("platt", "coverage", 0.8),
            ):
                rows.append(
                    {
                        "target_cohort": "synthetic",
                        "seed": seed,
                        "patient_id": f"p{patient:02d}",
                        "outcome": outcome,
                        "probability": probability,
                        "calibration": calibration,
                        "policy_kind": policy_kind,
                        "policy_target": policy_target,
                        "accepted": (
                            True
                            if policy_kind == "nonselective"
                            else max(probability, 1 - probability) >= 0.6
                        ),
                    }
                )
    predictions = pd.DataFrame(rows)

    first = _bootstrap_primary(predictions, config)
    second = _bootstrap_primary(predictions, config)
    paired = first[
        (first["setting"] == "paired_difference")
        & first["metric"].isin(
            [
                "platt_minus_uncalibrated_brier",
                "platt_minus_uncalibrated_aurc",
            ]
        )
    ]

    pd.testing.assert_frame_equal(first, second)
    assert (paired[["estimate", "ci_lower", "ci_upper"]] == 0).all().all()
    assert first["paired_draws_across_methods"].all()

