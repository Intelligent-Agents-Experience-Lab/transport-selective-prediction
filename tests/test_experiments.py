from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from transport_selective.config import load_config
from transport_selective.experiments import (
    run_single_experiment,
    stratified_source_split,
)


COHORTS = ("cleveland", "hungary", "switzerland", "va")


def _synthetic_frame(rows_per_cohort: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(41)
    records: list[dict[str, object]] = []
    for cohort_index, cohort in enumerate(COHORTS):
        for index in range(rows_per_cohort):
            disease = index % 2
            records.append(
                {
                    "patient_id": f"{cohort}_{index:03d}",
                    "cohort": cohort,
                    "age": 45 + 8 * disease + rng.normal(),
                    "sex": index % 2,
                    "cp": 1 + index % 4,
                    "trestbps": 120 + 6 * disease + rng.normal(),
                    "chol": 210 + cohort_index * 5 + rng.normal(),
                    "fbs": index % 2,
                    "restecg": index % 3,
                    "thalach": 155 - 10 * disease + rng.normal(),
                    "exang": disease,
                    "oldpeak": 0.3 + disease + abs(rng.normal(scale=0.1)),
                    "slope": 1 + index % 3,
                    "ca": index % 4,
                    "thal": (3, 6, 7)[index % 3],
                    "num": disease,
                    "disease": disease,
                }
            )
    return pd.DataFrame(records)


def _test_config() -> dict:
    config_path = Path(__file__).parents[1] / "config" / "analysis.yaml"
    config = copy.deepcopy(load_config(config_path))
    config["analysis"]["logistic_regression"]["cv_folds"] = 3
    config["analysis"]["logistic_regression"]["c_grid"] = [1.0]
    config["analysis"]["save_models"] = False
    return config


def test_source_split_is_disjoint_exhaustive_and_deterministic() -> None:
    frame = _synthetic_frame()
    source = frame[frame["cohort"] != "va"]
    config = _test_config()

    first = stratified_source_split(source, 3, config)
    second = stratified_source_split(source, 3, config)

    all_indices = np.concatenate(list(first.values()))
    assert len(all_indices) == len(np.unique(all_indices)) == len(source)
    assert set(all_indices) == set(source.index)
    assert all(np.array_equal(first[key], second[key]) for key in first)
    assert {key: len(value) for key, value in first.items()} == {
        "training": 108,
        "calibration": 36,
        "policy": 36,
    }


def test_source_split_accepts_policy_size_sensitivity() -> None:
    frame = _synthetic_frame()
    source = frame[frame["cohort"] != "va"]
    config = _test_config()

    larger_policy = stratified_source_split(
        source,
        3,
        config,
        {"training": 0.60, "calibration": 0.10, "policy": 0.30},
    )
    smaller_policy = stratified_source_split(
        source,
        3,
        config,
        {"training": 0.60, "calibration": 0.30, "policy": 0.10},
    )

    assert {key: len(value) for key, value in larger_policy.items()} == {
        "training": 108,
        "calibration": 18,
        "policy": 54,
    }
    assert {key: len(value) for key, value in smaller_policy.items()} == {
        "training": 108,
        "calibration": 53,
        "policy": 19,
    }
    assert set(np.concatenate(list(larger_policy.values()))) == set(source.index)
    assert set(np.concatenate(list(smaller_policy.values()))) == set(source.index)


def test_one_target_one_seed_run_never_uses_target_for_fitting(
    tmp_path: Path,
) -> None:
    frame = _synthetic_frame()
    config = _test_config()
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    frame.to_parquet(processed / "heart_disease.parquet", index=False)
    with (processed / "feature_panels.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"core": ["age", "sex", "cp"], "extended": ["age", "sex", "cp"]},
            handle,
        )

    result = run_single_experiment(
        config=config,
        root=tmp_path,
        frame=frame,
        target_cohort="va",
        source_cohorts=["cleveland", "hungary", "switzerland"],
        seed=0,
        feature_panel_name="core",
        features=["age", "sex", "cp"],
        model_name="logistic",
        calibration_methods=["uncalibrated", "platt"],
        result_set="integration",
    )

    split = pd.read_parquet(
        next((tmp_path / "results" / "splits").glob("integration*.parquet"))
    )
    prediction = pd.read_parquet(
        next((tmp_path / "results" / "predictions").glob("integration*.parquet"))
    )
    assert result["status"] == "complete"
    assert set(split.loc[split["role"] == "external_target", "cohort"]) == {"va"}
    assert "va" not in set(split.loc[split["role"] != "external_target", "cohort"])
    assert set(prediction["patient_id"]) == set(
        frame.loc[frame["cohort"] == "va", "patient_id"]
    )
    assert prediction["experiment_id"].nunique() == 26
    assert prediction.groupby(
        ["calibration", "policy_kind", "policy_target"], dropna=False
    ).ngroups == 26

