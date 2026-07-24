from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from transport_selective.config import load_config
from transport_selective.experiments import run_single_experiment
from transport_selective.secondary_domain import (
    BCW_COLUMNS,
    BCW_FEATURES,
    assign_temporal_cohorts,
    load_secondary_config,
    parse_bcw_original,
)


def _project_root() -> Path:
    return Path(__file__).parents[1]


def _documented_frame() -> pd.DataFrame:
    rows = 699
    data = {
        "sample_code_number": np.arange(1, rows + 1),
        **{
            feature: 1 + np.arange(rows) % 10
            for feature in BCW_FEATURES
        },
        "class_code": np.where(np.arange(rows) % 3 == 0, 4, 2),
    }
    return pd.DataFrame(data, columns=BCW_COLUMNS)


def test_temporal_groups_are_exhaustive_and_outcome_independent() -> None:
    config = load_secondary_config(
        _project_root() / "config" / "secondary_breast_cancer.yaml"
    )
    frame = _documented_frame()
    assigned = assign_temporal_cohorts(frame, config)

    assert assigned.groupby("original_group").size().to_dict() == {
        1: 367,
        2: 70,
        3: 31,
        4: 17,
        5: 48,
        6: 49,
        7: 31,
        8: 86,
    }
    assert assigned.groupby("cohort").size().to_dict() == {
        "bcw_1989_jan": 367,
        "bcw_1989oct_1990feb": 101,
        "bcw_1990apr_1991jan": 114,
        "bcw_1991jun_nov": 117,
    }

    reversed_outcomes = frame.copy()
    reversed_outcomes["class_code"] = reversed_outcomes["class_code"].map({2: 4, 4: 2})
    reassigned = assign_temporal_cohorts(reversed_outcomes, config)
    assert assigned["cohort"].equals(reassigned["cohort"])


def test_bcw_parser_handles_documented_missing_value(tmp_path: Path) -> None:
    source = tmp_path / "breast-cancer-wisconsin.data"
    source.write_text(
        "1000025,5,1,1,1,2,1,3,1,1,2\n"
        "1002945,5,4,4,5,7,?,3,2,1,2\n",
        encoding="utf-8",
    )
    frame = parse_bcw_original(source)

    assert frame.shape == (2, 11)
    assert frame["bare_nuclei"].isna().sum() == 1
    assert frame["class_code"].tolist() == [2, 2]


def test_experiment_runner_supports_domain_without_sex(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    records: list[dict[str, object]] = []
    cohorts = ("era_a", "era_b", "era_c", "era_d")
    for cohort_index, cohort in enumerate(cohorts):
        for index in range(60):
            outcome = index % 2
            record: dict[str, object] = {
                "patient_id": f"{cohort}_{index:03d}",
                "cohort": cohort,
                "disease": outcome,
            }
            for feature_index, feature in enumerate(BCW_FEATURES):
                record[feature] = (
                    3
                    + 2 * outcome
                    + 0.1 * cohort_index
                    + rng.normal(scale=0.3)
                    + feature_index * 0.01
                )
            records.append(record)
    frame = pd.DataFrame(records)
    data_path = tmp_path / "secondary.parquet"
    frame.to_parquet(data_path, index=False)
    config = copy.deepcopy(
        load_config(_project_root() / "config" / "analysis.yaml")
    )
    config["data"]["predictors"] = {
        "continuous": BCW_FEATURES,
        "categorical": [],
    }
    config["analysis"]["logistic_regression"]["cv_folds"] = 3
    config["analysis"]["logistic_regression"]["c_grid"] = [1.0]
    config["analysis"]["save_models"] = False

    result = run_single_experiment(
        config=config,
        root=tmp_path,
        frame=frame,
        target_cohort="era_d",
        source_cohorts=["era_a", "era_b", "era_c"],
        seed=0,
        feature_panel_name="bcw",
        features=BCW_FEATURES,
        model_name="logistic",
        calibration_methods=["uncalibrated", "platt"],
        result_set="secondary_test",
        data_path_override=data_path,
        subgroup_column=None,
    )

    prediction_path = next(
        (tmp_path / "results" / "predictions").glob("secondary_test__*.parquet")
    )
    predictions = pd.read_parquet(prediction_path)
    assert result["status"] == "complete"
    assert predictions["sex"].isna().all()
    assert set(predictions["patient_id"]) == set(
        frame.loc[frame["cohort"] == "era_d", "patient_id"]
    )
