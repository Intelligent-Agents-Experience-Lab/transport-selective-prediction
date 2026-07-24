from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .calibration import PlattCalibrator
from .metrics import probability_metrics, selective_metrics
from .policies import PolicyThreshold, coverage_threshold, evaluate_policy
from .provenance import write_json


def _sampling_seed(
    namespace: int,
    cohort_index: int,
    source_seed: int,
    fraction_index: int,
    draw: int,
) -> int:
    sequence = np.random.SeedSequence(
        [namespace, cohort_index, source_seed, fraction_index, draw]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _split_target(
    frame: pd.DataFrame,
    fraction: float,
    sampling_seed: int,
    max_attempts: int,
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(frame))
    for attempt in range(max_attempts):
        adapt, evaluate = train_test_split(
            indices,
            train_size=fraction,
            random_state=sampling_seed + attempt,
            stratify=frame["outcome"],
        )
        if len(np.unique(frame.iloc[adapt]["outcome"])) == 2 and len(
            np.unique(frame.iloc[evaluate]["outcome"])
        ) == 2:
            return np.sort(adapt), np.sort(evaluate)
    raise ValueError(
        "Unable to create adaptation/evaluation subsets containing both classes"
    )


def _policy_from_source_row(row: pd.Series) -> PolicyThreshold:
    return PolicyThreshold(
        kind="coverage",
        target=float(row["target"]),
        threshold=float(row["threshold"]),
        feasible=bool(row["feasible"]),
        source_coverage=float(row["source_coverage"]),
        source_risk=None if pd.isna(row["source_risk"]) else float(row["source_risk"]),
        risk_upper_bound=None,
        failure_reason=row.get("failure_reason"),
    )


def _strategy_record(
    *,
    target: str,
    source_seed: int,
    fraction: float,
    draw: int,
    sampling_seed: int,
    strategy: str,
    labelled_n: int,
    evaluation_n: int,
    outcomes,
    probabilities,
    selected_policy: PolicyThreshold,
    calibrator: PlattCalibrator | None,
    probability_metric_values: dict[str, float],
) -> dict[str, Any]:
    evaluation = evaluate_policy(outcomes, probabilities, selected_policy)
    metrics = dict(probability_metric_values)
    metrics.update(selective_metrics(outcomes, probabilities, evaluation["accepted"]))
    return {
        "target_cohort": target,
        "source_seed": source_seed,
        "adaptation_fraction": fraction,
        "draw": draw,
        "sampling_seed": sampling_seed,
        "strategy": strategy,
        "labelled_n": labelled_n,
        "evaluation_n": evaluation_n,
        "threshold": selected_policy.threshold,
        "policy_feasible": selected_policy.feasible,
        "adaptation_platt_intercept": getattr(calibrator, "intercept_", np.nan),
        "adaptation_platt_slope": getattr(calibrator, "slope_", np.nan),
        **metrics,
    }


def _load_primary_inputs(
    root: Path, target: str, source_seed: int, policy_target: float
) -> tuple[pd.DataFrame, PolicyThreshold]:
    pattern = (
        f"primary__*__target-{target}__s{source_seed:03d}__core__logistic.parquet"
    )
    prediction_matches = sorted((root / "results" / "predictions").glob(pattern))
    policy_matches = sorted((root / "results" / "policies").glob(pattern))
    if len(prediction_matches) != 1 or len(policy_matches) != 1:
        raise FileNotFoundError(
            f"Expected one primary prediction/policy fragment for {target}, "
            f"seed {source_seed}"
        )
    predictions = pd.read_parquet(prediction_matches[0])
    uncalibrated = predictions[
        (predictions["calibration"] == "uncalibrated")
        & (predictions["policy_kind"] == "nonselective")
    ][["patient_id", "outcome", "probability"]].rename(
        columns={"probability": "raw_probability"}
    )
    platt = predictions[
        (predictions["calibration"] == "platt")
        & (predictions["policy_kind"] == "nonselective")
    ][["patient_id", "outcome", "probability"]].rename(
        columns={"probability": "source_platt_probability"}
    )
    merged = (
        uncalibrated.merge(
            platt, on=["patient_id", "outcome"], how="inner", validate="one_to_one"
        )
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    policies = pd.read_parquet(policy_matches[0])
    source_policy = policies[
        (policies["calibration"] == "platt")
        & (policies["kind"] == "coverage")
        & np.isclose(policies["target"].astype(float), policy_target)
    ]
    if len(source_policy) != 1:
        raise ValueError(
            f"Expected one source Platt coverage policy for {target}, seed {source_seed}"
        )
    return merged, _policy_from_source_row(source_policy.iloc[0])


def run_adaptation(
    config: dict[str, Any],
    root: Path,
    seeds: list[int],
    *,
    targets: list[str] | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    adaptation_config = config["analysis"]["adaptation"]
    selected_targets = targets or list(config["data"]["cohorts"])
    namespace = int(config["project"]["random_seed_namespace"])
    epsilon = float(config["analysis"]["probability_clip"])
    ece_bins = int(config["analysis"]["ece_bins"])
    policy_target = float(adaptation_config["policy_target"])
    run_log: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for cohort_index, target in enumerate(selected_targets):
        for source_seed in seeds:
            output = (
                root
                / "results"
                / "adaptation"
                / f"adaptation__target-{target}__s{source_seed:03d}.parquet"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists() and not overwrite:
                run_log.append(
                    {"target": target, "seed": source_seed, "status": "skipped"}
                )
                continue
            started = time.perf_counter()
            records: list[dict[str, Any]] = []
            try:
                frame, source_policy = _load_primary_inputs(
                    root, target, source_seed, policy_target
                )
                for fraction_index, fraction_value in enumerate(
                    adaptation_config["fractions"]
                ):
                    fraction = float(fraction_value)
                    for draw in range(int(adaptation_config["repetitions"])):
                        sampling_seed = _sampling_seed(
                            namespace,
                            cohort_index,
                            source_seed,
                            fraction_index,
                            draw,
                        )
                        adapt_indices, evaluate_indices = _split_target(
                            frame,
                            fraction,
                            sampling_seed,
                            int(adaptation_config["max_sampling_attempts"]),
                        )
                        adapt = frame.iloc[adapt_indices]
                        evaluate = frame.iloc[evaluate_indices]
                        target_calibrator = PlattCalibrator(epsilon=epsilon).fit(
                            adapt["raw_probability"], adapt["outcome"]
                        )
                        recalibrated_adapt = target_calibrator.predict(
                            adapt["raw_probability"]
                        )
                        recalibrated_evaluate = target_calibrator.predict(
                            evaluate["raw_probability"]
                        )
                        source_evaluate = evaluate[
                            "source_platt_probability"
                        ].to_numpy()
                        outcomes = evaluate["outcome"].to_numpy()
                        source_metrics = probability_metrics(
                            outcomes, source_evaluate, ece_bins
                        )
                        recalibrated_metrics = probability_metrics(
                            outcomes, recalibrated_evaluate, ece_bins
                        )
                        target_threshold_source_probs = coverage_threshold(
                            adapt["outcome"],
                            adapt["source_platt_probability"],
                            policy_target,
                        )
                        target_threshold_recalibrated = coverage_threshold(
                            adapt["outcome"], recalibrated_adapt, policy_target
                        )
                        common = {
                            "target": target,
                            "source_seed": source_seed,
                            "fraction": fraction,
                            "draw": draw,
                            "sampling_seed": sampling_seed,
                            "labelled_n": len(adapt),
                            "evaluation_n": len(evaluate),
                            "outcomes": outcomes,
                        }
                        records.append(
                            _strategy_record(
                                **common,
                                strategy="no_target_adaptation",
                                probabilities=source_evaluate,
                                selected_policy=source_policy,
                                calibrator=None,
                                probability_metric_values=source_metrics,
                            )
                        )
                        records.append(
                            _strategy_record(
                                **common,
                                strategy="target_recalibration_only",
                                probabilities=recalibrated_evaluate,
                                selected_policy=source_policy,
                                calibrator=target_calibrator,
                                probability_metric_values=recalibrated_metrics,
                            )
                        )
                        records.append(
                            _strategy_record(
                                **common,
                                strategy="target_threshold_only",
                                probabilities=source_evaluate,
                                selected_policy=target_threshold_source_probs,
                                calibrator=None,
                                probability_metric_values=source_metrics,
                            )
                        )
                        records.append(
                            _strategy_record(
                                **common,
                                strategy="target_recalibration_and_threshold",
                                probabilities=recalibrated_evaluate,
                                selected_policy=target_threshold_recalibrated,
                                calibrator=target_calibrator,
                                probability_metric_values=recalibrated_metrics,
                            )
                        )
                pd.DataFrame(records).to_parquet(output, index=False)
                run_log.append(
                    {
                        "target": target,
                        "seed": source_seed,
                        "status": "complete",
                        "records": len(records),
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "target": target,
                        "seed": source_seed,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
    write_json(root / "results" / "logs" / "adaptation_run.json", run_log)
    write_json(root / "results" / "logs" / "adaptation_failures.json", failures)
    if failures:
        raise RuntimeError(
            f"{len(failures)} adaptation jobs failed; "
            "see results/logs/adaptation_failures.json"
        )
    return run_log

