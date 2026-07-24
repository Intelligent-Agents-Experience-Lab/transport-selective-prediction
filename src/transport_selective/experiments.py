from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .calibration import IsotonicCalibrator, PlattCalibrator
from .config import config_hash
from .data import load_analysis_data, load_feature_panels
from .metrics import metric_records, probability_metrics, selective_metrics
from .policies import (
    PolicyThreshold,
    coverage_threshold,
    evaluate_policy,
    fixed_threshold,
    risk_threshold,
)
from .preprocessing import build_secondary_model, fit_logistic_model
from .provenance import sha256_file, utc_now, write_json
from .records import ExperimentSpec


def stratified_source_split(
    source: pd.DataFrame,
    seed: int,
    config: dict[str, Any],
    split_override: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    split = split_override or config["analysis"]["split"]
    training_fraction = float(split["training"])
    calibration_fraction = float(split["calibration"])
    policy_fraction = float(split["policy"])
    total = training_fraction + calibration_fraction + policy_fraction
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0; observed {total:.6f}")
    if min(training_fraction, calibration_fraction, policy_fraction) <= 0:
        raise ValueError("Split fractions must all be positive")
    calibration_remainder_fraction = calibration_fraction / (
        calibration_fraction + policy_fraction
    )
    indices = source.index.to_numpy()
    strata = source["cohort"].astype(str) + "__" + source["disease"].astype(str)
    train_indices, remainder_indices = train_test_split(
        indices,
        train_size=training_fraction,
        random_state=seed,
        stratify=strata,
    )
    remainder = source.loc[remainder_indices]
    remainder_strata = (
        remainder["cohort"].astype(str) + "__" + remainder["disease"].astype(str)
    )
    calibration_indices, policy_indices = train_test_split(
        remainder_indices,
        train_size=calibration_remainder_fraction,
        random_state=seed,
        stratify=remainder_strata,
    )
    sets = {
        "training": np.sort(train_indices),
        "calibration": np.sort(calibration_indices),
        "policy": np.sort(policy_indices),
    }
    combined = np.concatenate(list(sets.values()))
    if len(combined) != len(np.unique(combined)) or set(combined) != set(indices):
        raise AssertionError("Source split is not disjoint and exhaustive")
    return sets


def _fit_model(
    config: dict[str, Any],
    feature_panel: list[str],
    training: pd.DataFrame,
    model_name: str,
    seed: int,
):
    if model_name == "logistic":
        return fit_logistic_model(
            config,
            feature_panel,
            training,
            training["disease"].to_numpy(),
            seed,
        )
    model = build_secondary_model(config, feature_panel, model_name, seed)
    return model.fit(training[feature_panel], training["disease"])


def _predict_model(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict_proba(frame[features])[:, 1]


def _calibration_map(
    methods: Iterable[str],
    raw_calibration_probabilities: np.ndarray,
    calibration_outcomes: np.ndarray,
    epsilon: float,
) -> dict[str, object | None]:
    calibrators: dict[str, object | None] = {}
    for method in methods:
        if method == "uncalibrated":
            calibrators[method] = None
        elif method == "platt":
            calibrators[method] = PlattCalibrator(epsilon=epsilon).fit(
                raw_calibration_probabilities, calibration_outcomes
            )
        elif method == "isotonic":
            calibrators[method] = IsotonicCalibrator(epsilon=epsilon).fit(
                raw_calibration_probabilities, calibration_outcomes
            )
        else:
            raise ValueError(f"Unsupported calibration method: {method}")
    return calibrators


def _apply_calibrator(calibrator, probabilities: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return np.asarray(probabilities)
    return calibrator.predict(probabilities)


def _policy_list(
    config: dict[str, Any], policy_outcomes, policy_probabilities
) -> list[PolicyThreshold]:
    predictions = (np.asarray(policy_probabilities) >= 0.5).astype(int)
    nonselective_risk = float(np.mean(predictions != np.asarray(policy_outcomes)))
    policies = [
        PolicyThreshold(
            kind="nonselective",
            target=None,
            threshold=0.5,
            feasible=True,
            source_coverage=1.0,
            source_risk=nonselective_risk,
        )
    ]
    for target in config["analysis"]["fixed_confidence_thresholds"]:
        policies.append(fixed_threshold(policy_outcomes, policy_probabilities, float(target)))
    for target in config["analysis"]["coverage_targets"]:
        policies.append(coverage_threshold(policy_outcomes, policy_probabilities, float(target)))
    alpha = float(config["analysis"]["risk_ucb"]["alpha"])
    for target in config["analysis"]["risk_targets"]:
        policies.append(
            risk_threshold(
                policy_outcomes,
                policy_probabilities,
                float(target),
                use_upper_bound=False,
                alpha=alpha,
            )
        )
        policies.append(
            risk_threshold(
                policy_outcomes,
                policy_probabilities,
                float(target),
                use_upper_bound=True,
                alpha=alpha,
            )
        )
    return policies


def _experiment_identifier(
    spec: ExperimentSpec, source_label: str, result_set: str
) -> str:
    return f"{result_set}__src-{source_label}__{spec.experiment_id}"


def run_single_experiment(
    *,
    config: dict[str, Any],
    root: Path,
    frame: pd.DataFrame,
    target_cohort: str,
    source_cohorts: list[str],
    seed: int,
    feature_panel_name: str,
    features: list[str],
    model_name: str,
    calibration_methods: list[str],
    result_set: str,
    split_override: dict[str, float] | None = None,
    save_model_override: bool | None = None,
    data_path_override: Path | None = None,
    subgroup_column: str | None = "sex",
    overwrite: bool = False,
) -> dict[str, Any]:
    source_label = "-".join(source_cohorts)
    stem = f"{result_set}__src-{source_label}__target-{target_cohort}__s{seed:03d}__{feature_panel_name}__{model_name}"
    predictions_path = root / "results" / "predictions" / f"{stem}.parquet"
    metrics_path = root / "results" / "metrics" / f"{stem}.parquet"
    policies_path = root / "results" / "policies" / f"{stem}.parquet"
    split_path = root / "results" / "splits" / f"{stem}.parquet"
    model_path = root / "results" / "models" / f"{stem}.joblib"
    metadata_path = root / "results" / "metadata" / f"{stem}.json"
    if predictions_path.exists() and metrics_path.exists() and not overwrite:
        return {"status": "skipped", "stem": stem}

    for path in [predictions_path, metrics_path, policies_path, split_path, model_path, metadata_path]:
        path.parent.mkdir(parents=True, exist_ok=True)

    source = frame[frame["cohort"].isin(source_cohorts)].copy()
    target = frame[frame["cohort"] == target_cohort].copy()
    if source.empty or target.empty:
        raise ValueError(f"Empty source or target for {stem}")
    if set(source["patient_id"]) & set(target["patient_id"]):
        raise AssertionError("Target patients are present in source data")

    split_indices = stratified_source_split(source, seed, config, split_override)
    training = source.loc[split_indices["training"]]
    calibration = source.loc[split_indices["calibration"]]
    policy = source.loc[split_indices["policy"]]
    split_records = []
    for role, indices in split_indices.items():
        split_records.extend(
            {"patient_id": patient_id, "cohort": cohort, "role": role}
            for patient_id, cohort in source.loc[indices, ["patient_id", "cohort"]].itertuples(index=False)
        )
    split_records.extend(
        {"patient_id": patient_id, "cohort": cohort, "role": "external_target"}
        for patient_id, cohort in target[["patient_id", "cohort"]].itertuples(index=False)
    )
    pd.DataFrame(split_records).to_parquet(split_path, index=False)

    started = time.perf_counter()
    model = _fit_model(config, features, training, model_name, seed)
    save_model = (
        bool(config["analysis"]["save_models"])
        if save_model_override is None
        else bool(save_model_override)
    )
    if save_model:
        joblib.dump(model, model_path)

    raw_calibration = _predict_model(model, calibration, features)
    raw_policy = _predict_model(model, policy, features)
    raw_target = _predict_model(model, target, features)
    epsilon = float(config["analysis"]["probability_clip"])
    calibrators = _calibration_map(
        calibration_methods,
        raw_calibration,
        calibration["disease"].to_numpy(),
        epsilon,
    )

    prediction_frames: list[pd.DataFrame] = []
    all_metrics: list[dict[str, Any]] = []
    all_policies: list[dict[str, Any]] = []
    for calibration_name, calibrator in calibrators.items():
        policy_probabilities = _apply_calibrator(calibrator, raw_policy)
        target_probabilities = _apply_calibrator(calibrator, raw_target)
        for selected_policy in _policy_list(
            config, policy["disease"].to_numpy(), policy_probabilities
        ):
            spec = ExperimentSpec(
                target_cohort=target_cohort,
                seed=seed,
                feature_panel=feature_panel_name,
                model=model_name,
                calibration=calibration_name,
                policy_kind=selected_policy.kind,
                policy_target=selected_policy.target,
            )
            experiment_id = _experiment_identifier(spec, source_label, result_set)
            evaluation = evaluate_policy(
                target["disease"].to_numpy(), target_probabilities, selected_policy
            )
            prediction_frame = pd.DataFrame(
                {
                    "experiment_id": experiment_id,
                    "result_set": result_set,
                    "source_cohorts": source_label,
                    "target_cohort": target_cohort,
                    "seed": seed,
                    "feature_panel": feature_panel_name,
                    "model": model_name,
                    "calibration": calibration_name,
                    "policy_kind": selected_policy.kind,
                    "policy_target": selected_policy.target,
                    "threshold": selected_policy.threshold,
                    "policy_feasible": selected_policy.feasible,
                    "source_coverage": selected_policy.source_coverage,
                    "source_risk": selected_policy.source_risk,
                    "source_risk_upper_bound": selected_policy.risk_upper_bound,
                    "patient_id": target["patient_id"].to_numpy(),
                    "sex": (
                        target[subgroup_column].to_numpy()
                        if subgroup_column is not None
                        and subgroup_column in target.columns
                        else np.full(len(target), np.nan, dtype=float)
                    ),
                    "outcome": target["disease"].to_numpy(),
                    "probability": target_probabilities,
                    "confidence": evaluation["confidence"],
                    "predicted_class": evaluation["predicted_class"],
                    "accepted": evaluation["accepted"],
                }
            )
            prediction_frames.append(prediction_frame)
            policy_record = {
                "experiment_id": experiment_id,
                "result_set": result_set,
                "source_cohorts": source_label,
                "target_cohort": target_cohort,
                "seed": seed,
                "feature_panel": feature_panel_name,
                "model": model_name,
                "calibration": calibration_name,
                **selected_policy.to_dict(),
                "target_coverage": evaluation["coverage"],
                "target_selective_risk": evaluation["selective_risk"],
            }
            if selected_policy.kind == "coverage" and selected_policy.target is not None:
                policy_record["coverage_gap"] = evaluation["coverage"] - selected_policy.target
                policy_record["policy_failure"] = (
                    abs(policy_record["coverage_gap"])
                    > float(config["analysis"]["coverage_failure_tolerance"])
                )
            elif selected_policy.kind.startswith("risk") and selected_policy.target is not None:
                target_risk = evaluation["selective_risk"]
                policy_record["risk_gap"] = (
                    np.nan if target_risk is None or selected_policy.source_risk is None
                    else target_risk - selected_policy.source_risk
                )
                policy_record["policy_failure"] = (
                    np.nan if target_risk is None else target_risk > selected_policy.target
                )
            else:
                policy_record["policy_failure"] = np.nan
            all_policies.append(policy_record)

            metrics = selective_metrics(
                target["disease"].to_numpy(),
                target_probabilities,
                evaluation["accepted"],
            )
            if selected_policy.kind == "nonselective":
                metrics.update(
                    probability_metrics(
                        target["disease"].to_numpy(),
                        target_probabilities,
                        int(config["analysis"]["ece_bins"]),
                    )
                )
            all_metrics.extend(
                metric_records(
                    experiment_id=experiment_id,
                    target_cohort=target_cohort,
                    seed=seed,
                    calibration=calibration_name,
                    policy_kind=selected_policy.kind,
                    policy_target=selected_policy.target,
                    subgroup="all",
                    metrics=metrics,
                    failure_reason=selected_policy.failure_reason,
                )
            )
            if (
                subgroup_column is not None
                and subgroup_column in target.columns
                and (
                    selected_policy.kind == "nonselective"
                    or (
                        selected_policy.kind == "coverage"
                        and selected_policy.target
                        == float(config["analysis"]["primary_coverage_target"])
                    )
                )
            ):
                for subgroup_value in sorted(target[subgroup_column].dropna().unique()):
                    subgroup_mask = target[subgroup_column].to_numpy() == subgroup_value
                    subgroup_y = target["disease"].to_numpy()[subgroup_mask]
                    subgroup_probs = target_probabilities[subgroup_mask]
                    subgroup_accepted = np.asarray(evaluation["accepted"])[subgroup_mask]
                    subgroup_metrics = probability_metrics(
                        subgroup_y, subgroup_probs, int(config["analysis"]["ece_bins"])
                    )
                    subgroup_metrics.update(
                        selective_metrics(subgroup_y, subgroup_probs, subgroup_accepted)
                    )
                    events = int(np.sum(subgroup_y))
                    nonevents = int(len(subgroup_y) - events)
                    stability = (
                        "unstable"
                        if events < int(config["analysis"]["subgroup"]["unstable_min_events"])
                        or nonevents < int(config["analysis"]["subgroup"]["unstable_min_nonevents"])
                        else "stable"
                    )
                    records = metric_records(
                        experiment_id=experiment_id,
                        target_cohort=target_cohort,
                        seed=seed,
                        calibration=calibration_name,
                        policy_kind=selected_policy.kind,
                        policy_target=selected_policy.target,
                        subgroup=f"{subgroup_column}={subgroup_value}",
                        metrics=subgroup_metrics,
                    )
                    for record in records:
                        record["stability"] = stability
                        record["events"] = events
                        record["nonevents"] = nonevents
                    all_metrics.extend(records)

    prediction_columns = list(prediction_frames[0].columns)
    prediction_output = pd.concat(
        [frame.dropna(axis=1, how="all") for frame in prediction_frames],
        ignore_index=True,
    )
    for column in prediction_columns:
        if column not in prediction_output:
            prediction_output[column] = np.nan
    prediction_output[prediction_columns].to_parquet(predictions_path, index=False)
    pd.DataFrame(all_metrics).to_parquet(metrics_path, index=False)
    pd.DataFrame(all_policies).to_parquet(policies_path, index=False)
    data_path = data_path_override or (
        root / config["data"]["processed_directory"] / "heart_disease.parquet"
    )
    metadata = {
        "status": "complete",
        "stem": stem,
        "created_utc": utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "config_sha256": config_hash(config),
        "data_sha256": sha256_file(data_path),
        "target_cohort": target_cohort,
        "source_cohorts": source_cohorts,
        "seed": seed,
        "features": features,
        "model": model_name,
        "calibration_methods": calibration_methods,
        "best_parameters": getattr(model, "best_params_", None),
        "split": split_override or config["analysis"]["split"],
        "saved_model": save_model,
    }
    write_json(metadata_path, metadata)
    return metadata


def run_experiments(
    *,
    config: dict[str, Any],
    root: Path,
    seeds: list[int],
    targets: list[str] | None = None,
    feature_panel_name: str = "core",
    model_name: str = "logistic",
    calibration_methods: list[str] | None = None,
    result_set: str = "primary",
    directed: bool = False,
    split_override: dict[str, float] | None = None,
    save_model_override: bool | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    frame = load_analysis_data(config, root)
    panels = load_feature_panels(config, root)
    features = panels[feature_panel_name]
    cohorts = list(config["data"]["cohorts"])
    selected_targets = targets or cohorts
    calibrations = calibration_methods or list(config["analysis"]["calibration_methods"])
    outcomes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for target in selected_targets:
        source_sets = (
            [[source] for source in cohorts if source != target]
            if directed else [[cohort for cohort in cohorts if cohort != target]]
        )
        for source_cohorts in source_sets:
            for seed in seeds:
                try:
                    outcomes.append(
                        run_single_experiment(
                            config=config,
                            root=root,
                            frame=frame,
                            target_cohort=target,
                            source_cohorts=source_cohorts,
                            seed=seed,
                            feature_panel_name=feature_panel_name,
                            features=features,
                            model_name=model_name,
                            calibration_methods=calibrations,
                            result_set=result_set,
                            split_override=split_override,
                            save_model_override=save_model_override,
                            overwrite=overwrite,
                        )
                    )
                except Exception as error:
                    failures.append(
                        {
                            "target_cohort": target,
                            "source_cohorts": source_cohorts,
                            "seed": seed,
                            "feature_panel": feature_panel_name,
                            "model": model_name,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
    failure_path = root / "results" / "logs" / f"{result_set}_failures.json"
    write_json(failure_path, failures)
    if failures:
        raise RuntimeError(
            f"{len(failures)} experiments failed; see {failure_path.relative_to(root)}"
        )
    return outcomes

