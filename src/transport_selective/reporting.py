from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import config_hash
from .metrics import calibration_curve_frame
from .provenance import sha256_file, utc_now, write_json


METRIC_DIRECTION = {
    "auroc": "AUROC (higher better)",
    "auprc": "AUPRC (higher better)",
    "accuracy": "Accuracy (higher better)",
    "sensitivity": "Sensitivity (higher better)",
    "specificity": "Specificity (higher better)",
    "ppv": "PPV (higher better)",
    "npv": "NPV (higher better)",
    "brier": "Brier score (lower better)",
    "log_loss": "Log loss (lower better)",
    "calibration_intercept": "Calibration intercept (closer to 0 better)",
    "calibration_slope": "Calibration slope (closer to 1 better)",
    "ece_quantile_10": "Quantile ECE (lower better)",
    "aurc": "AURC (lower better)",
    "coverage": "Coverage",
    "selective_risk": "Selective risk (lower better)",
    "accepted_false_negative_rate": "Accepted-case FNR (lower better)",
    "error_detection_recall": "Error-detection recall (higher better)",
}


def _read_fragments(directory: Path, pattern: str) -> pd.DataFrame:
    files = sorted(directory.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)


def _safe_to_latex(
    frame: pd.DataFrame, path: Path, caption: str, label: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    display = frame.copy()
    if "metric" in display:
        display["metric"] = display["metric"].map(
            lambda value: METRIC_DIRECTION.get(str(value), str(value))
        )
    for column in display.select_dtypes(include=["float"]).columns:
        display[column] = display[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.3f}"
        )
    text = display.to_latex(
        index=False,
        escape=True,
        caption=caption,
        label=label,
        position="htbp",
    )
    path.write_text(text, encoding="utf-8")


def _validate_primary(config: dict[str, Any], root: Path) -> dict[str, Any]:
    expected_seeds = list(
        range(
            int(config["analysis"]["seeds"]["start"]),
            int(config["analysis"]["seeds"]["stop"]),
        )
    )
    expected_targets = list(config["data"]["cohorts"])
    expected_jobs = len(expected_targets) * len(expected_seeds)
    directories = {
        kind: root / "results" / kind
        for kind in ("predictions", "metrics", "policies", "splits", "metadata")
    }
    files = {
        kind: sorted(directory.glob("primary__*." + ("json" if kind == "metadata" else "parquet")))
        for kind, directory in directories.items()
    }
    expected_matrix = {(target, seed) for target in expected_targets for seed in expected_seeds}
    observed_matrix: set[tuple[str, int]] = set()
    config_sha = config_hash(config)
    data_sha = sha256_file(
        root / config["data"]["processed_directory"] / "heart_disease.parquet"
    )
    metadata_ok = True
    split_ok = True
    prediction_ok = True
    problems: list[str] = []
    metadata_by_stem: dict[str, dict[str, Any]] = {}
    for path in files["metadata"]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        metadata_by_stem[path.stem] = payload
        key = (str(payload.get("target_cohort")), int(payload.get("seed", -1)))
        observed_matrix.add(key)
        if (
            payload.get("status") != "complete"
            or payload.get("config_sha256") != config_sha
            or payload.get("data_sha256") != data_sha
        ):
            metadata_ok = False
            problems.append(f"metadata mismatch: {path.name}")
    if observed_matrix != expected_matrix:
        metadata_ok = False
        missing = sorted(expected_matrix - observed_matrix)
        extra = sorted(observed_matrix - expected_matrix)
        problems.append(f"job matrix mismatch; missing={missing[:5]}, extra={extra[:5]}")

    for path in files["splits"]:
        metadata = metadata_by_stem.get(path.stem)
        if metadata is None:
            split_ok = False
            problems.append(f"split without metadata: {path.name}")
            continue
        frame = pd.read_parquet(path)
        if frame["patient_id"].duplicated().any():
            split_ok = False
            problems.append(f"non-disjoint patient roles: {path.name}")
        target = str(metadata["target_cohort"])
        external = frame[frame["role"] == "external_target"]
        source = frame[frame["role"] != "external_target"]
        if (
            set(external["cohort"]) != {target}
            or target in set(source["cohort"])
            or set(source["role"]) != {"training", "calibration", "policy"}
        ):
            split_ok = False
            problems.append(f"target leakage or incomplete roles: {path.name}")

    for path in files["predictions"]:
        metadata = metadata_by_stem.get(path.stem)
        if metadata is None:
            prediction_ok = False
            problems.append(f"predictions without metadata: {path.name}")
            continue
        frame = pd.read_parquet(path)
        if (
            set(frame["target_cohort"]) != {metadata["target_cohort"]}
            or set(frame["seed"]) != {metadata["seed"]}
            or frame["experiment_id"].nunique() != 26
            or frame.duplicated(["experiment_id", "patient_id"]).any()
        ):
            prediction_ok = False
            problems.append(f"incomplete prediction fragment: {path.name}")

    failures_path = root / "results" / "logs" / "primary_failures.json"
    failures = (
        json.loads(failures_path.read_text(encoding="utf-8"))
        if failures_path.exists()
        else [{"error": "failure log missing"}]
    )
    count_ok = all(len(paths) == expected_jobs for paths in files.values())
    if not count_ok:
        problems.append(
            "artifact counts: "
            + ", ".join(f"{kind}={len(paths)}" for kind, paths in files.items())
        )
    report = {
        "validated_utc": utc_now(),
        "expected_jobs": expected_jobs,
        "artifact_counts": {kind: len(paths) for kind, paths in files.items()},
        "observed_target_seed_jobs": len(observed_matrix),
        "configuration_hash_consistent": metadata_ok,
        "data_hash_consistent": metadata_ok,
        "split_disjointness_and_target_exclusion": split_ok,
        "prediction_fragment_completeness": prediction_ok,
        "logged_failures": len(failures),
        "problems": problems,
        "passed": bool(
            count_ok
            and metadata_ok
            and split_ok
            and prediction_ok
            and not failures
        ),
    }
    write_json(root / "results" / "logs" / "primary_validation.json", report)
    if not report["passed"]:
        raise RuntimeError(
            "Primary validation failed; see results/logs/primary_validation.json"
        )
    return report


def _aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "target_cohort",
        "calibration",
        "policy_kind",
        "policy_target",
        "subgroup",
        "metric",
    ]
    return (
        metrics.groupby(keys, dropna=False)["estimate"]
        .agg(mean="mean", sd="std", median="median", n_seeds="count")
        .reset_index()
    )


def _nanmean_rows(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    return float(np.sum(values[finite]) / np.sum(finite)) if np.any(finite) else np.nan


def _aurc_matrix(outcomes: np.ndarray, probabilities: np.ndarray) -> float:
    confidences = np.maximum(probabilities, 1 - probabilities)
    order = np.argsort(-confidences, axis=1, kind="stable")
    errors = (probabilities >= 0.5) != outcomes
    ordered_errors = np.take_along_axis(errors, order, axis=1)
    ranks = np.arange(1, probabilities.shape[1] + 1, dtype=float)
    per_seed = np.mean(np.cumsum(ordered_errors, axis=1) / ranks, axis=1)
    return float(np.mean(per_seed))


def _bootstrap_primary(
    predictions: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    repetitions = int(config["analysis"]["bootstrap"]["repetitions"])
    namespace = int(config["project"]["random_seed_namespace"])
    primary_coverage = float(config["analysis"]["primary_coverage_target"])
    settings = [
        ("uncalibrated_nonselective", "uncalibrated", "nonselective", None),
        ("platt_nonselective", "platt", "nonselective", None),
        ("platt_coverage_80", "platt", "coverage", primary_coverage),
    ]
    selected = predictions[
        (
            (predictions["policy_kind"] == "nonselective")
            & predictions["calibration"].isin(["uncalibrated", "platt"])
        )
        | (
            (predictions["policy_kind"] == "coverage")
            & (predictions["calibration"] == "platt")
            & np.isclose(
                pd.to_numeric(predictions["policy_target"], errors="coerce"),
                primary_coverage,
            )
        )
    ].copy()
    replicate_store: dict[tuple[str, str, str], np.ndarray] = {}
    setting_meta = {
        setting: (calibration, policy, target)
        for setting, calibration, policy, target in settings
    }
    targets = sorted(selected["target_cohort"].unique())

    for cohort_index, target in enumerate(targets):
        target_frame = selected[selected["target_cohort"] == target]
        patients = sorted(target_frame["patient_id"].unique())
        seeds = sorted(target_frame["seed"].unique())
        patient_index = {patient: index for index, patient in enumerate(patients)}
        seed_index = {seed: index for index, seed in enumerate(seeds)}
        outcomes = (
            target_frame[["patient_id", "outcome"]]
            .drop_duplicates()
            .set_index("patient_id")
            .loc[patients, "outcome"]
            .to_numpy(dtype=int)
        )
        shape = (len(seeds), len(patients))
        matrices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for setting, calibration, policy, policy_target in settings:
            subset = target_frame[
                (target_frame["calibration"] == calibration)
                & (target_frame["policy_kind"] == policy)
            ]
            if policy_target is not None:
                subset = subset[
                    np.isclose(
                        pd.to_numeric(subset["policy_target"], errors="coerce"),
                        policy_target,
                    )
                ]
            probabilities = np.full(shape, np.nan)
            accepted = np.zeros(shape, dtype=bool)
            for row in subset.itertuples(index=False):
                i, j = seed_index[row.seed], patient_index[row.patient_id]
                probabilities[i, j] = row.probability
                accepted[i, j] = bool(row.accepted)
            if np.isnan(probabilities).any():
                raise ValueError(f"Incomplete matrix for {target}, {setting}")
            matrices[setting] = probabilities, accepted

        metrics = (
            "coverage",
            "selective_risk",
            "brier",
            "aurc",
            "accepted_false_negative_rate",
            "error_detection_recall",
            "coverage_gap",
            "coverage_policy_failure_rate",
        )
        values = {
            (setting, metric): np.full(repetitions, np.nan)
            for setting, _, _, _ in settings
            for metric in metrics
        }
        rng = np.random.default_rng(np.random.SeedSequence([namespace, cohort_index]))
        negative = np.flatnonzero(outcomes == 0)
        positive = np.flatnonzero(outcomes == 1)
        for replicate in range(repetitions):
            sampled_seeds = rng.integers(0, len(seeds), len(seeds))
            sampled_patients = np.concatenate(
                [
                    rng.choice(negative, size=len(negative), replace=True),
                    rng.choice(positive, size=len(positive), replace=True),
                ]
            )
            rng.shuffle(sampled_patients)
            y = outcomes[sampled_patients][None, :]
            for setting, _, policy, policy_target in settings:
                probability_matrix, accepted_matrix = matrices[setting]
                probabilities = probability_matrix[np.ix_(sampled_seeds, sampled_patients)]
                accepted = accepted_matrix[np.ix_(sampled_seeds, sampled_patients)]
                predicted = probabilities >= 0.5
                values[(setting, "coverage")][replicate] = float(np.mean(accepted))
                accepted_counts = accepted.sum(axis=1)
                accepted_errors = ((predicted != y) & accepted).sum(axis=1)
                per_seed_risk = np.divide(
                    accepted_errors,
                    accepted_counts,
                    out=np.full(len(accepted_counts), np.nan),
                    where=accepted_counts > 0,
                )
                values[(setting, "selective_risk")][replicate] = _nanmean_rows(
                    per_seed_risk
                )
                values[(setting, "brier")][replicate] = float(
                    np.mean((probabilities - y) ** 2)
                )
                values[(setting, "aurc")][replicate] = _aurc_matrix(y, probabilities)
                accepted_positives = (accepted & (y == 1)).sum(axis=1)
                accepted_false_negatives = (
                    accepted & (y == 1) & ~predicted
                ).sum(axis=1)
                per_seed_fnr = np.divide(
                    accepted_false_negatives,
                    accepted_positives,
                    out=np.full(len(accepted_positives), np.nan),
                    where=accepted_positives > 0,
                )
                values[(setting, "accepted_false_negative_rate")][
                    replicate
                ] = _nanmean_rows(per_seed_fnr)
                all_errors = (predicted != y).sum(axis=1)
                deferred_errors = ((predicted != y) & ~accepted).sum(axis=1)
                per_seed_recall = np.divide(
                    deferred_errors,
                    all_errors,
                    out=np.full(len(all_errors), np.nan),
                    where=all_errors > 0,
                )
                values[(setting, "error_detection_recall")][
                    replicate
                ] = _nanmean_rows(per_seed_recall)
                if policy == "coverage" and policy_target is not None:
                    per_seed_coverage = accepted.mean(axis=1)
                    values[(setting, "coverage_gap")][replicate] = float(
                        np.mean(per_seed_coverage - policy_target)
                    )
                    values[(setting, "coverage_policy_failure_rate")][
                        replicate
                    ] = float(
                        np.mean(
                            np.abs(per_seed_coverage - policy_target)
                            > float(config["analysis"]["coverage_failure_tolerance"])
                        )
                    )
        for (setting, metric), estimates in values.items():
            if np.isfinite(estimates).any():
                replicate_store[(target, setting, metric)] = estimates

        differences = {
            "platt_minus_uncalibrated_brier": (
                values[("platt_nonselective", "brier")]
                - values[("uncalibrated_nonselective", "brier")]
            ),
            "platt_minus_uncalibrated_aurc": (
                values[("platt_nonselective", "aurc")]
                - values[("uncalibrated_nonselective", "aurc")]
            ),
            "coverage_minus_nonselective_risk": (
                values[("platt_coverage_80", "selective_risk")]
                - values[("platt_nonselective", "selective_risk")]
            ),
        }
        for comparison, estimates in differences.items():
            replicate_store[(target, "paired_difference", comparison)] = estimates

    for setting, _, _, _ in settings:
        setting_metrics = sorted(
            {
                metric
                for target, stored_setting, metric in replicate_store
                if target in targets and stored_setting == setting
            }
        )
        for metric in setting_metrics:
            cohort_arrays = [
                replicate_store[(target, setting, metric)]
                for target in targets
                if (target, setting, metric) in replicate_store
            ]
            if len(cohort_arrays) == len(targets):
                replicate_store[("macro_equal", setting, metric)] = np.mean(
                    np.vstack(cohort_arrays), axis=0
                )
    comparisons = sorted(
        {
            metric
            for target, setting, metric in replicate_store
            if target in targets and setting == "paired_difference"
        }
    )
    for comparison in comparisons:
        replicate_store[("macro_equal", "paired_difference", comparison)] = np.mean(
            np.vstack(
                [
                    replicate_store[(target, "paired_difference", comparison)]
                    for target in targets
                ]
            ),
            axis=0,
        )

    records: list[dict[str, Any]] = []
    for (target, setting, metric), estimates in sorted(replicate_store.items()):
        if setting == "paired_difference":
            calibration, policy, policy_target = "paired_difference", "paired_difference", None
        else:
            calibration, policy, policy_target = setting_meta[setting]
        records.append(
            {
                "target_cohort": target,
                "setting": setting,
                "calibration": calibration,
                "policy_kind": policy,
                "policy_target": policy_target,
                "metric": metric,
                "estimate": float(np.nanmean(estimates)),
                "ci_lower": float(np.nanquantile(estimates, 0.025)),
                "ci_upper": float(np.nanquantile(estimates, 0.975)),
                "bootstrap_repetitions": repetitions,
                "paired_draws_across_methods": True,
                "cohort_weighting": (
                    "equal cohort weight" if target == "macro_equal" else "target-specific"
                ),
            }
        )
    return pd.DataFrame(records)


def _make_figures(
    root: Path,
    config: dict[str, Any],
    predictions: pd.DataFrame,
    policies: pd.DataFrame,
    adaptation: pd.DataFrame,
) -> None:
    figure_dir = root / config["reporting"]["figures_directory"]
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    missingness = pd.read_csv(
        root / config["data"]["processed_directory"] / "missingness.csv"
    )
    matrix = missingness.pivot(
        index="predictor", columns="cohort", values="missing_fraction"
    )
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="mako_r", vmin=0, vmax=1, ax=axis)
    axis.set_title("Predictor missingness by historical cohort")
    axis.set_xlabel("Cohort")
    axis.set_ylabel("Predictor")
    figure.tight_layout()
    figure.savefig(figure_dir / "cohort_missingness.pdf", bbox_inches="tight")
    figure.savefig(figure_dir / "cohort_missingness.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    baseline = predictions[predictions["policy_kind"] == "nonselective"].copy()
    patient_mean = (
        baseline.groupby(
            ["target_cohort", "calibration", "patient_id", "outcome"], as_index=False
        )["probability"]
        .mean()
    )
    curves = []
    for keys, group in patient_mean.groupby(["target_cohort", "calibration"]):
        curve = calibration_curve_frame(
            group["outcome"],
            group["probability"],
            bins=int(config["analysis"]["ece_bins"]),
        )
        curve["target_cohort"], curve["calibration"] = keys
        curves.append(curve)
    if curves:
        curve_frame = pd.concat(curves, ignore_index=True)
        grid = sns.FacetGrid(
            curve_frame,
            col="target_cohort",
            hue="calibration",
            col_wrap=2,
            height=3.0,
            sharex=True,
            sharey=True,
        )
        grid.map_dataframe(
            sns.lineplot, x="mean_probability", y="observed_fraction", marker="o"
        )
        for axis in grid.axes.flat:
            axis.plot([0, 1], [0, 1], "--", color="0.4", linewidth=1)
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
        grid.set_axis_labels("Mean predicted probability", "Observed disease fraction")
        grid.set_titles("Target cohort: {col_name}")
        grid.add_legend(
            title="Calibration",
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=2,
            frameon=False,
        )
        grid.figure.tight_layout(rect=(0, 0.08, 1, 1))
        grid.figure.savefig(figure_dir / "external_calibration.pdf", bbox_inches="tight")
        grid.figure.savefig(
            figure_dir / "external_calibration.png", dpi=300, bbox_inches="tight"
        )
        plt.close(grid.figure)

    risk_curve_records = []
    for keys, group in patient_mean.groupby(["target_cohort", "calibration"]):
        probabilities = group["probability"].to_numpy()
        outcomes = group["outcome"].to_numpy()
        confidence = np.maximum(probabilities, 1 - probabilities)
        order = np.argsort(-confidence, kind="stable")
        errors = ((probabilities >= 0.5).astype(int) != outcomes)[order].astype(float)
        for count in range(1, len(group) + 1):
            risk_curve_records.append(
                {
                    "target_cohort": keys[0],
                    "calibration": keys[1],
                    "coverage": count / len(group),
                    "selective_risk": float(np.mean(errors[:count])),
                }
            )
    if risk_curve_records:
        curve_frame = pd.DataFrame(risk_curve_records)
        grid = sns.FacetGrid(
            curve_frame,
            col="target_cohort",
            hue="calibration",
            col_wrap=2,
            height=3.0,
            sharex=True,
            sharey=False,
        )
        grid.map_dataframe(sns.lineplot, x="coverage", y="selective_risk")
        grid.set_axis_labels("Coverage", "Selective risk")
        grid.set_titles("Target cohort: {col_name}")
        grid.add_legend(
            title="Calibration",
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=2,
            frameon=False,
        )
        grid.figure.tight_layout(rect=(0, 0.08, 1, 1))
        grid.figure.savefig(figure_dir / "risk_coverage.pdf", bbox_inches="tight")
        grid.figure.savefig(
            figure_dir / "risk_coverage.png", dpi=300, bbox_inches="tight"
        )
        plt.close(grid.figure)

    coverage = policies[
        (policies["kind"] == "coverage") & (policies["calibration"] == "platt")
    ].copy()
    if not coverage.empty:
        coverage_plot = (
            coverage.groupby(["target_cohort", "target"], as_index=False)[
                "target_coverage"
            ]
            .mean()
        )
        figure, axis = plt.subplots(figsize=(7.2, 4.3))
        sns.scatterplot(
            coverage_plot,
            x="target",
            y="target_coverage",
            hue="target_cohort",
            s=70,
            ax=axis,
        )
        axis.plot([0.65, 0.95], [0.65, 0.95], "--", color="0.4")
        axis.set(xlabel="Intended source coverage", ylabel="Achieved target coverage")
        figure.tight_layout()
        figure.savefig(figure_dir / "policy_transport.pdf", bbox_inches="tight")
        figure.savefig(
            figure_dir / "policy_transport.png", dpi=300, bbox_inches="tight"
        )
        plt.close(figure)

    if not adaptation.empty:
        adaptation_plot = (
            adaptation.groupby(
                ["target_cohort", "labelled_n", "strategy"], as_index=False
            )["selective_risk"]
            .mean()
        )
        strategy_labels = {
            "no_target_adaptation": "none",
            "target_recalibration_only": "recalibration only",
            "target_threshold_only": "threshold only",
            "target_recalibration_and_threshold": "recalibration + threshold",
        }
        adaptation_plot["strategy"] = adaptation_plot["strategy"].replace(
            strategy_labels
        )
        grid = sns.FacetGrid(
            adaptation_plot,
            col="target_cohort",
            hue="strategy",
            col_wrap=2,
            height=3.15,
            aspect=1.12,
            sharey=False,
        )
        grid.map_dataframe(
            sns.lineplot, x="labelled_n", y="selective_risk", marker="o"
        )
        grid.set_axis_labels("Labelled target observations", "Evaluation selective risk")
        grid.add_legend(
            title="strategy",
            loc="lower center",
            bbox_to_anchor=(0.5, -0.03),
            ncol=2,
            frameon=False,
        )
        grid.figure.subplots_adjust(bottom=0.20, top=0.92, hspace=0.34, wspace=0.22)
        grid.figure.savefig(figure_dir / "target_adaptation.pdf", bbox_inches="tight")
        grid.figure.savefig(
            figure_dir / "target_adaptation.png", dpi=300, bbox_inches="tight"
        )
        plt.close(grid.figure)

    figure, axis = plt.subplots(figsize=(12.8, 7.2))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    def box(
        xy: tuple[float, float],
        text: str,
        width: float = 0.17,
        height: float = 0.105,
        facecolor: str = "#eff6ff",
        edgecolor: str = "#2563eb",
        fontsize: int = 8,
        weight: str = "normal",
    ) -> None:
        axis.text(
            xy[0],
            xy[1],
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            linespacing=1.18,
            bbox=dict(
                boxstyle="round,pad=0.38,rounding_size=0.08",
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=1.4,
            ),
        )

    def arrow(
        start: tuple[float, float],
        end: tuple[float, float],
        color: str = "#334155",
        style: str = "->",
        rad: float = 0.0,
    ) -> None:
        axis.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(
                arrowstyle=style,
                color=color,
                linewidth=1.25,
                shrinkA=7,
                shrinkB=7,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )

    axis.text(
        0.5,
        0.955,
        "Leakage-safe calibrated selective-prediction transportability study",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )
    axis.text(
        0.5,
        0.913,
        "Core UCI Heart Disease panel: four historical cohorts; each run holds out one cohort as the untouched external target",
        ha="center",
        va="center",
        fontsize=9,
        color="#334155",
    )

    box((0.11, 0.80), "Cleveland\nHungary\nSwitzerland\nVA Long Beach", 0.19, 0.14, "#ecfeff", "#0891b2", 8, "bold")
    box((0.34, 0.80), "Leave-one-cohort-out\ntransport loop\n4 targets x 100 seeds", 0.20, 0.13, "#f0fdf4", "#16a34a", 8, "bold")
    box((0.58, 0.80), "Pooled source data\n3 cohorts only\nstratified by cohort x outcome", 0.22, 0.13, "#f0fdf4", "#16a34a", 8)
    box((0.83, 0.80), "Frozen external target\nnever used for training,\ncalibration, tuning, or\nzero-shot policy selection", 0.24, 0.15, "#fff7ed", "#ea580c", 8, "bold")
    arrow((0.20, 0.80), (0.25, 0.80))
    arrow((0.44, 0.80), (0.47, 0.80))
    arrow((0.69, 0.80), (0.72, 0.80))

    axis.text(0.50, 0.685, "Source-only model development", ha="center", fontsize=10, fontweight="bold", color="#1e293b")
    box((0.16, 0.60), "Training split\n60%\nfit preprocessing\nand L2 logistic model\n5-fold CV for C", 0.19, 0.15, "#dbeafe", "#1d4ed8", 8)
    box((0.39, 0.60), "Calibration split\n20%\nfit Platt scaling\nraw vs calibrated\nprobabilities", 0.19, 0.15, "#ede9fe", "#7c3aed", 8)
    box((0.62, 0.60), "Policy split\n20%\nselect thresholds\ncoverage: 70/80/90%\nrisk: 5/10/15%", 0.21, 0.15, "#fef3c7", "#d97706", 8)
    box((0.85, 0.60), "Locked pipeline\nmodel + calibrator\n+ abstention policy\ncarried to target once", 0.20, 0.15, "#fee2e2", "#dc2626", 8, "bold")
    arrow((0.25, 0.60), (0.30, 0.60))
    arrow((0.48, 0.60), (0.52, 0.60))
    arrow((0.72, 0.60), (0.76, 0.60))
    arrow((0.83, 0.73), (0.85, 0.68), "#ea580c", rad=-0.15)

    axis.text(0.50, 0.455, "Locked evaluation and prespecified extensions", ha="center", fontsize=10, fontweight="bold", color="#1e293b")
    box((0.18, 0.37), "Zero-shot external\nevaluation\nAUROC, AUPRC, Brier,\nlog loss, ECE, AURC", 0.22, 0.15, "#f8fafc", "#475569", 8)
    box((0.43, 0.37), "Selective prediction\ncoverage, risk,\nfalse-negative risk,\npolicy-failure rates", 0.22, 0.15, "#f8fafc", "#475569", 8)
    box((0.68, 0.37), "Paired uncertainty\n2,000 stratified\nbootstrap draws\nequal-cohort macro mean", 0.22, 0.15, "#f8fafc", "#475569", 8)
    box((0.89, 0.37), "Patient-level records\npreserved before\naggregation for tables,\nfigures, and checksums", 0.19, 0.15, "#f8fafc", "#475569", 8)
    arrow((0.85, 0.53), (0.18, 0.45), "#dc2626", rad=0.13)
    arrow((0.29, 0.37), (0.32, 0.37))
    arrow((0.54, 0.37), (0.57, 0.37))
    arrow((0.79, 0.37), (0.81, 0.37))

    box((0.20, 0.16), "Simulated target adaptation\n10%, 20%, 40% labelled target data\nrefit calibrator, threshold, or both\nevaluate on held-out target remainder", 0.28, 0.16, "#ecfdf5", "#059669", 8)
    box((0.52, 0.16), "Post-lock robustness\nextended panel, isotonic calibration,\ndirected transfers, random forest,\ngradient boosting, split sensitivity", 0.30, 0.16, "#fdf2f8", "#db2777", 8)
    box((0.83, 0.16), "Secondary disease domain\nUCI Breast Cancer Wisconsin (Original)\nfour temporal blocks; same zero-shot\npolicy-transport questions", 0.28, 0.16, "#eef2ff", "#4f46e5", 8)
    arrow((0.18, 0.29), (0.20, 0.24), "#059669")
    arrow((0.50, 0.29), (0.52, 0.24), "#db2777")
    arrow((0.71, 0.29), (0.83, 0.24), "#4f46e5", rad=-0.15)

    axis.text(
        0.5,
        0.035,
        "All preprocessing, tuning, calibration, and zero-shot policy selection are fitted only on source partitions; target outcomes enter only locked evaluation or the labelled adaptation simulation.",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#475569",
    )

    figure.tight_layout()
    figure.savefig(figure_dir / "study_workflow.pdf", bbox_inches="tight")
    figure.savefig(figure_dir / "study_workflow.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def _claim_evidence(root: Path, ledger: pd.DataFrame) -> pd.DataFrame:
    records = []
    for row in ledger.itertuples(index=False):
        artifact = root / row.required_artifact
        records.append(
            {
                "claim_id": row.rq_id,
                "manuscript_location": "Introduction/Results/Discussion",
                "claim_text": row.planned_claim,
                "supporting_table_figure_or_query": row.required_artifact,
                "status": (
                    "supported_artifact_present"
                    if artifact.exists()
                    else "requires_evidence"
                ),
            }
        )
    return pd.DataFrame(records)


def _write_extension_summaries(root: Path, tables_dir: Path) -> None:
    extension_metrics = _read_fragments(
        root / "results" / "metrics", "extension_feature_panel__*.parquet"
    )
    if extension_metrics.empty:
        return
    primary = _read_fragments(root / "results" / "metrics", "primary__*.parquet")
    combined = pd.concat([primary, extension_metrics], ignore_index=True)
    comparison = combined[
        (combined["policy_kind"] == "nonselective")
        & (combined["subgroup"] == "all")
        & combined["metric"].isin(["auroc", "brier", "aurc"])
    ].copy()
    comparison["feature_panel"] = np.where(
        comparison["experiment_id"].str.startswith("extension_feature_panel"),
        "extended",
        "core",
    )
    summary = (
        comparison.groupby(
            ["target_cohort", "feature_panel", "calibration", "metric"],
            as_index=False,
        )["estimate"]
        .agg(mean="mean", sd="std", n_seeds="count")
    )
    summary.to_csv(tables_dir / "feature_panel_sensitivity.csv", index=False)
    _safe_to_latex(
        summary,
        tables_dir / "feature_panel_sensitivity.tex",
        "Five-seed sensitivity to the extended 13-predictor panel.",
        "tab:feature-panel",
    )


def summarize_results(config: dict[str, Any], root: Path) -> dict[str, Any]:
    validation = _validate_primary(config, root)
    predictions = _read_fragments(
        root / "results" / "predictions", "primary__*.parquet"
    )
    metrics = _read_fragments(root / "results" / "metrics", "primary__*.parquet")
    policies = _read_fragments(root / "results" / "policies", "primary__*.parquet")
    if predictions.empty or metrics.empty or policies.empty:
        raise FileNotFoundError(
            "Primary result fragments are incomplete; run `run-primary` first"
        )
    adaptation = _read_fragments(
        root / "results" / "adaptation", "adaptation__*.parquet"
    )
    tables_dir = root / config["reporting"]["tables_directory"]
    tables_dir.mkdir(parents=True, exist_ok=True)

    cohort_summary = pd.read_csv(
        root / config["data"]["processed_directory"] / "cohort_summary.csv"
    )
    cohort_summary.to_csv(tables_dir / "cohort_characteristics.csv", index=False)
    _safe_to_latex(
        cohort_summary,
        tables_dir / "cohort_characteristics.tex",
        "Cohort sample size, disease prevalence, and recorded sex.",
        "tab:cohorts",
    )

    aggregated = _aggregate_metrics(metrics)
    model_performance = aggregated[
        (aggregated["policy_kind"] == "nonselective")
        & (aggregated["subgroup"] == "all")
    ]
    model_performance.to_csv(tables_dir / "model_performance.csv", index=False)
    calibration_comparison = model_performance[
        model_performance["metric"].isin(
            [
                "brier",
                "log_loss",
                "calibration_intercept",
                "calibration_slope",
                "ece_quantile_10",
            ]
        )
    ]
    calibration_comparison.to_csv(
        tables_dir / "calibration_comparison.csv", index=False
    )
    policies["source_infeasible"] = ~policies["feasible"].fillna(False)
    policies["zero_target_coverage"] = policies["target_coverage"].fillna(0).eq(0)
    policy_transport = (
        policies.groupby(
            ["target_cohort", "calibration", "kind", "target"], dropna=False
        )
        .agg(
            source_coverage_mean=("source_coverage", "mean"),
            source_risk_mean=("source_risk", "mean"),
            target_coverage_mean=("target_coverage", "mean"),
            target_risk_mean=("target_selective_risk", "mean"),
            policy_failure_rate=("policy_failure", "mean"),
            source_infeasible_rate=("source_infeasible", "mean"),
            zero_target_coverage_rate=("zero_target_coverage", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    policy_transport.to_csv(tables_dir / "policy_transport.csv", index=False)
    subgroup = aggregated[aggregated["subgroup"] != "all"]
    subgroup.to_csv(tables_dir / "subgroup_audit.csv", index=False)

    if not adaptation.empty:
        adaptation_summary = (
            adaptation.groupby(
                ["target_cohort", "adaptation_fraction", "labelled_n", "strategy"],
                dropna=False,
            )
            .agg(
                selective_risk_mean=("selective_risk", "mean"),
                selective_risk_lower=(
                    "selective_risk",
                    lambda values: values.quantile(0.025),
                ),
                selective_risk_upper=(
                    "selective_risk",
                    lambda values: values.quantile(0.975),
                ),
                coverage_mean=("coverage", "mean"),
                brier_mean=("brier", "mean"),
                n_draws=("draw", "count"),
            )
            .reset_index()
        )
    else:
        adaptation_summary = pd.DataFrame()
    adaptation_summary.to_csv(tables_dir / "target_adaptation.csv", index=False)

    bootstrap = _bootstrap_primary(predictions, config)
    bootstrap.to_csv(tables_dir / "primary_bootstrap_intervals.csv", index=False)

    _safe_to_latex(
        model_performance[
            model_performance["metric"].isin(
                ["auroc", "brier", "calibration_slope", "aurc"]
            )
        ],
        tables_dir / "model_performance.tex",
        "External discrimination, calibration, and selective-ranking performance; "
        "values are means and standard deviations across 100 source splits.",
        "tab:model-performance",
    )
    _safe_to_latex(
        policy_transport[
            policy_transport["kind"].isin(["coverage", "risk_empirical", "risk_ucb"])
        ],
        tables_dir / "policy_transport.tex",
        "Transport of source-selected coverage and risk policies; lower failure and "
        "infeasibility rates are better.",
        "tab:policy-transport",
    )
    if not adaptation_summary.empty:
        _safe_to_latex(
            adaptation_summary,
            tables_dir / "target_adaptation.tex",
            "Simulated labelled target-cohort adaptation.",
            "tab:target-adaptation",
        )

    _write_extension_summaries(root, tables_dir)
    _make_figures(root, config, predictions, policies, adaptation)

    ledger = pd.read_csv(root / "config" / "protocol_ledger.csv")
    claim_evidence = _claim_evidence(root, ledger)
    claim_evidence.to_csv(root / "manuscript" / "claim_evidence.csv", index=False)
    claim_evidence.to_csv(tables_dir / "claim_evidence.csv", index=False)

    figure_dir = root / config["reporting"]["figures_directory"]
    artifact_files = sorted(
        list(tables_dir.glob("*")) + list(figure_dir.glob("*"))
    )
    created = utc_now()
    data_sha = sha256_file(
        root / config["data"]["processed_directory"] / "heart_disease.parquet"
    )
    manifest = pd.DataFrame(
        [
            {
                "artifact": str(path.relative_to(root)),
                "sha256": sha256_file(path),
                "config_sha256": config_hash(config),
                "data_sha256": data_sha,
                "created_utc": created,
            }
            for path in artifact_files
            if path.is_file()
        ]
    )
    manifest.to_csv(root / "results" / "artifact_manifest.csv", index=False)
    lock = {
        "locked_utc": created,
        "config_sha256": config_hash(config),
        "data_sha256": data_sha,
        "primary_validation": validation,
        "primary_prediction_fragments": len(
            list((root / "results" / "predictions").glob("primary__*.parquet"))
        ),
        "primary_metric_fragments": len(
            list((root / "results" / "metrics").glob("primary__*.parquet"))
        ),
        "adaptation_fragments": len(
            list((root / "results" / "adaptation").glob("adaptation__*.parquet"))
        ),
        "artifacts": {
            str(path.relative_to(root)): sha256_file(path)
            for path in artifact_files
            if path.is_file()
        },
    }
    write_json(root / "results" / "result_lock.json", lock)
    return lock

