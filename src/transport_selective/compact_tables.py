from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .provenance import sha256_file, write_json


def _mean_sd(mean: float, sd: float) -> str:
    return f"{mean:.3f} ({sd:.3f})"


def _three(value: float) -> str:
    return "" if pd.isna(value) else f"{value:.3f}"


def _write(frame: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    path.write_text(
        frame.to_latex(
            index=False,
            escape=True,
            caption=caption,
            label=label,
            position="htbp",
        ),
        encoding="utf-8",
    )


def compact_publication_tables(
    config: dict[str, Any], root: Path
) -> dict[str, Any]:
    tables_dir = root / config["reporting"]["tables_directory"]
    written: list[Path] = []

    performance = pd.read_csv(tables_dir / "model_performance.csv")
    selected = performance[
        performance["metric"].isin(["auroc", "brier", "calibration_slope", "aurc"])
    ].copy()
    selected["value"] = [
        _mean_sd(mean, sd)
        for mean, sd in zip(selected["mean"], selected["sd"], strict=True)
    ]
    model = (
        selected.pivot(
            index=["target_cohort", "calibration"],
            columns="metric",
            values="value",
        )
        .reset_index()
        .rename(
            columns={
                "target_cohort": "Target",
                "calibration": "Cal.",
                "auroc": "AUROC high",
                "brier": "Brier low",
                "calibration_slope": "Slope to 1",
                "aurc": "AURC low",
            }
        )
    )
    model["Cal."] = model["Cal."].replace({"uncalibrated": "raw"})
    model_path = tables_dir / "model_performance.tex"
    _write(
        model[
            ["Target", "Cal.", "AUROC high", "Brier low", "Slope to 1", "AURC low"]
        ],
        model_path,
        "External performance, mean (SD) across 100 source splits.",
        "tab:model-performance",
    )
    written.append(model_path)

    policy = pd.read_csv(tables_dir / "policy_transport.csv")
    policy = policy[
        (policy["calibration"] == "platt")
        & policy["kind"].isin(["coverage", "risk_empirical", "risk_ucb"])
    ].copy()
    policy = policy[
        ((policy["kind"] == "coverage") & np.isclose(policy["target"], 0.80))
        | policy["kind"].str.startswith("risk")
    ]
    policy["Policy"] = policy["kind"].replace(
        {"coverage": "Cov.", "risk_empirical": "Emp. risk", "risk_ucb": "UCB risk"}
    )
    compact_policy = policy[
        [
            "target_cohort",
            "Policy",
            "target",
            "target_coverage_mean",
            "target_risk_mean",
            "policy_failure_rate",
            "source_infeasible_rate",
        ]
    ].rename(
        columns={
            "target_cohort": "Target",
            "target": "Aim",
            "target_coverage_mean": "Tgt cov.",
            "target_risk_mean": "Tgt risk",
            "policy_failure_rate": "Fail",
            "source_infeasible_rate": "Infeas.",
        }
    )
    for column in ["Aim", "Tgt cov.", "Tgt risk", "Fail", "Infeas."]:
        compact_policy[column] = compact_policy[column].map(_three)
    policy_path = tables_dir / "policy_transport.tex"
    _write(
        compact_policy,
        policy_path,
        "Transport of Platt-calibrated policies; lower failure and infeasibility "
        "rates are better.",
        "tab:policy-transport",
    )
    written.append(policy_path)

    adaptation = pd.read_csv(tables_dir / "target_adaptation.csv")
    cohort_means = (
        adaptation.groupby(
            ["target_cohort", "adaptation_fraction", "strategy"], as_index=False
        )
        .agg(
            labelled_n=("labelled_n", "first"),
            risk=("selective_risk_mean", "first"),
            coverage=("coverage_mean", "first"),
            brier=("brier_mean", "first"),
        )
    )
    macro = (
        cohort_means.groupby(["adaptation_fraction", "strategy"], as_index=False)
        .agg(
            labelled_min=("labelled_n", "min"),
            labelled_max=("labelled_n", "max"),
            risk=("risk", "mean"),
            coverage=("coverage", "mean"),
            brier=("brier", "mean"),
        )
    )
    macro["Label n"] = (
        macro["labelled_min"].astype(int).astype(str)
        + "--"
        + macro["labelled_max"].astype(int).astype(str)
    )
    macro["Fraction"] = macro["adaptation_fraction"].map(
        lambda value: f"{value:.0%}"
    )
    macro["strategy"] = macro["strategy"].replace(
        {
            "no_target_adaptation": "None",
            "target_recalibration_only": "Recal.",
            "target_threshold_only": "Threshold",
            "target_recalibration_and_threshold": "Both",
        }
    )
    for column in ["risk", "coverage", "brier"]:
        macro[column] = macro[column].map(_three)
    compact_adaptation = macro[
        ["Fraction", "Label n", "strategy", "risk", "coverage", "brier"]
    ].rename(
        columns={
            "strategy": "Strategy",
            "risk": "Risk low",
            "coverage": "Coverage",
            "brier": "Brier low",
        }
    )
    adaptation_path = tables_dir / "target_adaptation.tex"
    _write(
        compact_adaptation,
        adaptation_path,
        "Equal-cohort macro means for simulated target adaptation; labelled sample "
        "sizes vary by target cohort.",
        "tab:target-adaptation",
    )
    written.append(adaptation_path)

    feature = pd.read_csv(tables_dir / "feature_panel_sensitivity.csv")
    feature["Mean (SD)"] = [
        _mean_sd(mean, sd)
        for mean, sd in zip(feature["mean"], feature["sd"], strict=True)
    ]
    compact_feature = feature[
        [
            "target_cohort",
            "feature_panel",
            "calibration",
            "metric",
            "Mean (SD)",
            "n_seeds",
        ]
    ].rename(
        columns={
            "target_cohort": "Target",
            "feature_panel": "Panel",
            "calibration": "Cal.",
            "metric": "Metric",
            "n_seeds": "Seeds",
        }
    )
    compact_feature["Cal."] = compact_feature["Cal."].replace(
        {"uncalibrated": "raw"}
    )
    feature_path = tables_dir / "feature_panel_sensitivity.tex"
    _write(
        compact_feature,
        feature_path,
        "Core versus extended feature panels using the same five pilot seeds. "
        "Lower Brier score and AURC, and higher AUROC, are better.",
        "tab:feature-panel",
    )
    written.append(feature_path)

    lock_path = root / "results" / "result_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for path in written:
        lock["artifacts"][str(path.relative_to(root))] = sha256_file(path)
    write_json(lock_path, lock)
    manifest_path = root / "results" / "artifact_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        for path in written:
            relative = str(path.relative_to(root))
            mask = manifest["artifact"] == relative
            if mask.any():
                manifest.loc[mask, "sha256"] = sha256_file(path)
        manifest.to_csv(manifest_path, index=False)
    return {"tables": [str(path.relative_to(root)) for path in written]}

