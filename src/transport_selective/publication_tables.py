from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .provenance import sha256_file, write_json


def _mean_sd(mean: float, sd: float) -> str:
    return "" if pd.isna(mean) else f"{mean:.3f} ({sd:.3f})"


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


def write_publication_tables(
    *,
    tables_dir: Path,
    model_performance: pd.DataFrame,
    policy_transport: pd.DataFrame,
    adaptation_summary: pd.DataFrame,
) -> list[Path]:
    written: list[Path] = []
    selected_metrics = {
        "auroc": "AUROC (higher)",
        "brier": "Brier (lower)",
        "calibration_slope": "Cal. slope (to 1)",
        "aurc": "AURC (lower)",
    }
    model = model_performance[
        model_performance["metric"].isin(selected_metrics)
    ].copy()
    model["display"] = [
        _mean_sd(mean, sd)
        for mean, sd in zip(model["mean"], model["sd"], strict=True)
    ]
    compact_model = (
        model.pivot(
            index=["target_cohort", "calibration"],
            columns="metric",
            values="display",
        )
        .reset_index()
        .rename(
            columns={
                "target_cohort": "Target",
                "calibration": "Calibration",
                **selected_metrics,
            }
        )
    )
    ordered = ["Target", "Calibration", *selected_metrics.values()]
    model_path = tables_dir / "model_performance.tex"
    _write(
        compact_model[ordered],
        model_path,
        "External performance, mean (standard deviation) across 100 source splits.",
        "tab:model-performance",
    )
    written.append(model_path)

    policy = policy_transport[
        (policy_transport["calibration"] == "platt")
        & policy_transport["kind"].isin(["coverage", "risk_empirical", "risk_ucb"])
    ].copy()
    coverage_primary = (policy["kind"] == "coverage") & np.isclose(
        pd.to_numeric(policy["target"], errors="coerce"), 0.80
    )
    policy = policy[coverage_primary | policy["kind"].str.startswith("risk")].copy()
    policy["Policy"] = policy["kind"].replace(
        {
            "coverage": "Coverage",
            "risk_empirical": "Risk empirical",
            "risk_ucb": "Risk UCB",
        }
    )
    compact_policy = policy[
        [
            "target_cohort",
            "Policy",
            "target",
            "source_coverage_mean",
            "target_coverage_mean",
            "target_risk_mean",
            "policy_failure_rate",
            "source_infeasible_rate",
        ]
    ].rename(
        columns={
            "target_cohort": "Target",
            "target": "Intended",
            "source_coverage_mean": "Source cov.",
            "target_coverage_mean": "Target cov.",
            "target_risk_mean": "Target risk",
            "policy_failure_rate": "Failure rate",
            "source_infeasible_rate": "Infeasible rate",
        }
    )
    policy_path = tables_dir / "policy_transport.tex"
    _write(
        compact_policy,
        policy_path,
        "Transport of Platt-calibrated primary coverage and risk policies; lower "
        "failure and infeasibility rates are better.",
        "tab:policy-transport",
    )
    written.append(policy_path)

    if not adaptation_summary.empty:
        cohort_means = (
            adaptation_summary.groupby(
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
                selective_risk=("risk", "mean"),
                coverage=("coverage", "mean"),
                brier=("brier", "mean"),
            )
        )
        macro["Labelled n"] = (
            macro["labelled_min"].astype(int).astype(str)
            + "--"
            + macro["labelled_max"].astype(int).astype(str)
        )
        compact_adaptation = macro[
            [
                "adaptation_fraction",
                "Labelled n",
                "strategy",
                "selective_risk",
                "coverage",
                "brier",
            ]
        ].rename(
            columns={
                "adaptation_fraction": "Fraction",
                "strategy": "Strategy",
                "selective_risk": "Risk (lower)",
                "coverage": "Coverage",
                "brier": "Brier (lower)",
            }
        )
        adaptation_path = tables_dir / "target_adaptation.tex"
        _write(
            compact_adaptation,
            adaptation_path,
            "Equal-cohort macro means for simulated target adaptation. Labelled n "
            "is the cohort-specific sample-size range.",
            "tab:target-adaptation",
        )
        written.append(adaptation_path)
    return written


def finalize_publication_tables(
    config: dict[str, Any], root: Path
) -> dict[str, Any]:
    tables_dir = root / config["reporting"]["tables_directory"]
    written = write_publication_tables(
        tables_dir=tables_dir,
        model_performance=pd.read_csv(tables_dir / "model_performance.csv"),
        policy_transport=pd.read_csv(tables_dir / "policy_transport.csv"),
        adaptation_summary=pd.read_csv(tables_dir / "target_adaptation.csv"),
    )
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
    return lock

