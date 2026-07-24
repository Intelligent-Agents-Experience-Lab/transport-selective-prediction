from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import config_hash, configured_seeds
from .experiments import run_experiments
from .provenance import sha256_file, utc_now, write_json


DEFAULT_ROBUSTNESS_CONFIG = Path("config/robustness.yaml")


FULL_SEED_EXTENSION_JOBS: dict[str, dict[str, Any]] = {
    "feature_panel": {
        "result_set": "robust_extension_feature_panel",
        "arguments": {
            "feature_panel_name": "extended",
            "model_name": "logistic",
            "calibration_methods": ["uncalibrated", "platt"],
        },
    },
    "isotonic": {
        "result_set": "robust_extension_isotonic",
        "arguments": {
            "feature_panel_name": "core",
            "model_name": "logistic",
            "calibration_methods": ["isotonic"],
        },
    },
    "directed_transfers": {
        "result_set": "robust_extension_directed",
        "arguments": {
            "feature_panel_name": "core",
            "model_name": "logistic",
            "calibration_methods": ["uncalibrated", "platt"],
            "directed": True,
        },
    },
    "random_forest": {
        "result_set": "robust_extension_random_forest",
        "arguments": {
            "feature_panel_name": "core",
            "model_name": "random_forest",
            "calibration_methods": ["uncalibrated", "platt"],
        },
    },
    "gradient_boosting": {
        "result_set": "robust_extension_gradient_boosting",
        "arguments": {
            "feature_panel_name": "core",
            "model_name": "gradient_boosting",
            "calibration_methods": ["uncalibrated", "platt"],
        },
    },
}


def load_robustness_config(path: str | Path, root: Path) -> tuple[dict[str, Any], Path]:
    spec_path = Path(path)
    if not spec_path.is_absolute():
        spec_path = root / spec_path
    with spec_path.open("r", encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    if not isinstance(spec, dict):
        raise ValueError(f"Robustness configuration must be a mapping: {spec_path}")
    return spec, spec_path


def _primary_lock_gate(config: dict[str, Any], root: Path) -> dict[str, Any]:
    lock_path = root / "results" / "result_lock.json"
    validation_path = root / "results" / "logs" / "primary_validation.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.exists()
        else {}
    )
    expected_jobs = len(config["data"]["cohorts"]) * len(configured_seeds(config))
    passed = (
        lock.get("config_sha256") == config_hash(config)
        and lock.get("primary_validation", {}).get("passed") is True
        and validation.get("passed") is True
        and int(lock.get("primary_prediction_fragments", 0) or 0) == expected_jobs
    )
    return {
        "result_lock_present": lock_path.exists(),
        "primary_validation_present": validation_path.exists(),
        "config_sha256_matches_locked_primary": lock.get("config_sha256") == config_hash(config),
        "locked_primary_jobs": int(lock.get("primary_prediction_fragments", 0) or 0),
        "expected_primary_jobs": expected_jobs,
        "passed": passed,
    }


def _selected_seeds(config: dict[str, Any], value: Any) -> list[int]:
    if value == "analysis":
        return configured_seeds(config)
    return [int(seed) for seed in value]


def _policy_split_variants(spec: dict[str, Any]) -> list[dict[str, Any]]:
    section = spec.get("policy_split_sensitivity", {})
    if not section.get("enabled", False):
        return []
    variants = section.get("variants", [])
    if not isinstance(variants, list):
        raise ValueError("policy_split_sensitivity.variants must be a list")
    return variants


def run_robustness(
    config: dict[str, Any],
    root: Path,
    *,
    robustness_config: str | Path = DEFAULT_ROBUSTNESS_CONFIG,
    overwrite: bool = False,
) -> dict[str, Any]:
    spec, spec_path = load_robustness_config(robustness_config, root)
    gate = _primary_lock_gate(config, root)
    report: dict[str, Any] = {
        "created_utc": utc_now(),
        "analysis_config_sha256": config_hash(config),
        "robustness_config": str(spec_path.relative_to(root)),
        "robustness_config_sha256": sha256_file(spec_path),
        "gate": gate,
        "result_sets": {},
    }
    if not spec.get("enabled", False):
        report["status"] = "disabled"
        write_json(root / "results" / "logs" / "robustness_run.json", report)
        return report
    if not gate["passed"]:
        report["status"] = "primary_lock_gate_not_passed"
        write_json(root / "results" / "logs" / "robustness_run.json", report)
        return report

    full_seed = spec.get("full_seed_extensions", {})
    if full_seed.get("enabled", False):
        seeds = _selected_seeds(config, full_seed.get("seeds", "analysis"))
        for name in full_seed.get("extensions", []):
            if name not in FULL_SEED_EXTENSION_JOBS:
                raise ValueError(f"Unknown full-seed extension: {name}")
            job = FULL_SEED_EXTENSION_JOBS[name]
            outcomes = run_experiments(
                config=config,
                root=root,
                seeds=seeds,
                result_set=job["result_set"],
                save_model_override=False,
                overwrite=overwrite,
                **job["arguments"],
            )
            report["result_sets"][job["result_set"]] = {
                "status": "complete",
                "jobs": len(outcomes),
                "extension": name,
                "seed_min": min(seeds),
                "seed_max": max(seeds),
                "n_seeds": len(seeds),
            }

    split_section = spec.get("policy_split_sensitivity", {})
    if split_section.get("enabled", False):
        seeds = _selected_seeds(config, split_section.get("seeds", "analysis"))
        for variant in _policy_split_variants(spec):
            split = {key: float(value) for key, value in variant["split"].items()}
            outcomes = run_experiments(
                config=config,
                root=root,
                seeds=seeds,
                feature_panel_name="core",
                model_name="logistic",
                calibration_methods=list(config["analysis"]["calibration_methods"]),
                result_set=str(variant["result_set"]),
                split_override=split,
                save_model_override=False,
                overwrite=overwrite,
            )
            report["result_sets"][str(variant["result_set"])] = {
                "status": "complete",
                "jobs": len(outcomes),
                "label": str(variant["label"]),
                "split": split,
                "seed_min": min(seeds),
                "seed_max": max(seeds),
                "n_seeds": len(seeds),
            }

    report["status"] = "complete"
    write_json(root / "results" / "logs" / "robustness_run.json", report)
    return report


def validate_robustness(
    config: dict[str, Any],
    root: Path,
    *,
    robustness_config: str | Path = DEFAULT_ROBUSTNESS_CONFIG,
) -> dict[str, Any]:
    spec, spec_path = load_robustness_config(robustness_config, root)
    expected: dict[str, int] = {}
    split_expectations: dict[str, dict[str, float]] = {}
    targets = len(config["data"]["cohorts"])
    if spec.get("full_seed_extensions", {}).get("enabled", False):
        full_seeds = _selected_seeds(
            config, spec["full_seed_extensions"].get("seeds", "analysis")
        )
        for name in spec["full_seed_extensions"].get("extensions", []):
            job = FULL_SEED_EXTENSION_JOBS[name]
            multiplier = targets * (targets - 1) if name == "directed_transfers" else targets
            expected[job["result_set"]] = multiplier * len(full_seeds)
    for variant in _policy_split_variants(spec):
        result_set = str(variant["result_set"])
        split_seeds = _selected_seeds(
            config, spec["policy_split_sensitivity"].get("seeds", "analysis")
        )
        expected[result_set] = targets * len(split_seeds)
        split_expectations[result_set] = {
            key: float(value) for key, value in variant["split"].items()
        }

    counts = {
        result_set: len(
            list((root / "results" / "metadata").glob(f"{result_set}__*.json"))
        )
        for result_set in expected
    }
    failures: dict[str, int] = {}
    problems: list[str] = []
    expected_config_hash = config_hash(config)
    for result_set in expected:
        failure_path = root / "results" / "logs" / f"{result_set}_failures.json"
        failures[result_set] = (
            len(json.loads(failure_path.read_text(encoding="utf-8")))
            if failure_path.exists()
            else -1
        )
        if counts[result_set] != expected[result_set] or failures[result_set] != 0:
            problems.append(
                f"{result_set}: expected {expected[result_set]}, "
                f"observed {counts[result_set]}, failures={failures[result_set]}"
            )
        for path in sorted((root / "results" / "metadata").glob(f"{result_set}__*.json")):
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if metadata.get("config_sha256") != expected_config_hash:
                problems.append(f"config hash mismatch: {path.name}")
            if result_set in split_expectations:
                observed = metadata.get("split", {})
                expected_split = split_expectations[result_set]
                if any(
                    not np.isclose(float(observed.get(key, np.nan)), expected_split[key])
                    for key in ("training", "calibration", "policy")
                ):
                    problems.append(f"split metadata mismatch: {path.name}")
    report = {
        "validated_utc": utc_now(),
        "robustness_config": str(spec_path.relative_to(root)),
        "robustness_config_sha256": sha256_file(spec_path),
        "expected_metadata_fragments": expected,
        "observed_metadata_fragments": counts,
        "failure_counts": failures,
        "problems": problems,
        "passed": not problems,
    }
    write_json(root / "results" / "logs" / "robustness_validation.json", report)
    if problems:
        raise RuntimeError(
            "Robustness validation failed; see results/logs/robustness_validation.json"
        )
    return report


def _read_fragments(root: Path, result_set: str, kind: str) -> pd.DataFrame:
    files = sorted((root / "results" / kind).glob(f"{result_set}__*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)


def _mean_sd(mean: float, sd: float) -> str:
    return "" if pd.isna(mean) else f"{mean:.3f} ({sd:.3f})"


def _write_table(frame: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    column_format = "@{}" + "".join(
        "r" if pd.api.types.is_numeric_dtype(frame[column]) else "l"
        for column in frame.columns
    ) + "@{}"
    latex = frame.to_latex(
        index=False,
        escape=True,
        caption=caption.replace("%", r"\%"),
        label=label,
        position="htbp",
        column_format=column_format,
    )
    latex = latex.replace(
        "\\begin{tabular}",
        "\\begingroup\n\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}",
        1,
    )
    latex = latex.replace("\\end{tabular}", "\\end{tabular}\n\\endgroup", 1)
    path.write_text(latex, encoding="utf-8")


def _extension_metric_summary(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_sets = {
        "primary": "Core logistic pooled",
        "robust_extension_feature_panel": "Extended logistic pooled",
        "robust_extension_isotonic": "Core isotonic pooled",
        "robust_extension_random_forest": "Core RF pooled",
        "robust_extension_gradient_boosting": "Core GB pooled",
        "robust_extension_directed": "Core logistic directed",
    }
    frames = []
    for result_set, label in result_sets.items():
        metrics = _read_fragments(root, result_set, "metrics")
        if metrics.empty:
            continue
        selected = metrics[
            (metrics["policy_kind"] == "nonselective")
            & (metrics["subgroup"] == "all")
            & metrics["metric"].isin(["auroc", "brier", "aurc"])
        ].copy()
        selected["result_set"] = result_set
        selected["variant"] = label
        selected["source_cohorts"] = selected["experiment_id"].str.extract(
            r"__src-([^_]+)__", expand=False
        )
        selected["feature_panel"] = {
            "robust_extension_feature_panel": "extended",
        }.get(result_set, "core")
        selected["model"] = {
            "robust_extension_random_forest": "random_forest",
            "robust_extension_gradient_boosting": "gradient_boosting",
        }.get(result_set, "logistic")
        selected["source_design"] = np.where(
            result_set == "robust_extension_directed", "directed", "pooled"
        )
        frames.append(selected)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    detail = (
        combined.groupby(
            [
                "result_set",
                "variant",
                "source_design",
                "source_cohorts",
                "target_cohort",
                "feature_panel",
                "model",
                "calibration",
                "metric",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(mean=("estimate", "mean"), sd=("estimate", "std"), n_seeds=("seed", "nunique"))
    )
    unit = (
        detail.groupby(["variant", "calibration", "metric"], as_index=False)
        .agg(
            mean=("mean", "mean"),
            sd=("mean", "std"),
            n_units=("target_cohort", "count"),
            n_seeds=("n_seeds", "min"),
        )
    )
    compact = (
        unit.assign(value=[_mean_sd(m, s) for m, s in zip(unit["mean"], unit["sd"], strict=True)])
        .pivot(index=["variant", "calibration", "n_units", "n_seeds"], columns="metric", values="value")
        .reset_index()
        .rename(
            columns={
                "variant": "Variant",
                "calibration": "Cal.",
                "n_units": "Units",
                "n_seeds": "Seeds",
                "auroc": "AUROC high",
                "brier": "Brier low",
                "aurc": "AURC low",
            }
        )
    )
    compact["Cal."] = compact["Cal."].replace({"uncalibrated": "raw"})
    return detail, compact[
        ["Variant", "Cal.", "AUROC high", "Brier low", "AURC low", "Units", "Seeds"]
    ]


def _policy_split_summary(
    config: dict[str, Any], root: Path, spec: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = [
        {
            "label": "60/20/20 locked",
            "result_set": "primary",
            "split": config["analysis"]["split"],
        },
        *_policy_split_variants(spec),
    ]
    frames = []
    for variant in variants:
        policies = _read_fragments(root, str(variant["result_set"]), "policies")
        if policies.empty:
            continue
        policies = policies.copy()
        policies["split_label"] = str(variant["label"])
        split = variant["split"]
        policies["training_fraction"] = float(split["training"])
        policies["calibration_fraction"] = float(split["calibration"])
        policies["policy_fraction"] = float(split["policy"])
        frames.append(policies)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined["source_infeasible"] = ~combined["feasible"].fillna(False)
    combined["zero_target_coverage"] = combined["target_coverage"].fillna(0).eq(0)
    detail = (
        combined.groupby(
            ["split_label", "target_cohort", "calibration", "kind", "target"],
            dropna=False,
            as_index=False,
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
    )
    target_macro = (
        detail.groupby(["split_label", "calibration", "kind", "target"], dropna=False, as_index=False)
        .agg(
            target_coverage_mean=("target_coverage_mean", "mean"),
            target_risk_mean=("target_risk_mean", "mean"),
            policy_failure_rate=("policy_failure_rate", "mean"),
            source_infeasible_rate=("source_infeasible_rate", "mean"),
            n_seeds=("n_seeds", "min"),
        )
    )
    compact = target_macro[
        (target_macro["calibration"] == "platt")
        & (
            ((target_macro["kind"] == "coverage") & np.isclose(target_macro["target"], 0.80))
            | ((target_macro["kind"] == "risk_empirical") & np.isclose(target_macro["target"], 0.10))
        )
    ].copy()
    compact["Policy"] = compact["kind"].replace(
        {"coverage": "Cov.", "risk_empirical": "Emp. risk"}
    )
    for column in [
        "target",
        "target_coverage_mean",
        "target_risk_mean",
        "policy_failure_rate",
        "source_infeasible_rate",
    ]:
        compact[column] = compact[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.3f}"
        )
    compact = compact.rename(
        columns={
            "split_label": "Split",
            "target": "Aim",
            "target_coverage_mean": "Tgt cov.",
            "target_risk_mean": "Tgt risk",
            "policy_failure_rate": "Fail",
            "source_infeasible_rate": "Infeas.",
            "n_seeds": "Seeds",
        }
    )
    return detail, compact[
        ["Split", "Policy", "Aim", "Tgt cov.", "Tgt risk", "Fail", "Infeas.", "Seeds"]
    ]


def summarize_robustness(
    config: dict[str, Any],
    root: Path,
    *,
    robustness_config: str | Path = DEFAULT_ROBUSTNESS_CONFIG,
) -> dict[str, Any]:
    spec, spec_path = load_robustness_config(robustness_config, root)
    validation = validate_robustness(config, root, robustness_config=spec_path)
    tables_dir = root / config["reporting"]["tables_directory"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    extension_detail, extension_compact = _extension_metric_summary(root)
    extension_csv = tables_dir / "full_seed_extension_robustness.csv"
    extension_tex = tables_dir / "full_seed_extension_robustness.tex"
    extension_detail.to_csv(extension_csv, index=False)
    _write_table(
        extension_compact,
        extension_tex,
        "Full-seed extension robustness. Values are mean (SD) across target units; "
        "directed rows use 12 source-target transfer units.",
        "tab:full-seed-extensions",
    )
    written.extend([extension_csv, extension_tex])

    split_detail, split_compact = _policy_split_summary(config, root, spec)
    split_csv = tables_dir / "policy_split_sensitivity.csv"
    split_tex = tables_dir / "policy_split_sensitivity.tex"
    split_detail.to_csv(split_csv, index=False)
    _write_table(
        split_compact,
        split_tex,
        "Policy split-size sensitivity for Platt-calibrated 80% coverage and 10% "
        "empirical-risk policies; lower failure is better.",
        "tab:policy-split-sensitivity",
    )
    written.extend([split_csv, split_tex])

    robustness_claims = pd.DataFrame(
        [
            {
                "claim_id": "ROB1",
                "manuscript_location": "Results/Discussion",
                "claim_text": (
                    "Full-seed extension robustness broadened sensitivity evidence "
                    "across feature, calibration, transfer-direction, and model-class variants."
                ),
                "supporting_table_figure_or_query": "results/tables/full_seed_extension_robustness.csv",
                "status": "supported_artifact_present",
            },
            {
                "claim_id": "ROB2",
                "manuscript_location": "Methods/Results/Discussion",
                "claim_text": (
                    "Policy-failure findings were evaluated under alternative "
                    "calibration-policy split sizes after the primary result lock."
                ),
                "supporting_table_figure_or_query": "results/tables/policy_split_sensitivity.csv",
                "status": "supported_artifact_present",
            },
        ]
    )
    for claim_path in [tables_dir / "claim_evidence.csv", root / "manuscript" / "claim_evidence.csv"]:
        if claim_path.exists():
            claims = pd.read_csv(claim_path)
            claims = claims[~claims["claim_id"].isin(robustness_claims["claim_id"])]
            claims = pd.concat([claims, robustness_claims], ignore_index=True)
            claims.to_csv(claim_path, index=False)
            written.append(claim_path)

    result = {
        "created_utc": utc_now(),
        "robustness_config": str(spec_path.relative_to(root)),
        "robustness_config_sha256": sha256_file(spec_path),
        "validation": validation,
        "tables": [str(path.relative_to(root)) for path in written],
        "full_seed_extension_rows": len(extension_detail),
        "policy_split_rows": len(split_detail),
    }
    write_json(root / "results" / "logs" / "robustness_summary.json", result)

    lock_path = root / "results" / "result_lock.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        lock["robustness"] = {
            "robustness_config_sha256": sha256_file(spec_path),
            "validation": validation,
            "tables": [str(path.relative_to(root)) for path in written],
        }
        for path in written:
            lock["artifacts"][str(path.relative_to(root))] = sha256_file(path)
        write_json(lock_path, lock)
    manifest_path = root / "results" / "artifact_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        data_sha = sha256_file(root / config["data"]["processed_directory"] / "heart_disease.parquet")
        additions = []
        for path in written:
            relative = str(path.relative_to(root))
            row = {
                "artifact": relative,
                "sha256": sha256_file(path),
                "config_sha256": config_hash(config),
                "data_sha256": data_sha,
                "created_utc": result["created_utc"],
            }
            mask = manifest["artifact"] == relative
            if mask.any():
                for key, value in row.items():
                    manifest.loc[mask, key] = value
            else:
                additions.append(row)
        if additions:
            manifest = pd.concat([manifest, pd.DataFrame(additions)], ignore_index=True)
        manifest.to_csv(manifest_path, index=False)
    return result
