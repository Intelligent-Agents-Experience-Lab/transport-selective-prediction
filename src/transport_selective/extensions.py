from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .experiments import run_experiments
from .provenance import utc_now, write_json


def _json_or_default(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _core_gate(config: dict[str, Any], root: Path) -> dict[str, Any]:
    expected = len(config["data"]["cohorts"]) * (
        int(config["analysis"]["seeds"]["stop"])
        - int(config["analysis"]["seeds"]["start"])
    )
    metadata_files = list((root / "results" / "metadata").glob("primary__*.json"))
    failures = _json_or_default(
        root / "results" / "logs" / "primary_failures.json",
        [{"error": "primary failure log missing"}],
    )
    primary_validation = _json_or_default(
        root / "results" / "logs" / "primary_validation.json", {"passed": False}
    )
    audit = _json_or_default(
        root / config["data"]["processed_directory"] / "audit_report.json",
        {"domain_validation": "missing"},
    )
    protocol_lock_present = (root / "results" / "protocol_lock.json").exists()
    elapsed = []
    complete_metadata = 0
    for path in metadata_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") == "complete":
            complete_metadata += 1
            elapsed.append(float(payload.get("elapsed_seconds", 0)))
    mean_seconds = sum(elapsed) / len(elapsed) if elapsed else float("inf")
    pilot_seeds = len(config["extensions"]["pilot_seeds"])
    cohorts = len(config["data"]["cohorts"])
    extension_units = 0
    extension_units += (
        cohorts * pilot_seeds if config["extensions"]["extended_feature_panel"] else 0
    )
    extension_units += (
        cohorts * pilot_seeds if config["extensions"]["isotonic_calibration"] else 0
    )
    extension_units += (
        cohorts * (cohorts - 1) * pilot_seeds
        if config["extensions"]["directed_transfers"]
        else 0
    )
    extension_units += (
        cohorts * pilot_seeds if config["extensions"]["random_forest"] else 0
    )
    extension_units += (
        cohorts * pilot_seeds if config["extensions"]["gradient_boosting"] else 0
    )
    projected_hours = mean_seconds * extension_units / 3600
    maximum_hours = float(config["extensions"]["maximum_projected_cpu_hours"])
    ingestion_passed = (
        audit.get("domain_validation") == "passed"
        and audit.get("rows_total", 0) > 0
    )
    passed = (
        complete_metadata == expected
        and not failures
        and bool(primary_validation.get("passed"))
        and ingestion_passed
        and protocol_lock_present
        and projected_hours <= maximum_hours
    )
    return {
        "evaluated_utc": utc_now(),
        "expected_core_jobs": expected,
        "completed_core_jobs": complete_metadata,
        "core_failures": len(failures),
        "primary_validation_passed": bool(primary_validation.get("passed")),
        "ingestion_audit_passed": ingestion_passed,
        "protocol_lock_present": protocol_lock_present,
        "mean_core_job_seconds": mean_seconds,
        "planned_extension_jobs": extension_units,
        "projected_extension_cpu_hours": projected_hours,
        "maximum_projected_cpu_hours": maximum_hours,
        "passed": passed,
    }


def run_extensions(
    config: dict[str, Any], root: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    gate = _core_gate(config, root)
    report: dict[str, Any] = {"gate": gate, "extensions": {}}
    if not bool(config["extensions"]["enabled"]):
        report["status"] = "disabled_by_protocol"
        write_json(root / "results" / "extension_gate.json", report)
        return report
    if not gate["passed"]:
        report["status"] = "gate_not_passed"
        write_json(root / "results" / "extension_gate.json", report)
        return report

    pilot_seeds = [int(seed) for seed in config["extensions"]["pilot_seeds"]]
    jobs = []
    if config["extensions"]["extended_feature_panel"]:
        jobs.append(
            (
                "feature_panel",
                dict(
                    feature_panel_name="extended",
                    model_name="logistic",
                    calibration_methods=["uncalibrated", "platt"],
                    result_set="extension_feature_panel",
                ),
            )
        )
    if config["extensions"]["isotonic_calibration"]:
        jobs.append(
            (
                "isotonic",
                dict(
                    feature_panel_name="core",
                    model_name="logistic",
                    calibration_methods=["isotonic"],
                    result_set="extension_isotonic",
                ),
            )
        )
    if config["extensions"]["directed_transfers"]:
        jobs.append(
            (
                "directed_transfers",
                dict(
                    feature_panel_name="core",
                    model_name="logistic",
                    calibration_methods=["uncalibrated", "platt"],
                    result_set="extension_directed",
                    directed=True,
                ),
            )
        )
    if config["extensions"]["random_forest"]:
        jobs.append(
            (
                "random_forest",
                dict(
                    feature_panel_name="core",
                    model_name="random_forest",
                    calibration_methods=["uncalibrated", "platt"],
                    result_set="extension_random_forest",
                ),
            )
        )
    if config["extensions"]["gradient_boosting"]:
        jobs.append(
            (
                "gradient_boosting",
                dict(
                    feature_panel_name="core",
                    model_name="gradient_boosting",
                    calibration_methods=["uncalibrated", "platt"],
                    result_set="extension_gradient_boosting",
                ),
            )
        )

    for name, arguments in jobs:
        try:
            outcomes = run_experiments(
                config=config,
                root=root,
                seeds=pilot_seeds,
                overwrite=overwrite,
                **arguments,
            )
            report["extensions"][name] = {
                "status": "pilot_complete",
                "jobs": len(outcomes),
            }
        except Exception as error:
            report["extensions"][name] = {
                "status": "pilot_failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
    for name in [
        "beta_calibration",
        "conformal_ambiguity",
        "source_target_classifier",
        "population_stability_index",
        "explainable_boosting_machine",
        "full_target_retraining",
    ]:
        if not config["extensions"][name]:
            report["extensions"][name] = {"status": "disabled_by_protocol"}
    report["status"] = "complete"
    write_json(root / "results" / "extension_gate.json", report)
    return report

