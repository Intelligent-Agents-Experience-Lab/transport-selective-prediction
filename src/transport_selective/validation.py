from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .provenance import utc_now, write_json


ADAPTATION_PATTERN = re.compile(
    r"adaptation__target-(?P<target>[^_]+)__s(?P<seed>\d{3})\.parquet"
)


def validate_adaptation(config: dict[str, Any], root: Path) -> dict[str, Any]:
    targets = list(config["data"]["cohorts"])
    seeds = list(
        range(
            int(config["analysis"]["seeds"]["start"]),
            int(config["analysis"]["seeds"]["stop"]),
        )
    )
    expected_matrix = {(target, seed) for target in targets for seed in seeds}
    expected_rows = (
        len(config["analysis"]["adaptation"]["fractions"])
        * int(config["analysis"]["adaptation"]["repetitions"])
        * 4
    )
    expected_strategies = {
        "no_target_adaptation",
        "target_recalibration_only",
        "target_threshold_only",
        "target_recalibration_and_threshold",
    }
    observed_matrix: set[tuple[str, int]] = set()
    problems: list[str] = []
    files = sorted((root / "results" / "adaptation").glob("adaptation__*.parquet"))
    for path in files:
        match = ADAPTATION_PATTERN.fullmatch(path.name)
        if match is None:
            problems.append(f"unexpected filename: {path.name}")
            continue
        target = match.group("target")
        seed = int(match.group("seed"))
        observed_matrix.add((target, seed))
        frame = pd.read_parquet(path)
        if len(frame) != expected_rows:
            problems.append(f"row count {len(frame)} != {expected_rows}: {path.name}")
        if (
            set(frame["target_cohort"]) != {target}
            or set(frame["source_seed"]) != {seed}
            or set(frame["strategy"]) != expected_strategies
        ):
            problems.append(f"target, seed, or strategy mismatch: {path.name}")
        groups = frame.groupby(
            ["adaptation_fraction", "draw", "sampling_seed"], dropna=False
        )
        if (
            groups.size().ne(4).any()
            or groups["strategy"].nunique().ne(4).any()
            or (frame["labelled_n"] + frame["evaluation_n"]).nunique() != 1
        ):
            problems.append(f"incomplete draw or non-exhaustive split: {path.name}")
    missing = sorted(expected_matrix - observed_matrix)
    extra = sorted(observed_matrix - expected_matrix)
    if missing:
        problems.append(f"missing target/seed jobs: {missing[:10]}")
    if extra:
        problems.append(f"unexpected target/seed jobs: {extra[:10]}")
    stderr_files = sorted((root / "results" / "logs").glob("adaptation_*.stderr.log"))
    stderr_nonempty = [path.name for path in stderr_files if path.stat().st_size > 0]
    if stderr_nonempty:
        problems.append(f"nonempty worker stderr logs: {stderr_nonempty}")
    report = {
        "validated_utc": utc_now(),
        "expected_jobs": len(expected_matrix),
        "completed_jobs": len(observed_matrix),
        "expected_rows_per_job": expected_rows,
        "total_draw_strategy_records": len(files) * expected_rows,
        "worker_stderr_logs_checked": len(stderr_files),
        "problems": problems,
        "passed": not problems,
    }
    write_json(root / "results" / "logs" / "adaptation_validation.json", report)
    if problems:
        raise RuntimeError(
            "Adaptation validation failed; see results/logs/adaptation_validation.json"
        )
    return report


def validate_extensions(config: dict[str, Any], root: Path) -> dict[str, Any]:
    seeds = len(config["extensions"]["pilot_seeds"])
    targets = len(config["data"]["cohorts"])
    expected = {
        "extension_feature_panel": targets * seeds,
        "extension_isotonic": targets * seeds,
        "extension_directed": targets * (targets - 1) * seeds,
        "extension_random_forest": targets * seeds,
        "extension_gradient_boosting": targets * seeds,
    }
    counts = {
        result_set: len(
            list((root / "results" / "metadata").glob(f"{result_set}__*.json"))
        )
        for result_set in expected
    }
    failures = {}
    for result_set in expected:
        path = root / "results" / "logs" / f"{result_set}_failures.json"
        failures[result_set] = (
            len(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else -1
        )
    problems = [
        f"{name}: expected {expected[name]}, observed {counts[name]}, failures={failures[name]}"
        for name in expected
        if counts[name] != expected[name] or failures[name] != 0
    ]
    report = {
        "validated_utc": utc_now(),
        "expected_metadata_fragments": expected,
        "observed_metadata_fragments": counts,
        "failure_counts": failures,
        "problems": problems,
        "passed": not problems,
    }
    write_json(root / "results" / "logs" / "extension_validation.json", report)
    if problems:
        raise RuntimeError(
            "Extension validation failed; see results/logs/extension_validation.json"
        )
    return report

