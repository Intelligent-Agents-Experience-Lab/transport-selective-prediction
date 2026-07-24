from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .provenance import sha256_file, write_json


def finalize_subgroup_audit(
    config: dict[str, Any], root: Path
) -> dict[str, Any]:
    files = sorted((root / "results" / "metrics").glob("primary__*.parquet"))
    metrics = pd.concat(
        (pd.read_parquet(path) for path in files), ignore_index=True
    )
    subgroup = metrics[metrics["subgroup"] != "all"].copy()
    subgroup["unstable"] = subgroup["stability"].eq("unstable")
    keys = [
        "target_cohort",
        "calibration",
        "policy_kind",
        "policy_target",
        "subgroup",
        "metric",
    ]
    audit = (
        subgroup.groupby(keys, dropna=False)
        .agg(
            mean=("estimate", "mean"),
            sd=("estimate", "std"),
            median=("estimate", "median"),
            n_seeds=("seed", "nunique"),
            events=("events", "first"),
            nonevents=("nonevents", "first"),
            unstable_rate=("unstable", "mean"),
        )
        .reset_index()
    )
    audit["stability"] = audit["unstable_rate"].map(
        lambda value: "unstable" if value > 0 else "stable"
    )
    path = root / config["reporting"]["tables_directory"] / "subgroup_audit.csv"
    audit.to_csv(path, index=False)

    lock_path = root / "results" / "result_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    relative = str(path.relative_to(root))
    lock["artifacts"][relative] = sha256_file(path)
    write_json(lock_path, lock)

    manifest_path = root / "results" / "artifact_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        mask = manifest["artifact"] == relative
        if mask.any():
            manifest.loc[mask, "sha256"] = sha256_file(path)
            manifest.to_csv(manifest_path, index=False)
    return {
        "artifact": relative,
        "rows": len(audit),
        "unstable_rows": int((audit["stability"] == "unstable").sum()),
        "sha256": sha256_file(path),
    }

