from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .provenance import sha256_file, write_json


def finalize_feature_panel_sensitivity(
    config: dict[str, Any], root: Path
) -> dict[str, Any]:
    pilot_seeds = {int(seed) for seed in config["extensions"]["pilot_seeds"]}
    primary_files = sorted((root / "results" / "metrics").glob("primary__*.parquet"))
    extended_files = sorted(
        (root / "results" / "metrics").glob("extension_feature_panel__*.parquet")
    )
    primary = pd.concat(
        (pd.read_parquet(path) for path in primary_files), ignore_index=True
    )
    extended = pd.concat(
        (pd.read_parquet(path) for path in extended_files), ignore_index=True
    )
    primary = primary[primary["seed"].isin(pilot_seeds)].copy()
    primary["feature_panel"] = "core"
    extended["feature_panel"] = "extended"
    combined = pd.concat([primary, extended], ignore_index=True)
    selected = combined[
        (combined["policy_kind"] == "nonselective")
        & (combined["subgroup"] == "all")
        & combined["metric"].isin(["auroc", "brier", "aurc"])
    ]
    summary = (
        selected.groupby(
            ["target_cohort", "feature_panel", "calibration", "metric"],
            as_index=False,
        )
        .agg(mean=("estimate", "mean"), sd=("estimate", "std"), n_seeds=("seed", "nunique"))
    )
    tables_dir = root / config["reporting"]["tables_directory"]
    csv_path = tables_dir / "feature_panel_sensitivity.csv"
    tex_path = tables_dir / "feature_panel_sensitivity.tex"
    summary.to_csv(csv_path, index=False)
    tex_path.write_text(
        summary.to_latex(
            index=False,
            escape=True,
            caption=(
                "Core versus extended feature panels using the same five pilot seeds; "
                "lower Brier score and AURC, and higher AUROC, are better."
            ),
            label="tab:feature-panel",
            position="htbp",
        ),
        encoding="utf-8",
    )

    lock_path = root / "results" / "result_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for path in (csv_path, tex_path):
        lock["artifacts"][str(path.relative_to(root))] = sha256_file(path)
    write_json(lock_path, lock)
    manifest_path = root / "results" / "artifact_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        for path in (csv_path, tex_path):
            relative = str(path.relative_to(root))
            mask = manifest["artifact"] == relative
            if mask.any():
                manifest.loc[mask, "sha256"] = sha256_file(path)
        manifest.to_csv(manifest_path, index=False)
    return {
        "csv": str(csv_path.relative_to(root)),
        "tex": str(tex_path.relative_to(root)),
        "rows": len(summary),
        "pilot_seeds": sorted(pilot_seeds),
    }

