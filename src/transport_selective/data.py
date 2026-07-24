from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import config_hash
from .provenance import artifact_metadata, sha256_file, utc_now, write_json
from .records import CohortManifest


COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
RAW_COLUMN_INDICES = [2, 3, 8, 9, 11, 15, 18, 31, 37, 39, 40, 43, 50, 57]
CATEGORICAL_DOMAINS: dict[str, set[int]] = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
    "num": {0, 1, 2, 3, 4},
}


def _resolve(root: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    return path if path.is_absolute() else root / path


def acquire_archive(config: dict[str, Any], root: Path) -> Path:
    data_config = config["data"]
    raw_dir = _resolve(root, data_config["raw_directory"])
    extract_dir = _resolve(root, data_config["extracted_directory"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "heart_disease.zip"
    if not archive.exists():
        temporary = raw_dir / "heart_disease.zip.part"
        try:
            with urllib.request.urlopen(data_config["archive_url"], timeout=120) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            temporary.replace(archive)
        finally:
            if temporary.exists():
                temporary.unlink()
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Downloaded file is not a valid ZIP archive: {archive}")
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extract_dir)
    write_json(
        raw_dir / "source_metadata.json",
        {
            "dataset_name": data_config["dataset_name"],
            "dataset_doi": data_config["dataset_doi"],
            "license": data_config["license"],
            "archive_url": data_config["archive_url"],
            "accessed_utc": utc_now(),
            "archive_file": str(archive.relative_to(root)),
            "archive_sha256": sha256_file(archive),
        },
    )
    return archive


def _find_file(directory: Path, filename: str) -> Path | None:
    matches = sorted(directory.rglob(filename))
    return matches[0] if matches else None


def _parse_processed(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path, header=None, names=COLUMNS, na_values=["?"], skipinitialspace=True
    )
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"{path} has {frame.shape[1]} columns; expected {len(COLUMNS)}")
    return frame


def _parse_unprocessed(path: Path) -> pd.DataFrame:
    tokens = path.read_text(encoding="utf-8", errors="replace").split()
    if len(tokens) % 76 != 0:
        raise ValueError(
            f"Cannot deterministically parse {path}: token count is not divisible by 76"
        )
    rows = np.asarray(tokens, dtype=object).reshape(-1, 76)
    return pd.DataFrame(rows[:, RAW_COLUMN_INDICES], columns=COLUMNS).replace("?", np.nan)


def _validate_domains(frame: pd.DataFrame, cohort: str) -> None:
    violations: list[str] = []
    for column, allowed in CATEGORICAL_DOMAINS.items():
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        unexpected = sorted(set(values.astype(int)) - allowed)
        if unexpected:
            violations.append(f"{column}={unexpected}")
    if violations:
        raise ValueError(
            f"Unexpected documented-domain values in {cohort}: {', '.join(violations)}"
        )


def load_cohorts(
    config: dict[str, Any], root: Path
) -> tuple[pd.DataFrame, list[CohortManifest]]:
    extract_dir = _resolve(root, config["data"]["extracted_directory"])
    frames: list[pd.DataFrame] = []
    manifests: list[CohortManifest] = []
    for cohort, files in config["data"]["cohorts"].items():
        preferred = _find_file(extract_dir, files["preferred_file"])
        fallback = _find_file(extract_dir, files["fallback_file"])
        if preferred is not None:
            source, parser, frame = preferred, "processed_14_column", _parse_processed(preferred)
        elif fallback is not None:
            source, parser, frame = fallback, "raw_76_column", _parse_unprocessed(fallback)
        else:
            raise FileNotFoundError(f"No source file found for {cohort} under {extract_dir}")
        for column in COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame["num"].isna().any():
            raise ValueError(f"Outcome is missing or nonnumeric in {cohort}")
        _validate_domains(frame, cohort)
        frame.insert(0, "patient_id", [f"{cohort}_{i:04d}" for i in range(len(frame))])
        frame.insert(1, "cohort", cohort)
        frame["disease"] = (frame["num"] >= 1).astype("int8")
        frames.append(frame)
        manifests.append(
            CohortManifest(
                cohort_id=cohort,
                source_file=str(source.relative_to(root)),
                sha256=sha256_file(source),
                parser=parser,
                rows_raw=len(frame),
                rows_harmonised=len(frame),
                columns=tuple(COLUMNS),
            )
        )
    return pd.concat(frames, ignore_index=True), manifests


def _cohort_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("cohort", sort=True)
        .agg(
            n=("patient_id", "size"),
            disease_n=("disease", "sum"),
            disease_prevalence=("disease", "mean"),
            female_n=("sex", lambda values: int((values == 0).sum())),
            male_n=("sex", lambda values: int((values == 1).sum())),
        )
        .reset_index()
    )


def _missingness(frame: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    return (
        frame.groupby("cohort", sort=True)[predictors]
        .apply(lambda group: group.isna().mean())
        .reset_index()
        .melt(id_vars="cohort", var_name="predictor", value_name="missing_fraction")
    )


def _standardised_mean_differences(
    frame: pd.DataFrame, continuous: list[str], categorical: list[str]
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for cohort in sorted(frame["cohort"].unique()):
        current, other = frame[frame["cohort"] == cohort], frame[frame["cohort"] != cohort]
        for feature in continuous:
            a, b = current[feature].dropna(), other[feature].dropna()
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            smd = np.nan if not np.isfinite(pooled) or pooled == 0 else (a.mean() - b.mean()) / pooled
            records.append({"cohort": cohort, "predictor": feature, "level": "", "smd_vs_other_cohorts": smd})
        for feature in categorical:
            for level in sorted(set(frame[feature].dropna().tolist())):
                p_a = float((current[feature] == level).mean())
                p_b = float((other[feature] == level).mean())
                pooled = np.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / 2)
                smd = np.nan if pooled == 0 else (p_a - p_b) / pooled
                records.append({"cohort": cohort, "predictor": feature, "level": level, "smd_vs_other_cohorts": smd})
    return pd.DataFrame.from_records(records)


def audit_data(config: dict[str, Any], root: Path) -> dict[str, Any]:
    archive = acquire_archive(config, root)
    frame, manifests = load_cohorts(config, root)
    data_config = config["data"]
    processed_dir = _resolve(root, data_config["processed_directory"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    all_predictors = list(data_config["predictors"]["continuous"]) + list(data_config["predictors"]["categorical"])
    processed_path = processed_dir / "heart_disease.parquet"
    frame.to_parquet(processed_path, index=False)
    frame.to_csv(processed_dir / "heart_disease.csv", index=False)
    summary = _cohort_summary(frame)
    missingness = _missingness(frame, all_predictors)
    duplicates = frame.duplicated(subset=COLUMNS, keep=False)
    smd = _standardised_mean_differences(
        frame,
        list(data_config["predictors"]["continuous"]),
        list(data_config["predictors"]["categorical"]),
    )
    summary.to_csv(processed_dir / "cohort_summary.csv", index=False)
    missingness.to_csv(processed_dir / "missingness.csv", index=False)
    frame.loc[duplicates, ["patient_id", "cohort", *COLUMNS]].to_csv(
        processed_dir / "duplicate_rows.csv", index=False
    )
    smd.to_csv(processed_dir / "standardised_mean_differences.csv", index=False)
    maximum_missingness = missingness.groupby("predictor")["missing_fraction"].max()
    core_panel = [
        predictor for predictor in all_predictors
        if predictor in maximum_missingness
        and maximum_missingness[predictor] < float(data_config["core_missingness_max"])
    ]
    if not core_panel:
        raise ValueError("The prespecified missingness rule produced an empty core panel")
    data_sha = sha256_file(processed_path)
    panel_payload = {
        "frozen": True,
        "frozen_utc": utc_now(),
        "selection_rule": (
            "Available in all four cohorts and maximum cohort-specific missingness "
            f"< {data_config['core_missingness_max']:.2f}; no outcome associations used."
        ),
        "core": core_panel,
        "extended": all_predictors,
        "processed_data_sha256": data_sha,
        "config_sha256": config_hash(config),
    }
    with (processed_dir / "feature_panels.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(panel_payload, handle, sort_keys=False)
    payload = {
        **artifact_metadata(
            root=root, config_sha256=config_hash(config), data_sha256=data_sha,
            extra={"archive_sha256": sha256_file(archive)}
        ),
        "cohorts": [manifest.to_dict() for manifest in manifests],
        "rows_total": len(frame),
        "duplicate_feature_outcome_rows": int(duplicates.sum()),
        "core_feature_panel": core_panel,
        "extended_feature_panel": all_predictors,
        "domain_validation": "passed",
    }
    write_json(processed_dir / "audit_report.json", payload)
    return payload


def load_analysis_data(config: dict[str, Any], root: Path) -> pd.DataFrame:
    path = _resolve(root, config["data"]["processed_directory"]) / "heart_disease.parquet"
    if not path.exists():
        raise FileNotFoundError("Run `transport-selective audit-data` first")
    return pd.read_parquet(path)


def load_feature_panels(config: dict[str, Any], root: Path) -> dict[str, list[str]]:
    path = _resolve(root, config["data"]["processed_directory"]) / "feature_panels.yaml"
    if not path.exists():
        raise FileNotFoundError("Run `transport-selective audit-data` first")
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return {"core": list(payload["core"]), "extended": list(payload["extended"])}
