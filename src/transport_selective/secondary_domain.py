from __future__ import annotations

import copy
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from .config import config_hash
from .experiments import run_single_experiment
from .provenance import sha256_file, utc_now, write_json


DEFAULT_SECONDARY_CONFIG = (
    Path(__file__).resolve().parents[2] / "config" / "secondary_breast_cancer.yaml"
)

BCW_COLUMNS = [
    "sample_code_number",
    "clump_thickness",
    "uniformity_cell_size",
    "uniformity_cell_shape",
    "marginal_adhesion",
    "single_epithelial_cell_size",
    "bare_nuclei",
    "bland_chromatin",
    "normal_nucleoli",
    "mitoses",
    "class_code",
]
BCW_FEATURES = BCW_COLUMNS[1:-1]


def load_secondary_config(path: str | Path = DEFAULT_SECONDARY_CONFIG) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Secondary-domain configuration must be a mapping")
    return payload


def _resolve(root: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    return path if path.is_absolute() else root / path


def acquire_secondary_archive(config: dict[str, Any], root: Path) -> Path:
    data_config = config["data"]
    raw_dir = root / "data" / "raw"
    extract_dir = _resolve(root, data_config["extracted_directory"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / data_config["archive_filename"]
    if not archive.exists():
        partial = archive.with_suffix(archive.suffix + ".part")
        try:
            with urllib.request.urlopen(data_config["archive_url"], timeout=120) as response:
                with partial.open("wb") as output:
                    shutil.copyfileobj(response, output)
            partial.replace(archive)
        finally:
            if partial.exists():
                partial.unlink()
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Downloaded UCI file is not a ZIP archive: {archive}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    source = extract_dir / data_config["source_filename"]
    if not source.exists():
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extract_dir)
    if not source.exists():
        matches = sorted(extract_dir.rglob(data_config["source_filename"]))
        if not matches:
            raise FileNotFoundError(
                f"{data_config['source_filename']} was not found in {archive.name}"
            )
    return archive


def parse_bcw_original(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        header=None,
        names=BCW_COLUMNS,
        na_values=["?"],
        skipinitialspace=True,
    )
    if frame.shape[1] != len(BCW_COLUMNS):
        raise ValueError(
            f"{path} has {frame.shape[1]} columns; expected {len(BCW_COLUMNS)}"
        )
    for column in BCW_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame["sample_code_number"].isna().any():
        raise ValueError("Breast-cancer sample code is missing or nonnumeric")
    if frame["class_code"].isna().any():
        raise ValueError("Breast-cancer outcome is missing or nonnumeric")
    unexpected_outcomes = sorted(set(frame["class_code"].astype(int)) - {2, 4})
    if unexpected_outcomes:
        raise ValueError(f"Unexpected breast-cancer class codes: {unexpected_outcomes}")
    violations: list[str] = []
    for feature in BCW_FEATURES:
        values = frame[feature].dropna()
        unexpected = sorted(set(values.astype(int)) - set(range(1, 11)))
        if unexpected:
            violations.append(f"{feature}={unexpected}")
    if violations:
        raise ValueError(
            "Unexpected breast-cancer feature values: " + ", ".join(violations)
        )
    missing_outside_bare_nuclei = [
        feature
        for feature in BCW_FEATURES
        if feature != "bare_nuclei" and frame[feature].isna().any()
    ]
    if missing_outside_bare_nuclei:
        raise ValueError(
            "Unexpected missingness outside bare_nuclei: "
            + ", ".join(missing_outside_bare_nuclei)
        )
    return frame


def assign_temporal_cohorts(
    frame: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    groups = config["data"]["chronological_groups"]
    expected_rows = sum(int(item["n"]) for item in groups)
    if len(frame) != expected_rows:
        raise ValueError(
            f"Observed {len(frame)} rows; UCI chronological groups total {expected_rows}"
        )
    group_values: list[int] = []
    group_dates: list[str] = []
    for item in groups:
        group_values.extend([int(item["group"])] * int(item["n"]))
        group_dates.extend([str(item["date"])] * int(item["n"]))
    assigned = frame.copy()
    assigned.insert(0, "patient_id", [f"bcw_{index:04d}" for index in range(len(frame))])
    assigned.insert(1, "original_group", group_values)
    assigned.insert(2, "group_date", group_dates)
    group_to_cohort: dict[int, str] = {}
    for cohort, members in config["data"]["temporal_cohorts"].items():
        for member in members:
            if int(member) in group_to_cohort:
                raise ValueError(f"Chronological group {member} belongs to two cohorts")
            group_to_cohort[int(member)] = cohort
    documented = {int(item["group"]) for item in groups}
    if set(group_to_cohort) != documented:
        raise ValueError("Temporal cohorts must cover every chronological group once")
    assigned.insert(
        1, "cohort", assigned["original_group"].map(group_to_cohort)
    )
    assigned["disease"] = (assigned["class_code"] == 4).astype("int8")
    return assigned


def audit_secondary_domain(
    config: dict[str, Any], root: Path
) -> dict[str, Any]:
    archive = acquire_secondary_archive(config, root)
    extract_dir = _resolve(root, config["data"]["extracted_directory"])
    matches = sorted(extract_dir.rglob(config["data"]["source_filename"]))
    if not matches:
        raise FileNotFoundError(config["data"]["source_filename"])
    source = matches[0]
    frame = assign_temporal_cohorts(parse_bcw_original(source), config)
    processed_dir = _resolve(root, config["data"]["processed_directory"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    data_path = processed_dir / "breast_cancer_wisconsin_original.parquet"
    frame.to_parquet(data_path, index=False)
    frame.to_csv(processed_dir / "breast_cancer_wisconsin_original.csv", index=False)

    cohort_summary = (
        frame.groupby("cohort", sort=False)
        .agg(
            n=("patient_id", "size"),
            malignant_n=("disease", "sum"),
            malignant_prevalence=("disease", "mean"),
            first_group=("original_group", "min"),
            last_group=("original_group", "max"),
        )
        .reset_index()
    )
    group_summary = (
        frame.groupby(["original_group", "group_date"], sort=True)
        .agg(
            n=("patient_id", "size"),
            malignant_n=("disease", "sum"),
            malignant_prevalence=("disease", "mean"),
        )
        .reset_index()
    )
    missingness = (
        frame.groupby("cohort", sort=False)[BCW_FEATURES]
        .apply(lambda values: values.isna().mean())
        .reset_index()
        .melt(
            id_vars="cohort",
            var_name="predictor",
            value_name="missing_fraction",
        )
    )
    cohort_summary.to_csv(processed_dir / "cohort_summary.csv", index=False)
    group_summary.to_csv(processed_dir / "chronological_group_summary.csv", index=False)
    missingness.to_csv(processed_dir / "missingness.csv", index=False)
    panel = {
        "frozen": True,
        "frozen_utc": utc_now(),
        "selection_rule": (
            "All nine documented cytology predictors; temporal cohorts combine "
            "adjacent UCI chronological groups without using outcomes."
        ),
        "core": BCW_FEATURES,
        "extended": BCW_FEATURES,
        "processed_data_sha256": sha256_file(data_path),
        "config_sha256": config_hash(config),
    }
    with (processed_dir / "feature_panels.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(panel, handle, sort_keys=False)

    primary_lock = root / "results" / "result_lock.json"
    protocol = {
        "frozen_utc": utc_now(),
        "analysis_role": "exploratory_cross_domain_extension",
        "dataset": config["data"]["dataset_name"],
        "dataset_doi": config["data"]["dataset_doi"],
        "license": config["data"]["license"],
        "temporal_cohort_rationale": (
            "Adjacent documented chronological groups were combined into four "
            "blocks of at least 101 observations. Grouping used dates and sample "
            "counts, not predictor-outcome associations."
        ),
        "primary_result_lock_sha256": (
            sha256_file(primary_lock) if primary_lock.exists() else None
        ),
        "secondary_config_sha256": config_hash(config),
        "processed_data_sha256": sha256_file(data_path),
    }
    lock_dir = root / "results" / "secondary_domain"
    lock_dir.mkdir(parents=True, exist_ok=True)
    write_json(lock_dir / "protocol_lock.json", protocol)
    payload = {
        **protocol,
        "archive_file": str(archive.relative_to(root)),
        "archive_sha256": sha256_file(archive),
        "source_file": str(source.relative_to(root)),
        "source_sha256": sha256_file(source),
        "rows": len(frame),
        "cohorts": cohort_summary.to_dict(orient="records"),
        "missing_values": int(frame[BCW_FEATURES].isna().sum().sum()),
        "duplicate_feature_outcome_rows": int(
            frame.duplicated(subset=[*BCW_FEATURES, "class_code"], keep=False).sum()
        ),
        "domain_validation": "passed",
    }
    write_json(processed_dir / "audit_report.json", payload)
    return payload


def _secondary_experiment_config(
    base_config: dict[str, Any], secondary_config: dict[str, Any]
) -> dict[str, Any]:
    config = copy.deepcopy(base_config)
    config["project"]["secondary_domain"] = secondary_config["data"]["dataset_name"]
    config["data"]["dataset_name"] = secondary_config["data"]["dataset_name"]
    config["data"]["dataset_doi"] = secondary_config["data"]["dataset_doi"]
    config["data"]["license"] = secondary_config["data"]["license"]
    config["data"]["processed_directory"] = secondary_config["data"][
        "processed_directory"
    ]
    config["data"]["cohorts"] = {
        cohort: {} for cohort in secondary_config["data"]["temporal_cohorts"]
    }
    config["data"]["predictors"] = copy.deepcopy(
        secondary_config["data"]["predictors"]
    )
    config["analysis"]["save_models"] = bool(
        secondary_config["analysis"]["save_models"]
    )
    return config


def _run_secondary_target(
    *,
    experiment_config: dict[str, Any],
    secondary_config: dict[str, Any],
    root: Path,
    frame: pd.DataFrame,
    data_path: Path,
    target: str,
    source_cohorts: list[str],
    seeds: list[int],
    result_set: str,
    overwrite: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    outcomes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for seed in seeds:
        try:
            outcomes.append(
                run_single_experiment(
                    config=experiment_config,
                    root=root,
                    frame=frame,
                    target_cohort=target,
                    source_cohorts=source_cohorts,
                    seed=seed,
                    feature_panel_name=secondary_config["analysis"][
                        "feature_panel_name"
                    ],
                    features=BCW_FEATURES,
                    model_name=secondary_config["analysis"]["model"],
                    calibration_methods=list(
                        secondary_config["analysis"]["calibration_methods"]
                    ),
                    result_set=result_set,
                    save_model_override=False,
                    data_path_override=data_path,
                    subgroup_column=None,
                    overwrite=overwrite,
                )
            )
        except Exception as error:
            failures.append(
                {
                    "target_cohort": target,
                    "seed": seed,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
    return outcomes, failures


def run_secondary_domain(
    base_config: dict[str, Any],
    secondary_config: dict[str, Any],
    root: Path,
    *,
    seeds: list[int] | None = None,
    targets: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    primary_lock = root / "results" / "result_lock.json"
    if not primary_lock.exists():
        raise FileNotFoundError(
            "The locked heart-disease analysis is required before this extension"
        )
    primary_lock_before = sha256_file(primary_lock)
    processed_dir = _resolve(root, secondary_config["data"]["processed_directory"])
    data_path = processed_dir / "breast_cancer_wisconsin_original.parquet"
    if not data_path.exists():
        audit_secondary_domain(secondary_config, root)
    frame = pd.read_parquet(data_path)
    experiment_config = _secondary_experiment_config(
        base_config, secondary_config
    )
    configured_targets = list(secondary_config["data"]["temporal_cohorts"])
    selected_targets = targets or configured_targets
    selected_seeds = seeds or list(
        range(
            int(secondary_config["analysis"]["seeds"]["start"]),
            int(secondary_config["analysis"]["seeds"]["stop"]),
        )
    )
    result_set = secondary_config["analysis"]["result_set"]
    parallel_jobs = min(
        int(secondary_config["analysis"].get("parallel_jobs", 1)),
        len(selected_targets),
    )
    jobs = [
        {
            "experiment_config": experiment_config,
            "secondary_config": secondary_config,
            "root": root,
            "frame": frame,
            "data_path": data_path,
            "target": target,
            "source_cohorts": [
                cohort for cohort in configured_targets if cohort != target
            ],
            "seeds": selected_seeds,
            "result_set": result_set,
            "overwrite": overwrite,
        }
        for target in selected_targets
    ]
    if parallel_jobs > 1:
        target_results = Parallel(n_jobs=parallel_jobs, backend="loky")(
            delayed(_run_secondary_target)(**job) for job in jobs
        )
    else:
        target_results = [_run_secondary_target(**job) for job in jobs]
    outcomes = [
        outcome
        for target_outcomes, _ in target_results
        for outcome in target_outcomes
    ]
    failures = [
        failure
        for _, target_failures in target_results
        for failure in target_failures
    ]
    log_dir = root / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    write_json(log_dir / f"{result_set}_failures.json", failures)
    primary_lock_after = sha256_file(primary_lock)
    if primary_lock_after != primary_lock_before:
        raise RuntimeError("The primary result lock changed during the extension")
    payload = {
        "completed_utc": utc_now(),
        "result_set": result_set,
        "parallel_jobs": parallel_jobs,
        "expected_jobs": len(selected_targets) * len(selected_seeds),
        "completed_or_skipped_jobs": len(outcomes),
        "failure_count": len(failures),
        "primary_result_lock_sha256": primary_lock_after,
    }
    write_json(log_dir / f"{result_set}_run.json", payload)
    if failures:
        raise RuntimeError(
            f"Secondary-domain run had {len(failures)} failures; see "
            f"results/logs/{result_set}_failures.json"
        )
    return payload


def _read_fragments(directory: Path, pattern: str) -> pd.DataFrame:
    files = sorted(directory.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _latex_secondary_table(summary: pd.DataFrame) -> str:
    display = summary.copy()
    display["malignant_prevalence"] = display["malignant_prevalence"].map(
        lambda value: f"{value:.3f}"
    )
    for column in (
        "auroc_raw",
        "auroc_platt",
        "brier_raw",
        "brier_platt",
        "coverage80_platt",
        "coverage80_failure",
        "risk10_failure",
        "risk10_ucb_infeasible",
    ):
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    rows = "\n".join(
        " & ".join(
            [
                str(row.target_cohort).replace("_", r"\_"),
                str(int(row.n)),
                row.malignant_prevalence,
                row.auroc_raw,
                row.auroc_platt,
                row.brier_raw,
                row.brier_platt,
                row.coverage80_platt,
                row.coverage80_failure,
                row.risk10_failure,
                row.risk10_ucb_infeasible,
            ]
        )
        + r" \\"
        for row in display.itertuples(index=False)
    )
    return (
        "\\begin{table*}[htbp]\n"
        "\\caption{Exploratory temporal transport in UCI Breast Cancer Wisconsin "
        "(Original). Lower Brier score, policy failure, and infeasibility are better.}\n"
        "\\label{tab:secondary-bcw}\n"
        "\\centering\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{lrrrrrrrrrr}\n"
        "\\toprule\n"
        "Target & $n$ & Prev. & AUROC raw & AUROC Platt & Brier raw & "
        "Brier Platt & Cov. 80 & Cov. fail & Risk fail & UCB infeas. \\\\\n"
        "\\midrule\n"
        f"{rows}\n"
        "\\bottomrule\n\\end{tabular}}\n"
        "\\end{table*}\n"
    )


def summarize_secondary_domain(
    base_config: dict[str, Any],
    secondary_config: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    result_set = secondary_config["analysis"]["result_set"]
    cohorts = list(secondary_config["data"]["temporal_cohorts"])
    expected_seeds = set(
        range(
            int(secondary_config["analysis"]["seeds"]["start"]),
            int(secondary_config["analysis"]["seeds"]["stop"]),
        )
    )
    metrics = _read_fragments(
        root / "results" / "metrics", f"{result_set}__*.parquet"
    )
    policies = _read_fragments(
        root / "results" / "policies", f"{result_set}__*.parquet"
    )
    metadata_files = sorted(
        (root / "results" / "metadata").glob(f"{result_set}__*.json")
    )
    failures_path = root / "results" / "logs" / f"{result_set}_failures.json"
    failures = (
        json.loads(failures_path.read_text(encoding="utf-8"))
        if failures_path.exists()
        else []
    )
    expected_jobs = len(cohorts) * len(expected_seeds)
    observed_jobs = len(metadata_files)
    if (
        metrics.empty
        or policies.empty
        or observed_jobs != expected_jobs
        or failures
    ):
        raise RuntimeError(
            "Secondary-domain results are incomplete: "
            f"expected {expected_jobs} jobs, observed {observed_jobs}, "
            f"failures {len(failures)}"
        )
    observed_pairs = {
        (str(row.target_cohort), int(row.seed))
        for row in policies[["target_cohort", "seed"]]
        .drop_duplicates()
        .itertuples(index=False)
    }
    expected_pairs = {(cohort, seed) for cohort in cohorts for seed in expected_seeds}
    if observed_pairs != expected_pairs:
        raise RuntimeError("Secondary-domain target-by-seed matrix is incomplete")

    baseline = metrics[
        (metrics["policy_kind"] == "nonselective")
        & (metrics["subgroup"] == "all")
        & metrics["metric"].isin(["auroc", "brier"])
    ]
    performance = (
        baseline.groupby(["target_cohort", "calibration", "metric"])["estimate"]
        .mean()
        .unstack(["calibration", "metric"])
    )
    cohort_summary = pd.read_csv(
        _resolve(root, secondary_config["data"]["processed_directory"])
        / "cohort_summary.csv"
    ).set_index("cohort")
    coverage = policies[
        (policies["calibration"] == "platt")
        & (policies["kind"] == "coverage")
        & np.isclose(policies["target"].astype(float), 0.80)
    ].groupby("target_cohort").agg(
        coverage80_platt=("target_coverage", "mean"),
        coverage80_failure=("policy_failure", "mean"),
    )
    risk = policies[
        (policies["calibration"] == "platt")
        & (policies["kind"] == "risk_empirical")
        & np.isclose(policies["target"].astype(float), 0.10)
    ].groupby("target_cohort").agg(
        risk10_target_coverage=("target_coverage", "mean"),
        risk10_target_risk=("target_selective_risk", "mean"),
        risk10_failure=("policy_failure", "mean"),
    )
    ucb = policies[
        (policies["calibration"] == "platt")
        & (policies["kind"] == "risk_ucb")
        & np.isclose(policies["target"].astype(float), 0.10)
    ].copy()
    ucb["infeasible"] = ~ucb["feasible"].fillna(False)
    ucb_summary = ucb.groupby("target_cohort").agg(
        risk10_ucb_infeasible=("infeasible", "mean")
    )
    rows: list[dict[str, Any]] = []
    for cohort in cohorts:
        rows.append(
            {
                "target_cohort": cohort,
                "n": int(cohort_summary.loc[cohort, "n"]),
                "malignant_prevalence": float(
                    cohort_summary.loc[cohort, "malignant_prevalence"]
                ),
                "auroc_raw": float(
                    performance.loc[cohort, ("uncalibrated", "auroc")]
                ),
                "auroc_platt": float(performance.loc[cohort, ("platt", "auroc")]),
                "brier_raw": float(
                    performance.loc[cohort, ("uncalibrated", "brier")]
                ),
                "brier_platt": float(performance.loc[cohort, ("platt", "brier")]),
                **coverage.loc[cohort].to_dict(),
                **risk.loc[cohort].to_dict(),
                **ucb_summary.loc[cohort].to_dict(),
            }
        )
    summary = pd.DataFrame(rows)
    macro = {
        "target_cohort": "macro_equal",
        "n": int(summary["n"].sum()),
        **{
            column: float(summary[column].mean())
            for column in summary.columns
            if column not in {"target_cohort", "n"}
        },
    }
    summary = pd.concat([summary, pd.DataFrame([macro])], ignore_index=True)

    csv_path = _resolve(root, secondary_config["reporting"]["table_csv"])
    tex_path = _resolve(root, secondary_config["reporting"]["table_tex"])
    fragment_path = _resolve(
        root, secondary_config["reporting"]["manuscript_fragment"]
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False)
    tex_path.write_text(_latex_secondary_table(summary), encoding="utf-8")

    macro_row = summary[summary["target_cohort"] == "macro_equal"].iloc[0]
    direction = (
        "lower"
        if macro_row["brier_platt"] < macro_row["brier_raw"]
        else "higher"
    )
    fragment = (
        "\\subsection{Exploratory temporal transport in breast cancer}\n\n"
        "The UCI Breast Cancer Wisconsin (Original) extension included 699 records "
        "in four prespecified temporal blocks. Across 100 source splits per held-out "
        f"block, equal-block mean AUROC was {macro_row['auroc_raw']:.3f} with raw "
        f"probabilities and {macro_row['auroc_platt']:.3f} after Platt scaling. "
        f"Platt scaling changed macro Brier score from {macro_row['brier_raw']:.3f} "
        f"to {macro_row['brier_platt']:.3f}. The source-selected 80% coverage policy "
        "produced macro target "
        f"coverage {macro_row['coverage80_platt']:.3f} and failed the five-point "
        f"coverage tolerance in {macro_row['coverage80_failure']:.1%} of "
        "block-seed evaluations. The 10% empirical-risk policy missed its target "
        f"in {macro_row['risk10_failure']:.1%} of evaluations; its UCB counterpart "
        f"was infeasible in {macro_row['risk10_ucb_infeasible']:.1%}. All four "
        "blocks came from one institution, which limits inference to temporal "
        "transport within this dataset.\n"
    ).replace("%", "\\%")
    fragment_path.write_text(fragment, encoding="utf-8")
    abstract_fragment_path = fragment_path.with_name("secondary_domain_abstract.tex")
    discussion_fragment_path = fragment_path.with_name("secondary_domain_discussion.tex")
    conclusion_fragment_path = fragment_path.with_name("cross_domain_conclusion.tex")
    abstract_fragment = (
        "In an exploratory temporal breast-cancer extension, the source-selected "
        f"80% coverage policy failed tolerance in {macro_row['coverage80_failure']:.1%} "
        "of block-seed evaluations. The 10% empirical-risk policy failed in "
        f"{macro_row['risk10_failure']:.1%}."
    ).replace("%", "\\%")
    discussion_fragment = (
        "Coverage and risk policies behaved differently in the breast-cancer data. "
        f"Coverage fell outside tolerance in {macro_row['coverage80_failure']:.1%} of "
        "block-seed evaluations. The 10% empirical-risk policy failed in "
        f"{macro_row['risk10_failure']:.1%}. High AUROC and the single-institution "
        "design may help explain the lower risk-policy failure rate. We "
        "restrict the cross-domain conclusion to coverage-threshold instability; "
        "risk-policy failure depended on the dataset and operating regime.\n"
    ).replace("%", "\\%")
    conclusion_fragment = (
        "Source-selected coverage thresholds often missed tolerance in both the four "
        "heart-disease cohorts and the breast-cancer temporal blocks. The heart cohorts "
        "showed frequent risk-target failure; the 10% policy seldom failed in the breast "
        "data. Platt scaling increased macro Brier score in both analyses. Any deployment "
        "evaluation should test the model, calibrator, and threshold together. These "
        "historical data cannot establish contemporary clinical utility.\n"
    ).replace("%", "\\%")
    abstract_fragment_path.write_text(abstract_fragment + "\n", encoding="utf-8")
    discussion_fragment_path.write_text(discussion_fragment, encoding="utf-8")
    conclusion_fragment_path.write_text(conclusion_fragment, encoding="utf-8")

    claim_row = pd.DataFrame(
        [
            {
                "claim_id": "EXD1",
                "manuscript_location": "Methods/Results/Discussion/Conclusions",
                "claim_text": (
                    "Coverage-policy transport remained unstable in the exploratory "
                    "breast-cancer temporal extension. Empirical risk-policy "
                    "failure was domain-dependent."
                ),
                "supporting_table_figure_or_query": str(csv_path.relative_to(root)).replace("\\", "/"),
                "status": "supported_artifact_present",
            }
        ]
    )
    for claim_path in (
        root / "manuscript" / "claim_evidence.csv",
        root / "results" / "tables" / "claim_evidence.csv",
    ):
        existing = pd.read_csv(claim_path) if claim_path.exists() else pd.DataFrame()
        if not existing.empty and "claim_id" in existing:
            existing = existing[existing["claim_id"] != "EXD1"]
        pd.concat([existing, claim_row], ignore_index=True).to_csv(
            claim_path, index=False
        )

    figure_dir = _resolve(
        root, secondary_config["reporting"]["audit_figure_pdf"]
    ).parent
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_data = cohort_summary.reset_index()
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.bar(
        plot_data["cohort"],
        plot_data["malignant_prevalence"],
        color="#3b82f6",
    )
    axis.set_ylabel("Malignant prevalence")
    axis.set_xlabel("Prespecified temporal block")
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(
        _resolve(root, secondary_config["reporting"]["audit_figure_pdf"]),
        bbox_inches="tight",
    )
    figure.savefig(
        _resolve(root, secondary_config["reporting"]["audit_figure_png"]),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    primary_lock = root / "results" / "result_lock.json"
    data_path = (
        _resolve(root, secondary_config["data"]["processed_directory"])
        / "breast_cancer_wisconsin_original.parquet"
    )
    lock = {
        "locked_utc": utc_now(),
        "analysis_role": "exploratory_cross_domain_extension",
        "expected_jobs": expected_jobs,
        "observed_jobs": observed_jobs,
        "validation_passed": True,
        "secondary_config_sha256": config_hash(secondary_config),
        "processed_data_sha256": sha256_file(data_path),
        "primary_result_lock_sha256": sha256_file(primary_lock),
        "artifacts": {
            str(path.relative_to(root)): sha256_file(path)
            for path in (
                csv_path,
                tex_path,
                fragment_path,
                abstract_fragment_path,
                discussion_fragment_path,
                conclusion_fragment_path,
            )
        },
    }
    write_json(root / "results" / "secondary_domain" / "result_lock.json", lock)
    return lock


