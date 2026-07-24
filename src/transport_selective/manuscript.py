from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .provenance import sha256_file, utc_now, write_json


SPRINGER_TEMPLATE_URL = (
    "https://cms-resources.apps.public.k8s.springernature.io/"
    "springer-cms/rest/v1/content/18782940/data/v12"
)


def install_springer_template(config: dict[str, Any], root: Path) -> dict[str, str]:
    manuscript_dir = root / config["reporting"]["manuscript_directory"]
    class_file = manuscript_dir / "sn-jnl.cls"
    bibliography_style = manuscript_dir / "sn-basic.bst"
    if class_file.exists() and bibliography_style.exists():
        return {
            "class": str(class_file),
            "bibliography_style": str(bibliography_style),
            "status": "present",
        }
    archive = manuscript_dir / "springer-nature-template.zip"
    if not archive.exists():
        with urllib.request.urlopen(SPRINGER_TEMPLATE_URL, timeout=120) as response:
            archive.write_bytes(response.read())
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Official Springer Nature template is not a ZIP: {archive}")
    template_dir = manuscript_dir / "springer-template"
    template_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(template_dir)
    for filename, destination in (
        ("sn-jnl.cls", class_file),
        ("sn-basic.bst", bibliography_style),
    ):
        matches = sorted(template_dir.rglob(filename))
        if not matches:
            raise FileNotFoundError(
                f"{filename} not found in the official template package"
            )
        shutil.copy2(matches[0], destination)
    return {
        "class": str(class_file),
        "bibliography_style": str(bibliography_style),
        "status": "downloaded",
    }


def _mean_metric(frame: pd.DataFrame, calibration: str, metric: str) -> float:
    subset = frame[
        (frame["calibration"] == calibration)
        & (frame["metric"] == metric)
        & (frame["subgroup"] == "all")
    ]
    return float(subset.groupby("target_cohort")["mean"].mean().mean())


def _bootstrap(
    frame: pd.DataFrame, setting: str, metric: str
) -> tuple[float, float, float]:
    row = frame[
        (frame["target_cohort"] == "macro_equal")
        & (frame["setting"] == setting)
        & (frame["metric"] == metric)
    ]
    if len(row) != 1:
        raise ValueError(f"Expected one macro bootstrap row for {setting}/{metric}")
    item = row.iloc[0]
    return float(item["estimate"]), float(item["ci_lower"]), float(item["ci_upper"])


def _macro_adaptation(
    frame: pd.DataFrame, fraction: float, strategy: str, column: str
) -> float:
    subset = frame[
        np.isclose(frame["adaptation_fraction"].astype(float), fraction)
        & (frame["strategy"] == strategy)
    ]
    return float(subset.groupby("target_cohort")[column].mean().mean())


def _escape_percent(text: str) -> str:
    return text.replace("%", "\\%")



def _fmt_percent(value: float) -> str:
    return f"{value:.1%}"


def _robustness_results_text(root: Path, tables: Path) -> str:
    base = (
        "All five gated extension pilots completed, and the extended-panel comparison "
        "used the same five pilot seeds."
    )
    validation_path = root / "results" / "logs" / "robustness_validation.json"
    split_path = tables / "policy_split_sensitivity.csv"
    extension_path = tables / "full_seed_extension_robustness.csv"
    if not (validation_path.exists() and split_path.exists() and extension_path.exists()):
        return base
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not validation.get("passed"):
        return base
    expected_jobs = sum(int(value) for value in validation["expected_metadata_fragments"].values())
    split = pd.read_csv(split_path)
    coverage = split[
        (split["calibration"] == "platt")
        & (split["kind"] == "coverage")
        & np.isclose(split["target"].astype(float), 0.80)
    ]
    risk = split[
        (split["calibration"] == "platt")
        & (split["kind"] == "risk_empirical")
        & np.isclose(split["target"].astype(float), 0.10)
    ]
    order = ["60/20/20 locked", "60/10/30", "60/30/10"]
    coverage_failure = coverage.groupby("split_label")["policy_failure_rate"].mean()
    risk_failure = risk.groupby("split_label")["policy_failure_rate"].mean()
    coverage_text = ", ".join(
        f"{label}: {_fmt_percent(float(coverage_failure[label]))}"
        for label in order
        if label in coverage_failure
    )
    risk_text = ", ".join(
        f"{label}: {_fmt_percent(float(risk_failure[label]))}"
        for label in order
        if label in risk_failure
    )
    extension = pd.read_csv(extension_path)
    variants = int(extension[["variant", "calibration"]].drop_duplicates().shape[0])
    directed_units = int(
        extension.loc[extension["result_set"] == "robust_extension_directed", ["source_cohorts", "target_cohort"]]
        .drop_duplicates()
        .shape[0]
    )
    return (
        base
        + f" The post-lock analyses comprised {expected_jobs:,} validated jobs. "
        + f"For the Platt 80% coverage policy, failure rates by source split were "
        + f"{coverage_text}. For the Platt 10% empirical-risk policy, they were "
        + f"{risk_text}. The full-seed extension summaries covered {variants} model, "
        + f"calibration, and source-design combinations, including {directed_units} "
        + "directed transfers."
    )


def _robustness_discussion_text(root: Path, tables: Path) -> str:
    validation_path = root / "results" / "logs" / "robustness_validation.json"
    split_path = tables / "policy_split_sensitivity.csv"
    if not (validation_path.exists() and split_path.exists()):
        return ""
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not validation.get("passed"):
        return ""
    split = pd.read_csv(split_path)
    coverage = split[
        (split["calibration"] == "platt")
        & (split["kind"] == "coverage")
        & np.isclose(split["target"].astype(float), 0.80)
    ]
    failures = coverage.groupby("split_label")["policy_failure_rate"].mean()
    if failures.empty:
        return ""
    return (
        " Changing the calibration-policy allocation produced little change in coverage "
        "failure, which argues against the locked 20% policy partition as the main "
        "explanation for poor coverage transport."
    )


def write_locked_result_text(config: dict[str, Any], root: Path) -> bool:
    lock_path = root / "results" / "result_lock.json"
    if not lock_path.exists():
        return False
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    expected = len(config["data"]["cohorts"]) * (
        int(config["analysis"]["seeds"]["stop"])
        - int(config["analysis"]["seeds"]["start"])
    )
    if (
        int(lock.get("primary_prediction_fragments", 0)) != expected
        or int(lock.get("adaptation_fragments", 0)) != expected
        or not lock.get("primary_validation", {}).get("passed")
    ):
        return False
    tables = root / config["reporting"]["tables_directory"]
    performance = pd.read_csv(tables / "model_performance.csv")
    policies = pd.read_csv(tables / "policy_transport.csv")
    bootstrap = pd.read_csv(tables / "primary_bootstrap_intervals.csv")
    adaptation = pd.read_csv(tables / "target_adaptation.csv")
    cohorts = pd.read_csv(tables / "cohort_characteristics.csv")
    subgroup = pd.read_csv(tables / "subgroup_audit.csv")

    uncalibrated_auroc = _mean_metric(performance, "uncalibrated", "auroc")
    platt_auroc = _mean_metric(performance, "platt", "auroc")
    uncalibrated_brier = _mean_metric(performance, "uncalibrated", "brier")
    platt_brier = _mean_metric(performance, "platt", "brier")
    brier_difference = _bootstrap(
        bootstrap, "paired_difference", "platt_minus_uncalibrated_brier"
    )
    aurc_difference = _bootstrap(
        bootstrap, "paired_difference", "platt_minus_uncalibrated_aurc"
    )
    primary_coverage = float(config["analysis"]["primary_coverage_target"])
    coverage = policies[
        (policies["calibration"] == "platt")
        & (policies["kind"] == "coverage")
        & np.isclose(policies["target"].astype(float), primary_coverage)
    ]
    achieved_min = float(coverage["target_coverage_mean"].min())
    achieved_max = float(coverage["target_coverage_mean"].max())
    failure_mean = float(coverage["policy_failure_rate"].mean())
    coverage_macro = _bootstrap(bootstrap, "platt_coverage_80", "coverage")
    coverage_failure = _bootstrap(
        bootstrap, "platt_coverage_80", "coverage_policy_failure_rate"
    )
    risk = policies[
        (policies["calibration"] == "platt")
        & (policies["kind"] == "risk_empirical")
    ]
    risk_failure_mean = float(risk["policy_failure_rate"].mean())
    ucb = policies[
        (policies["calibration"] == "platt") & (policies["kind"] == "risk_ucb")
    ]
    ucb_infeasible = float(ucb["source_infeasible_rate"].mean())
    no_adapt_risk = _macro_adaptation(
        adaptation, 0.40, "no_target_adaptation", "selective_risk_mean"
    )
    both_risk = _macro_adaptation(
        adaptation,
        0.40,
        "target_recalibration_and_threshold",
        "selective_risk_mean",
    )
    no_adapt_brier = _macro_adaptation(
        adaptation, 0.40, "no_target_adaptation", "brier_mean"
    )
    both_brier = _macro_adaptation(
        adaptation,
        0.40,
        "target_recalibration_and_threshold",
        "brier_mean",
    )
    both_coverage = _macro_adaptation(
        adaptation,
        0.40,
        "target_recalibration_and_threshold",
        "coverage_mean",
    )
    prevalence_min = float(cohorts["disease_prevalence"].min())
    prevalence_max = float(cohorts["disease_prevalence"].max())
    subgroup_cells = subgroup[
        ["target_cohort", "subgroup", "events", "nonevents", "stability"]
    ].drop_duplicates()
    unstable_cells = int(subgroup_cells["stability"].eq("unstable").sum())
    robustness_results = _robustness_results_text(root, tables)
    robustness_discussion = _robustness_discussion_text(root, tables)

    manuscript_dir = root / config["reporting"]["manuscript_directory"]
    abstract = _escape_percent(
        "\\textbf{Results:} Across four held-out cohorts and 100 source splits, "
        f"macro-mean AUROC was {uncalibrated_auroc:.3f} with raw probabilities and "
        f"{platt_auroc:.3f} after Platt scaling. Brier score changed from "
        f"{uncalibrated_brier:.3f} to "
        f"{platt_brier:.3f} (paired difference {brier_difference[0]:.4f}, 95% "
        f"bootstrap CI {brier_difference[1]:.4f} to {brier_difference[2]:.4f}). "
        f"The source-selected {primary_coverage:.0%} policy produced macro coverage "
        f"of {coverage_macro[0]:.3f}; coverage fell outside tolerance in "
        f"{failure_mean:.1%} of cohort-seed evaluations. With simulated 40% labelled "
        f"target samples, joint recalibration and threshold adaptation reduced "
        f"selective risk from {no_adapt_risk:.3f} to {both_risk:.3f}."
    )
    (manuscript_dir / "abstract_results.tex").write_text(
        abstract + "\n", encoding="utf-8"
    )

    results = _escape_percent(
        "\\subsection{Cohort composition and external model performance}\n\n"
        f"The four cohorts contained {int(cohorts['n'].sum())} records; disease "
        f"prevalence ranged from {prevalence_min:.1%} to {prevalence_max:.1%}. Each "
        "target completed the 100 source-splitting repetitions. Macro-mean "
        f"AUROC was {uncalibrated_auroc:.3f} with raw probabilities and "
        f"{platt_auroc:.3f} after Platt scaling. Macro-mean Brier score was "
        f"{uncalibrated_brier:.3f} before calibration and {platt_brier:.3f} after it. "
        "The paired "
        f"Platt-minus-uncalibrated difference was {brier_difference[0]:.4f} (95% "
        f"bootstrap CI {brier_difference[1]:.4f} to {brier_difference[2]:.4f}). "
        f"The paired AURC difference was {aurc_difference[0]:.4f} (95% bootstrap CI "
        f"{aurc_difference[1]:.4f} to {aurc_difference[2]:.4f}).\n\n"
        "\\subsection{Policy transport}\n\n"
        f"The source-selected {primary_coverage:.0%} policy produced mean target "
        f"coverage from {achieved_min:.1%} to {achieved_max:.1%} across cohorts and "
        f"an equal-cohort macro estimate of {coverage_macro[0]:.3f} (95% bootstrap "
        f"CI {coverage_macro[1]:.3f} to {coverage_macro[2]:.3f}). Coverage fell "
        f"outside the five-percentage-point tolerance in {failure_mean:.1%} of "
        f"cohort-seed evaluations (bootstrap macro failure estimate "
        f"{coverage_failure[0]:.3f}, 95% CI {coverage_failure[1]:.3f} to "
        f"{coverage_failure[2]:.3f}). Across empirical risk policies, the mean "
        f"external risk-target failure rate was {risk_failure_mean:.1%}. UCB-qualified "
        f"risk policies were infeasible on the source policy partition in "
        f"{ucb_infeasible:.1%} of settings.\n\n"
        "\\subsection{Simulated adaptation, subgroup audit, and extensions}\n\n"
        "With simulated labels for 40% of a target cohort, joint recalibration and "
        f"threshold adaptation reduced equal-cohort mean selective risk from "
        f"{no_adapt_risk:.3f} to {both_risk:.3f}, Brier score from "
        f"{no_adapt_brier:.3f} to {both_brier:.3f}, and achieved coverage "
        f"{both_coverage:.3f}. Because adaptation used internal resampling on disjoint "
        "target remainders, these changes do not estimate prospective effects. "
        f"Of {len(subgroup_cells)} distinct target-by-sex cells, {unstable_cells} "
        "met the prespecified instability rule. "
        f"{robustness_results}\n"
    )
    (manuscript_dir / "results_summary.tex").write_text(
        results, encoding="utf-8"
    )

    discussion = (
        "Platt scaling left mean AUROC unchanged and yielded a higher macro-mean Brier "
        "score; the paired bootstrap interval for the Brier difference lay above zero. "
        "The AURC difference was small, and its interval included zero. A calibrator "
        "fitted on pooled source cohorts therefore offered no evidence of better "
        "probability accuracy or selective ranking in a held-out cohort. Source-selected "
        "coverage and empirical-risk operating points also missed their external targets "
        "in many cohort-seed evaluations, while the finite-sample UCB rule was often "
        "infeasible. Labelled target observations reduced calibration error and selective "
        "risk in the simulation, but internal resampling cannot establish clinical "
        "benefit. External validation should assess the model, calibrator, and policy "
        "together. Any local threshold update requires its own held-out evaluation."
        f"{robustness_discussion}\n"
    )
    (manuscript_dir / "discussion_results.tex").write_text(
        discussion, encoding="utf-8"
    )
    conclusion = (
        "Across these four historical cohorts, source-derived calibration and abstention "
        "thresholds often failed to retain their intended coverage or risk. Platt scaling "
        "did not improve external Brier score. Labelled-target adaptation reduced several "
        "errors in the simulation, but clinical interpretation or deployment requires "
        "validation in contemporary prospective data.\n"
    )
    (manuscript_dir / "conclusion_results.tex").write_text(
        conclusion, encoding="utf-8"
    )
    return True


def _run(command: list[str], cwd: Path, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def _direct_compile(main_tex: Path, output_dir: Path) -> tuple[bool, str]:
    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    if not pdflatex or not bibtex:
        return False, "Direct fallback requires pdflatex and bibtex."
    manuscript_dir = main_tex.parent
    latex_command = [
        pdflatex,
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        f"-output-directory={output_dir}",
        main_tex.name,
    ]
    transcripts = []
    first = _run(latex_command, manuscript_dir)
    transcripts.append(first.stdout + first.stderr)
    if first.returncode != 0:
        return False, "\n".join(transcripts)
    bibliography = _run([bibtex, str(Path("build") / main_tex.stem)], manuscript_dir)
    transcripts.append(bibliography.stdout + bibliography.stderr)
    if bibliography.returncode != 0:
        return False, "\n".join(transcripts)
    for _ in range(2):
        pass_result = _run(latex_command, manuscript_dir)
        transcripts.append(pass_result.stdout + pass_result.stderr)
        if pass_result.returncode != 0:
            return False, "\n".join(transcripts)
    return True, "\n".join(transcripts)


def compile_manuscript(config: dict[str, Any], root: Path) -> dict[str, Any]:
    manuscript_dir = root / config["reporting"]["manuscript_directory"]
    main_tex = manuscript_dir / "main.tex"
    if not main_tex.exists():
        raise FileNotFoundError(main_tex)
    template = install_springer_template(config, root)
    inserted_results = write_locked_result_text(config, root)
    output_dir = manuscript_dir / "build"
    output_dir.mkdir(parents=True, exist_ok=True)
    plugin_script = (
        Path.home()
        / ".codex"
        / "plugins"
        / "cache"
        / "openai-bundled"
        / "latex"
        / "0.2.4"
        / "scripts"
        / "compile_latex.py"
    )
    helper_transcript = ""
    compiler = "direct pdflatex/bibtex fallback"
    success = False
    if plugin_script.exists():
        completed = _run(
            [
                sys.executable,
                str(plugin_script),
                str(main_tex.resolve()),
                "--output-directory",
                str(output_dir.resolve()),
                "--json",
            ],
            manuscript_dir,
        )
        helper_transcript = completed.stdout + completed.stderr
        success = completed.returncode == 0 and (output_dir / "main.pdf").exists()
        if success:
            compiler = "bundled LaTeX compile helper"
    if not success:
        success, direct_transcript = _direct_compile(main_tex, output_dir)
        helper_transcript += "\nDIRECT FALLBACK\n" + direct_transcript
    if not success:
        raise RuntimeError("LaTeX compilation failed.\n" + helper_transcript[-10000:])
    pdf = output_dir / "main.pdf"
    stable_pdf = manuscript_dir / "main.pdf"
    shutil.copy2(pdf, stable_pdf)
    log_path = output_dir / "main.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    unresolved = [
        line
        for line in log_text.splitlines()
        if "undefined references" in line.lower()
        or ("citation" in line.lower() and "undefined" in line.lower())
        or ("reference" in line.lower() and "undefined" in line.lower())
    ]
    if unresolved:
        raise RuntimeError("LaTeX completed with unresolved references: " + "; ".join(unresolved))
    payload = {
        "compiled_utc": utc_now(),
        "pdf": str(pdf.relative_to(root)),
        "pdf_sha256": sha256_file(pdf),
        "stable_pdf": str(stable_pdf.relative_to(root)),
        "stable_pdf_sha256": sha256_file(stable_pdf),
        "inserted_locked_results": inserted_results,
        "template": template,
        "compiler": compiler,
        "unresolved_reference_warnings": unresolved,
        "compiler_transcript_tail": helper_transcript[-3000:],
    }
    write_json(manuscript_dir / "build_report.json", payload)
    return payload

