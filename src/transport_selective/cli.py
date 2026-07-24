from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adaptation import run_adaptation
from .audits import finalize_subgroup_audit
from .compact_tables import compact_publication_tables
from .config import DEFAULT_CONFIG, configured_seeds, load_config, project_root
from .data import audit_data
from .experiments import run_experiments
from .extension_reporting import finalize_feature_panel_sensitivity
from .extensions import run_extensions
from .manuscript import compile_manuscript
from .protocol import freeze_protocol
from .reporting import summarize_results
from .robustness import (
    DEFAULT_ROBUSTNESS_CONFIG,
    run_robustness,
    summarize_robustness,
)
from .secondary_domain import (
    DEFAULT_SECONDARY_CONFIG,
    audit_secondary_domain,
    load_secondary_config,
    run_secondary_domain,
    summarize_secondary_domain,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transport-selective",
        description=(
            "Reproducible calibrated selective-prediction transportability study."
        ),
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG), help="Path to the analysis YAML file."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("audit-data", help="Acquire, harmonise, and audit UCI cohorts.")
    subcommands.add_parser("freeze-protocol", help="Freeze configuration and audit checksums.")
    primary = subcommands.add_parser(
        "run-primary", help="Run leave-one-cohort-out experiments."
    )
    primary.add_argument("--seeds", nargs="+", type=int)
    primary.add_argument("--targets", nargs="+")
    primary.add_argument("--overwrite", action="store_true")
    adaptation = subcommands.add_parser(
        "run-adaptation", help="Run simulated target-cohort adaptation."
    )
    adaptation.add_argument("--seeds", nargs="+", type=int)
    adaptation.add_argument("--targets", nargs="+")
    adaptation.add_argument("--overwrite", action="store_true")
    extensions = subcommands.add_parser(
        "run-extensions", help="Evaluate the gate and run extension pilots."
    )
    extensions.add_argument("--overwrite", action="store_true")
    robustness = subcommands.add_parser(
        "run-robustness", help="Run post-lock robustness experiments."
    )
    robustness.add_argument(
        "--robustness-config",
        default=str(DEFAULT_ROBUSTNESS_CONFIG),
        help="Path to the robustness YAML file.",
    )
    robustness.add_argument("--overwrite", action="store_true")
    robustness_summary = subcommands.add_parser(
        "summarize-robustness",
        help="Validate and summarize post-lock robustness experiments.",
    )
    robustness_summary.add_argument(
        "--robustness-config",
        default=str(DEFAULT_ROBUSTNESS_CONFIG),
        help="Path to the robustness YAML file.",
    )
    subcommands.add_parser("summarize", help="Generate tables, figures, and result lock.")
    subcommands.add_parser(
        "build-manuscript",
        help="Install the official template and compile the manuscript.",
    )
    secondary_audit = subcommands.add_parser(
        "audit-secondary-domain",
        help="Acquire and audit the UCI breast-cancer temporal extension.",
    )
    secondary_run = subcommands.add_parser(
        "run-secondary-domain",
        help="Run the prespecified breast-cancer temporal transport extension.",
    )
    secondary_run.add_argument("--seeds", nargs="+", type=int)
    secondary_run.add_argument("--targets", nargs="+")
    secondary_run.add_argument("--overwrite", action="store_true")
    secondary_summary = subcommands.add_parser(
        "summarize-secondary-domain",
        help="Validate and summarize the breast-cancer temporal extension.",
    )
    for secondary_parser in (
        secondary_audit,
        secondary_run,
        secondary_summary,
    ):
        secondary_parser.add_argument(
            "--secondary-config",
            default=str(DEFAULT_SECONDARY_CONFIG),
            help="Path to the secondary-domain YAML file.",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    config_path = Path(arguments.config).resolve()
    config = load_config(config_path)
    root = project_root(config_path)
    if arguments.command == "audit-data":
        result = audit_data(config, root)
    elif arguments.command == "freeze-protocol":
        result = freeze_protocol(config, root, config_path)
    elif arguments.command == "run-primary":
        result = run_experiments(
            config=config,
            root=root,
            seeds=arguments.seeds or configured_seeds(config),
            targets=arguments.targets,
            feature_panel_name="core",
            model_name="logistic",
            calibration_methods=list(config["analysis"]["calibration_methods"]),
            result_set="primary",
            overwrite=arguments.overwrite,
        )
    elif arguments.command == "run-adaptation":
        result = run_adaptation(
            config,
            root,
            arguments.seeds or configured_seeds(config),
            targets=arguments.targets,
            overwrite=arguments.overwrite,
        )
    elif arguments.command == "run-extensions":
        result = run_extensions(config, root, overwrite=arguments.overwrite)
    elif arguments.command == "run-robustness":
        result = run_robustness(
            config,
            root,
            robustness_config=arguments.robustness_config,
            overwrite=arguments.overwrite,
        )
    elif arguments.command == "summarize-robustness":
        result = summarize_robustness(
            config,
            root,
            robustness_config=arguments.robustness_config,
        )
    elif arguments.command == "summarize":
        summarize_results(config, root)
        finalize_subgroup_audit(config, root)
        finalize_feature_panel_sensitivity(config, root)
        result = compact_publication_tables(config, root)
    elif arguments.command == "build-manuscript":
        compact_publication_tables(config, root)
        result = compile_manuscript(config, root)
    elif arguments.command == "audit-secondary-domain":
        secondary_config = load_secondary_config(arguments.secondary_config)
        result = audit_secondary_domain(secondary_config, root)
    elif arguments.command == "run-secondary-domain":
        secondary_config = load_secondary_config(arguments.secondary_config)
        result = run_secondary_domain(
            config,
            secondary_config,
            root,
            seeds=arguments.seeds,
            targets=arguments.targets,
            overwrite=arguments.overwrite,
        )
    elif arguments.command == "summarize-secondary-domain":
        secondary_config = load_secondary_config(arguments.secondary_config)
        result = summarize_secondary_domain(config, secondary_config, root)
    else:
        parser.error(f"Unknown command: {arguments.command}")
        return 2
    print(json.dumps(result, indent=2, default=str))
    return 0

