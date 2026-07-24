from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import config_hash
from .provenance import sha256_file, utc_now, write_json


def freeze_protocol(config: dict[str, Any], root: Path, config_path: Path) -> dict[str, Any]:
    feature_panels = root / config["data"]["processed_directory"] / "feature_panels.yaml"
    audit_report = root / config["data"]["processed_directory"] / "audit_report.json"
    ledger = root / "config" / "protocol_ledger.csv"
    required = [feature_panels, audit_report, ledger, config_path]
    missing = [str(path.relative_to(root)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot freeze protocol; missing: {', '.join(missing)}")
    payload = {
        "frozen": True,
        "frozen_utc": utc_now(),
        "protocol_version": config["project"]["protocol_version"],
        "config_sha256": config_hash(config),
        "config_file_sha256": sha256_file(config_path),
        "feature_panels_sha256": sha256_file(feature_panels),
        "audit_report_sha256": sha256_file(audit_report),
        "protocol_ledger_sha256": sha256_file(ledger),
        "prespecified_primary_comparisons": [
            "uncalibrated versus Platt-calibrated logistic regression",
            "nonselective prediction versus selective prediction at 80% intended coverage",
        ],
        "coverage_failure_tolerance": config["analysis"]["coverage_failure_tolerance"],
        "ethics_submission_gate": "institutional confirmation required before submission",
    }
    output = root / "results" / "protocol_lock.json"
    write_json(output, payload)
    return payload

