from __future__ import annotations

import csv
import importlib.metadata
import io
import platform
import zipfile
from pathlib import Path
from typing import Iterable

from .provenance import sha256_bytes, sha256_file, utc_now, write_json


PACKAGE_NAMES = (
    "numpy",
    "pandas",
    "pyarrow",
    "PyYAML",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "joblib",
    "pytest",
)


def _candidate_files(root: Path) -> Iterable[Path]:
    individual = (
        root / ".gitignore",
        root / "README.md",
        root / "environment.yml",
        root / "pyproject.toml",
        root / "calibrated_selective_prediction_paper_plan.md",
        root / "results" / "protocol_lock.json",
        root / "results" / "result_lock.json",
        root / "results" / "artifact_manifest.csv",
        root / "results" / "extension_gate.json",
        root / "results" / "logs" / "primary_validation.json",
        root / "results" / "logs" / "adaptation_validation.json",
        root / "results" / "logs" / "extension_validation.json",
        root / "results" / "logs" / "robustness_run.json",
        root / "results" / "logs" / "robustness_validation.json",
        root / "results" / "logs" / "robustness_summary.json",
        root / "results" / "logs" / "secondary_bcw_temporal_run.json",
        root / "results" / "logs" / "secondary_bcw_temporal_failures.json",
        root / "results" / "secondary_domain" / "protocol_lock.json",
        root / "results" / "secondary_domain" / "result_lock.json",
        root / "data" / "processed" / "audit_report.json",
        root / "data" / "processed" / "cohort_summary.csv",
        root / "data" / "processed" / "missingness.csv",
        root / "data" / "processed" / "standardised_mean_differences.csv",
        root / "data" / "processed" / "feature_panels.yaml",
        root / "data" / "processed" / "secondary_breast_cancer" / "audit_report.json",
        root / "data" / "processed" / "secondary_breast_cancer" / "cohort_summary.csv",
        root / "data" / "processed" / "secondary_breast_cancer" / "chronological_group_summary.csv",
        root / "data" / "processed" / "secondary_breast_cancer" / "missingness.csv",
        root / "data" / "processed" / "secondary_breast_cancer" / "feature_panels.yaml",
        root / "data" / "raw" / "source_metadata.json",
    )
    for path in individual:
        if path.is_file():
            yield path
    for directory in (
        root / "config",
        root / "src",
        root / "tests",
        root / "results" / "tables",
        root / "results" / "figures",
        root / "manuscript",
    ):
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and "build" not in path.parts
                and "springer-template" not in path.parts
                and path.suffix not in {".aux", ".bbl", ".blg", ".log", ".out"}
                and path.name != "springer-nature-template.zip"
            ):
                yield path


def _runtime_payload() -> dict[str, object]:
    packages = {}
    for name in PACKAGE_NAMES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
    }


def build_reproducibility_archive(root: Path) -> dict[str, object]:
    output_dir = root / "results" / "reproducibility"
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = output_dir / "runtime_packages.json"
    write_json(runtime_path, _runtime_payload())
    paths = sorted(
        set([*_candidate_files(root), runtime_path]),
        key=lambda path: str(path.relative_to(root)).replace("\\", "/"),
    )
    manifest_rows = [
        {
            "path": str(path.relative_to(root)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in paths
    ]
    manifest_buffer = io.StringIO()
    writer = csv.DictWriter(
        manifest_buffer, fieldnames=["path", "sha256", "bytes"], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(manifest_rows)
    manifest_bytes = manifest_buffer.getvalue().encode("utf-8")
    manifest_path = output_dir / "archive_manifest.csv"
    manifest_path.write_bytes(manifest_bytes)

    archive_path = output_dir / "transport_selective_reproducibility.zip"
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as bundle:
        all_entries = [(path, path.read_bytes()) for path in paths]
        all_entries.append((manifest_path, manifest_bytes))
        for path, content in all_entries:
            relative = str(path.relative_to(root)).replace("\\", "/")
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, content)
    payload = {
        "created_utc": utc_now(),
        "archive": str(archive_path.relative_to(root)),
        "archive_sha256": sha256_file(archive_path),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "files": len(paths) + 1,
        "excludes": [
            "official raw cohort files (redownloaded from checksummed UCI URL)",
            "fitted models",
            "patient-level prediction and split fragments",
            "temporary LaTeX build files",
        ],
    }
    write_json(output_dir / "archive_report.json", payload)
    return payload
