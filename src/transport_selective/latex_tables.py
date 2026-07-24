from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .provenance import sha256_file, write_json


TABLE_NAMES = (
    "model_performance.tex",
    "policy_transport.tex",
    "target_adaptation.tex",
)


def fit_publication_tables(
    config: dict[str, Any], root: Path
) -> dict[str, Any]:
    tables_dir = root / config["reporting"]["tables_directory"]
    changed: list[Path] = []
    for name in TABLE_NAMES:
        path = tables_dir / name
        if not path.exists():
            continue
        original = path.read_text(encoding="utf-8")
        text = original.replace(
            "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}",
            "\\scriptsize\n\\begin{tabular}",
            1,
        ).replace("\\end{tabular}\n}%", "\\end{tabular}", 1)
        if "\\scriptsize" not in text:
            text = text.replace("\\begin{tabular}", "\\scriptsize\n\\begin{tabular}", 1)
        if text != original:
            path.write_text(text, encoding="utf-8")
            changed.append(path)

    lock_path = root / "results" / "result_lock.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        for path in changed:
            lock["artifacts"][str(path.relative_to(root))] = sha256_file(path)
        write_json(lock_path, lock)
    manifest_path = root / "results" / "artifact_manifest.csv"
    if manifest_path.exists() and changed:
        manifest = pd.read_csv(manifest_path)
        for path in changed:
            relative = str(path.relative_to(root))
            mask = manifest["artifact"] == relative
            if mask.any():
                manifest.loc[mask, "sha256"] = sha256_file(path)
        manifest.to_csv(manifest_path, index=False)
    return {
        "changed": [str(path.relative_to(root)) for path in changed],
        "checked": len(TABLE_NAMES),
    }

