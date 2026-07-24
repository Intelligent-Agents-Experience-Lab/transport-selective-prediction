from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transport_selective import data


def test_processed_parser_and_outcome_conversion(tmp_path: Path) -> None:
    extracted = tmp_path / "raw" / "uci"
    extracted.mkdir(parents=True)
    row = "63,1,1,145,233,1,2,150,0,2.3,3,0,6,2\n"
    missing_row = "67,0,4,?,286,0,2,108,1,1.5,2,3,3,0\n"
    for cohort_file in (
        "processed.cleveland.data",
        "processed.hungarian.data",
        "processed.switzerland.data",
        "processed.va.data",
    ):
        (extracted / cohort_file).write_text(row + missing_row, encoding="utf-8")

    config = {
        "data": {
            "extracted_directory": "raw/uci",
            "cohorts": {
                "cleveland": {
                    "preferred_file": "processed.cleveland.data",
                    "fallback_file": "cleveland.data",
                },
                "hungary": {
                    "preferred_file": "processed.hungarian.data",
                    "fallback_file": "hungarian.data",
                },
                "switzerland": {
                    "preferred_file": "processed.switzerland.data",
                    "fallback_file": "switzerland.data",
                },
                "va": {
                    "preferred_file": "processed.va.data",
                    "fallback_file": "long-beach-va.data",
                },
            },
        }
    }
    frame, manifests = data.load_cohorts(config, tmp_path)

    assert len(frame) == 8
    assert frame.groupby("cohort")["disease"].apply(list).to_dict() == {
        "cleveland": [1, 0],
        "hungary": [1, 0],
        "switzerland": [1, 0],
        "va": [1, 0],
    }
    assert frame["trestbps"].isna().sum() == 4
    assert all(manifest.parser == "processed_14_column" for manifest in manifests)


def test_domain_violation_stops_ingestion() -> None:
    frame = pd.DataFrame({column: [0] for column in data.COLUMNS})
    frame.loc[0, "sex"] = 9
    with pytest.raises(ValueError, match="sex"):
        data._validate_domains(frame, "synthetic")


def test_feature_panel_is_frozen_without_outcome_associations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "heart.zip"
    archive.write_bytes(b"immutable synthetic archive")
    records: list[dict[str, object]] = []
    for cohort in ("cleveland", "hungary", "switzerland", "va"):
        for index in range(10):
            row = {column: 0 for column in data.COLUMNS}
            row.update(
                {
                    "patient_id": f"{cohort}_{index}",
                    "cohort": cohort,
                    "age": 40 + index,
                    "sex": np.nan if cohort == "va" and index < 4 else index % 2,
                    "num": index % 2,
                    "disease": index % 2,
                }
            )
            records.append(row)
    frame = pd.DataFrame(records)
    monkeypatch.setattr(data, "acquire_archive", lambda config, root: archive)
    monkeypatch.setattr(data, "load_cohorts", lambda config, root: (frame, []))
    config = {
        "project": {"name": "test"},
        "data": {
            "raw_directory": "data/raw",
            "processed_directory": "data/processed",
            "predictors": {"continuous": ["age"], "categorical": ["sex"]},
            "core_missingness_max": 0.30,
        },
    }

    report = data.audit_data(config, tmp_path)

    assert report["core_feature_panel"] == ["age"]
    panel = (tmp_path / "data/processed/feature_panels.yaml").read_text(
        encoding="utf-8"
    )
    assert "no outcome associations used" in panel

