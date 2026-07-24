# Calibrated Selective Prediction Transportability

This repository implements a leakage-safe study of calibration and abstention-policy
transport. The primary analysis uses four historical UCI Heart Disease cohorts. A
locked exploratory extension tests temporal transport in UCI Breast Cancer Wisconsin
(Original).

## Reproduce the study with global Python

The completed run used the globally installed Python packages; no virtual
environment is required. From the repository root:

```powershell
python -c "import numpy, pandas, pyarrow, scipy, sklearn, matplotlib, seaborn, yaml"
$env:PYTHONPATH = (Resolve-Path src)
python -m transport_selective audit-data
python -m transport_selective freeze-protocol
python -m transport_selective run-primary
python -m transport_selective run-adaptation
python -m transport_selective run-extensions
python -m transport_selective summarize
python -m transport_selective run-robustness
python -m transport_selective summarize-robustness
python -m transport_selective audit-secondary-domain
python -m transport_selective run-secondary-domain
python -m transport_selective summarize-secondary-domain
python -m transport_selective build-manuscript
```

Core commands use `config/analysis.yaml`. Post-lock robustness uses
`config/robustness.yaml`, and the breast-cancer extension uses
`config/secondary_breast_cancer.yaml`. Separate configurations preserve the locked
primary hash. Logistic regression runs on CPU; four target-level workers handle the
secondary extension. Raw downloads remain unchanged, each experiment fits source
transformations from its training partition, and generated artifacts carry
configuration and data checksums.

Run the verification suite with a writable temporary directory:

```powershell
$env:TEMP = 'C:\tmp'
$env:TMP = 'C:\tmp'
python -m pytest -q --basetemp='C:\tmp\transport-selective-pytest'
```

For a fast analysis smoke test, pass a small shared seed set:

```powershell
python -m transport_selective run-primary --seeds 0 1 2 3 4
```

The `environment.yml` and `pyproject.toml` files remain available as portable
dependency specifications, but they were not used to create a local virtual
environment for this run.

## Generated evidence

- `data/processed/audit_report.json` records cohort files and checksums.
- `results/protocol_lock.json` freezes the configuration and feature panel.
- `results/logs/primary_validation.json` audits all target/seed artifacts and
  verifies target exclusion.
- `results/result_lock.json` records table and figure checksums.
- `results/logs/robustness_validation.json` validates post-lock robustness jobs.
- `results/secondary_domain/result_lock.json` validates all 400 breast-cancer jobs
  without changing the primary lock.
- `results/tables/secondary_domain_breast_cancer.csv` reports the temporal extension.
- `manuscript/claim_evidence.csv` maps each research question to evidence.
- `results/reproducibility/` contains a code-and-evidence archive.

## Study boundaries

This is a retrospective reliability benchmark using public, de-identified
historical data. It is not a clinical deployment study and does not establish
clinical effectiveness, contemporary validity, or fairness. No new participant contact,
intervention, or collection of identifiable private information was performed.

UCI distributes both datasets under CC BY 4.0:

- Heart Disease: <https://doi.org/10.24432/C52P4X>
- Breast Cancer Wisconsin (Original): <https://doi.org/10.24432/C5HP4Z>

## Code and license

The public code repository is
<https://github.com/Intelligent-Agents-Experience-Lab/transport-selective-prediction>.
The repository code and original documentation are released under the MIT
License; the UCI datasets remain under their own CC BY 4.0 terms and are not
relicensed by this repository.

