# TRIPOD+AI implementation checklist

Status values are `complete` or `external confirmation`.

| Topic | Status | Repository evidence |
|---|---|---|
| Title identifies evaluation setting | complete | `manuscript/article.tex` |
| Structured abstract | complete | `manuscript/article.tex`, `manuscript/abstract_results.tex` |
| Background and objectives | complete | `manuscript/article.tex` |
| Data source and study setting | complete | `data/raw/source_metadata.json`, Methods |
| Eligibility and cohort flow | complete | `results/tables/cohort_characteristics.csv`, Results |
| Outcome and predictor definitions | complete | Methods, `config/analysis.yaml` |
| Sample size and missing data | complete | `results/tables/cohort_characteristics.csv`, `results/figures/missingness_heatmap.pdf` |
| Partition roles and leakage prevention | complete | Methods, split manifests, `results/logs/primary_validation.json` |
| Model specification and tuning | complete | Methods, `src/transport_selective/experiments.py` |
| Calibration and updating | complete | Methods, calibration and adaptation modules |
| Performance measures and confidence intervals | complete | Methods, metrics module, bootstrap tables |
| Participant/cohort characteristics | complete | `results/tables/cohort_characteristics.csv` |
| Model performance and uncertainty | complete | locked tables, figures, and `results/result_lock.json` |
| Subgroup/fairness discussion | complete | `results/tables/subgroup_audit.csv`, Discussion |
| Limitations and generalisability | complete | Discussion |
| Claim-to-evidence traceability | complete | `manuscript/claim_evidence.csv` |
| Data/code availability | external confirmation | Repository URL and archival DOI required before submission |
| Ethics approval, waiver, or exemption | external confirmation | Institutional determination required before submission |
| Funding and author contributions | external confirmation | Author-supplied statements required before submission |

The analysis and reporting items are complete. The three external-confirmation
rows block a submission-ready designation but do not block reproducible analysis.
