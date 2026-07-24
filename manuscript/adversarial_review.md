# Five-dimension adversarial review

## Contribution — pass

- The manuscript is framed as a transportability audit of calibration and selective-prediction policies, not as a leaderboard-style accuracy benchmark.
- Coverage- and risk-policy failures are reported by cohort and in equal-cohort macro summaries.

## Writing clarity — pass

- The abstract and numerical Results are generated only from the locked result package.
- Calibration, confidence, coverage, selective risk, selection-set risk, and external risk are defined separately and used consistently.

## Experimental strength — pass

- Training, calibration, and policy-selection rows are disjoint; the held-out target is excluded from fitting and zero-shot policy selection.
- All 400 configured primary seeds are accounted for, with zero logged failures.
- Empirical risk selection is primary and the one-sided exact-binomial upper-bound policy is labelled as a sensitivity analysis.

## Evaluation completeness — pass with stated instability

- Discrimination, calibration, selective ranking, policy transport, missingness, adaptation, subgroup, and gated extension results are present.
- Undefined metrics and infeasible policies remain explicit rather than being recoded as successes.
- Sex-specific results are descriptive; estimates with fewer than 10 events or non-events are flagged unstable.

## Method design soundness — pass

- Preprocessing and hyperparameter tuning use training data only.
- Calibration and policy-selection partitions are disjoint.
- Zero-shot results were locked before target-adaptation analyses, which use non-overlapping labelled and evaluation subsets.
- Identical bootstrap draws support paired method comparisons and target cohorts receive equal macro weight.

## Reproducibility and claims — pass

- Unit and integration tests pass.
- Primary, adaptation, and extension validators pass with complete expected job matrices.
- Every RQ1-RQ7 claim has a supporting artifact in `manuscript/claim_evidence.csv`.
- The manuscript compiles without unresolved references, citations, or overfull boxes.

## External submission blockers

Institutional ethics status, final author metadata, funding and contribution
statements, and a public repository/archive DOI require human confirmation.
These items prevent a submission-ready designation but do not weaken the locked
analysis results.
