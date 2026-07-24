# Reverse outline

## Background

1. Prediction-model reliability requires discrimination and calibration.
2. External validation tests transportability across populations.
3. Selective prediction adds a risk-coverage policy whose threshold may not transfer.
4. The study audits calibration, selective ranking, policy failure, and target adaptation.

## Methods

1. Public retrospective leave-one-cohort-out design.
2. Deterministic harmonisation and outcome-blind feature-panel freeze.
3. Disjoint training, calibration, policy-selection, and target roles.
4. Primary logistic model and held-out Platt calibration.
5. Fixed, coverage-controlled, empirical-risk, and exact-UCB risk policies.
6. Cohort-specific evaluation, paired stratified bootstrap, adaptation, and subgroup audit.

## Results

1. The audit retained 920 participants across four cohorts and froze a nine-predictor core panel.
2. All 400 target-seed primary jobs completed and passed leakage and provenance validation.
3. Platt calibration left discrimination essentially unchanged and did not improve the macro Brier score.
4. The source-selected 80% coverage policy often missed its target after transport; performance varied by cohort.
5. Empirical risk guarantees transferred poorly, while the exact-UCB sensitivity policy was frequently infeasible on source policy partitions.
6. Simulated labelled-target adaptation improved calibration and selective risk, with the largest gains when recalibration and threshold updating were combined.
7. Sex-specific estimates are reported descriptively and flagged where event or non-event counts are small.
8. Five-seed feature, calibrator, transfer-direction, and model-class extensions passed their protocol gate and remain sensitivity evidence.

## Discussion

1. The principal result is failure of source-selected policy thresholds to transport reliably, not a claim that one probability model is universally superior.
2. Probability calibration and confidence ranking answer different reliability questions.
3. Threshold transfer is a governance decision under population shift and benefits from labelled target data.
4. Historical data, small cohorts, missingness, and simulated adaptation constrain clinical interpretation.
5. The study is a reproducible reliability benchmark, not evidence of clinical effectiveness or deployment readiness.
