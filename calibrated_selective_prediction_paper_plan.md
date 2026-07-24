# Paper Plan: Transportability of Calibrated Selective Prediction Across Clinical Cohorts

## Working title

**Does Abstention Travel? Transportability of Calibrated Selective Prediction Across Clinical Cohorts**

### Alternative title

**Knowing When Not to Predict: External Validation of Calibration and Abstention Policies for Clinical Decision Support**

## Target journal

**BMC Medical Informatics and Decision Making**

- Journal: <https://link.springer.com/journal/12911>
- Aims and scope: <https://link.springer.com/journal/12911/aims-and-scope>
- Recommended reporting guideline: TRIPOD+AI
  - Publication: <https://www.bmj.com/content/385/bmj-2023-078378>

---

## 1. Study summary

This study will evaluate whether a clinical prediction model's probability estimates and uncertainty-based abstention policy remain reliable after transfer between four publicly available heart-disease cohorts.

The model will return one of three decisions:

1. Predict absence of heart disease.
2. Predict presence of heart disease.
3. Abstain and recommend further clinical assessment.

The study will not attempt to build the most accurate heart-disease classifier. Its focus is the **transportability and reliability of calibration and selective-prediction policies under cross-cohort dataset shift**.

### Central research question

> Can a confidence or risk threshold selected in one clinical population safely determine which predictions should be accepted in an unseen clinical population?

### Study design

- Retrospective methodological benchmark
- Secondary analysis of public, de-identified data
- No patient recruitment
- No local hospital data
- No electronic health-record access
- No clinical deployment
- No paid API or GPU requirement

### Recommended positioning statement

> This retrospective benchmark study uses four publicly available clinical cohorts to simulate cross-site model deployment and limited target-cohort recalibration. It does not involve patient recruitment, local hospital data, or deployment in clinical practice.

---

## 2. Rationale and research gap

Clinical prediction models can retain acceptable discrimination while becoming poorly calibrated in a new population. A model may therefore rank patients reasonably well but provide probabilities that are systematically too high or too low.

Selective prediction allows a model to abstain when uncertainty is high. However, a threshold selected on source data may fail after transfer:

- The external selective risk may exceed the intended safety target.
- The achieved coverage may be substantially different from the intended coverage.
- The model may abstain on many correct cases while retaining dangerous errors.
- Calibration may improve without improving the ranking of likely errors.
- Hospital-specific missingness may produce misleading confidence.

The paper's contribution will be an empirical reliability audit of whether an abstention policy developed in one historical clinical cohort transfers to another.

### Distinctive novelty

The study will focus on:

- Cross-cohort transportability rather than random internal train/test splitting
- Fixed-policy transfer to completely unseen cohorts
- Separation of probability calibration from selective error ranking
- Quantification of risk-target and coverage-target violations
- Label-efficiency of simulated target-cohort adaptation
- Public-data reproducibility with low computational cost

---

## 3. Objectives

### Primary objective

Determine whether calibration and selective-prediction policies developed in source clinical cohorts retain their reliability in an unseen target cohort.

### Secondary objectives

1. Compare probability-calibration methods under external dataset shift.
2. Compare uncertainty measures for identifying likely prediction errors.
3. Quantify the safety–coverage trade-off created by abstention.
4. Measure violations of source-defined risk and coverage targets after transfer.
5. Determine whether small labelled target-cohort samples restore policy reliability.
6. Investigate whether cohort missingness patterns affect confidence and abstention.
7. Audit calibration, coverage, selective risk, and false-negative rates by sex.

---

## 4. Research questions and hypotheses

| ID | Research question | Hypothesis |
|---|---|---|
| RQ1 | Does probability calibration deteriorate across clinical cohorts? | External calibration will deteriorate even when AUROC changes only moderately. |
| RQ2 | Does abstention reduce errors among accepted cases? | Selective risk will generally decrease as coverage decreases. |
| RQ3 | Does a source-selected abstention threshold transfer? | A threshold meeting a source risk or coverage target will frequently fail on an unseen cohort. |
| RQ4 | Does post-hoc calibration improve selective prediction? | Calibration will improve probability reliability and fixed-confidence policies but may not improve rank-based risk–coverage curves. |
| RQ5 | How much labelled target data are needed to recover reliability? | A small labelled target subset will partially restore calibration and threshold reliability without base-model retraining. |
| RQ6 | Are errors and abstentions distributed equally across subgroups? | Coverage, calibration, abstention, and accepted-case errors will differ across cohorts and may differ by sex. |
| RQ7 | Do missingness patterns create misleading confidence? | Models using the extended feature panel may learn cohort-specific missingness patterns and transfer less reliably. |

---

## 5. Dataset

### Primary data source

Use the public [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).

| Cohort | Approximate sample size | Study role |
|---|---:|---|
| Cleveland | 303 | Source cohort and external target |
| Hungarian | 294 | Source cohort and external target |
| Switzerland | 123 | Source cohort and external stress test |
| VA Long Beach | 200 | Source cohort and external stress test |
| **Total** | **Approximately 920** | Multi-cohort transportability study |

The exact number of usable observations will be reported after applying the prespecified harmonisation and outcome rules.

### Data-access and ethics statement

The project uses only publicly available, de-identified secondary data. It does not require a hospital data-sharing agreement or participant recruitment. Before submission, obtain written confirmation from Sejong University or the appropriate institutional office about whether the analysis is exempt from formal ethics review.

Do not describe the public cohorts as present-day collaborating hospitals. Refer to them as:

- Clinical cohorts
- Data-source cohorts
- Source and target cohorts
- Historical public datasets

---

## 6. Outcome and predictors

### Outcome definition

Convert the original heart-disease severity outcome into a binary target:

\[
Y =
\begin{cases}
0, & \text{if num}=0 \\
1, & \text{if num}\geq1
\end{cases}
\]

This distinguishes no diagnosed disease from disease presence in the dataset.

### Candidate predictors

The 13 commonly used variables are:

1. Age
2. Sex
3. Chest-pain type
4. Resting blood pressure
5. Serum cholesterol
6. Fasting blood sugar
7. Resting electrocardiographic result
8. Maximum heart rate achieved
9. Exercise-induced angina
10. ST depression induced by exercise
11. Slope of the peak exercise ST segment
12. Number of major vessels
13. Thalassemia test result

### Feature panels

#### Primary: transportable core panel

Include predictors that:

- Are available in all four cohorts
- Have less than 30% missingness in every cohort
- Can be harmonised consistently
- Are clinically interpretable
- Do not create direct or indirect outcome leakage

The exact core panel must be frozen after the initial data-quality audit and before outcome modelling.

#### Secondary: extended panel

Use all 13 predictors with:

- Training-derived imputation
- Explicit missingness indicators
- Sensitivity analysis for highly missing variables

The extended panel is secondary because cohort-specific missingness may act as a site identifier.

---

## 7. Experimental design

### Primary design: leave-one-cohort-out external validation

For each experiment:

1. Hold out one cohort as the unseen external target.
2. Use the other three cohorts as source data.
3. Split the source data into training, probability-calibration, and policy-selection partitions.
4. Fit all preprocessing and the base model using the training partition only.
5. Fit the probability calibrator using only the calibration partition.
6. Select the abstention threshold using only the policy partition.
7. Freeze the preprocessing, base model, calibrator, and threshold.
8. Evaluate once on the untouched target cohort.
9. Repeat until each of the four cohorts has served as the external target.

```mermaid
flowchart TD
    A["Three source cohorts"] --> B["Training partition"]
    A --> C["Calibration partition"]
    A --> D["Policy partition"]
    B --> E["Fit preprocessing and model"]
    C --> F["Fit probability calibrator"]
    D --> G["Select abstention threshold"]
    E --> H["Freeze complete pipeline"]
    F --> H
    G --> H
    H --> I["Evaluate on unseen target cohort"]
```

### Secondary design: directed cohort-to-cohort transfer

Run all feasible directed transfers:

- Cleveland to Hungary, Switzerland, and VA Long Beach
- Hungary to Cleveland, Switzerland, and VA Long Beach
- Switzerland to Cleveland, Hungary, and VA Long Beach
- VA Long Beach to Cleveland, Hungary, and Switzerland

These 12 analyses will be secondary because some individual source cohorts are small.

---

## 8. Leakage-safe splitting and repetition

### Source partitions

| Partition | Proposed proportion | Purpose |
|---|---:|---|
| Training | 60% | Preprocessing, model fitting, and hyperparameter selection |
| Calibration | 20% | Post-hoc probability calibration |
| Policy | 20% | Selection of the abstention threshold |
| External target | Entire held-out cohort | Locked external evaluation |

Repeat the complete source-splitting procedure across 50–100 stratified random seeds. Use the same seed list across all compared methods.

### Leakage-prevention rules

- Do not impute before splitting.
- Do not scale or encode using the complete dataset.
- Do not use target-cohort outcomes during model development.
- Do not use target labels to choose the primary threshold.
- Do not tune the model on the external target cohort.
- Do not select the best random seed for reporting.
- Do not define the core feature panel using outcome associations.
- Do not pool the target cohort into the training data in the primary analysis.
- Keep simulated target-cohort recalibration separate from the locked zero-shot external evaluation.

---

## 9. Models

### Primary model

**L2-regularised logistic regression**

Reasons:

- Appropriate for small tabular datasets
- Produces probability estimates directly
- Relatively low overfitting risk
- Easy to interpret and reproduce
- Allows the paper to focus on reliability rather than model complexity

### Secondary models

Limit secondary comparisons to:

- Random forest
- Gradient-boosted trees
- Explainable boosting machine, if implementation is straightforward

Hyperparameters must be selected by cross-validation within the training partition only.

### Non-objective

The study will not compare a long list of classifiers or claim a new state-of-the-art heart-disease model.

---

## 10. Probability calibration

Compare:

1. Uncalibrated model probabilities
2. Platt scaling
3. Isotonic regression
4. Beta calibration as an optional sensitivity analysis

Platt scaling will be the primary calibration method because it is less prone to overfitting with small calibration samples. Isotonic regression will be a flexible secondary comparator.

### Calibration metrics

- Brier score
- Log loss
- Calibration intercept
- Calibration slope
- Expected calibration error
- Integrated calibration index, if implementation is reliable
- Calibration curves with bootstrap confidence intervals

Expected calibration error will not be used as the only calibration measure because it is sensitive to binning choices.

---

## 11. Selective-prediction framework

Let the predicted probability of disease be \(p(x)\). Define confidence as:

\[
c(x)=\max(p(x),1-p(x))
\]

The model accepts a prediction when:

\[
c(x)\geq\tau
\]

and abstains when:

\[
c(x)<\tau
\]

### Policy A: fixed confidence

Evaluate interpretable fixed thresholds such as:

- \(\tau=0.70\)
- \(\tau=0.80\)
- \(\tau=0.90\)

### Policy B: coverage-controlled

Use source data to select thresholds intended to retain:

- 90% coverage
- 80% coverage
- 70% coverage

Measure the actual target-cohort coverage without retuning.

### Policy C: risk-controlled

Use the source policy partition to select the largest coverage satisfying:

- 5% selective risk
- 10% selective risk
- 15% selective risk

The primary result is whether each intended risk target remains satisfied in the unseen cohort.

### Policy D: conformal ambiguity benchmark

As an optional secondary analysis, return:

- \(\{0\}\): predict no disease
- \(\{1\}\): predict disease
- \(\{0,1\}\): abstain because both classes remain plausible
- Empty set: flag as invalid or highly uncertain

Conformal prediction will remain secondary so that the paper retains a focused transportability contribution.

---

## 12. Evaluation outcomes

### Primary outcomes

#### Selective risk

\[
R(\tau)=
\frac{\text{incorrect accepted predictions}}
{\text{all accepted predictions}}
\]

#### Coverage

\[
C(\tau)=
\frac{\text{accepted predictions}}
{\text{all evaluated cases}}
\]

#### Area under the risk–coverage curve

Lower AURC indicates a better ability to identify and defer likely errors.

#### Risk-transport gap

\[
\Delta R =
R_{\text{target}} - R_{\text{source}}
\]

#### Coverage-transport gap

\[
\Delta C =
C_{\text{target}} - C_{\text{intended}}
\]

#### Policy failure rate

Report the proportion of repeated experiments in which:

- Target selective risk exceeds the prespecified source risk target.
- Actual target coverage deviates from intended coverage by more than a prespecified tolerance.

Define the coverage tolerance in the protocol before running the final analysis, for example ±5 percentage points.

### Secondary outcomes

- AUROC
- AUPRC
- Accuracy
- Sensitivity
- Specificity
- Positive predictive value
- Negative predictive value
- False-negative rate among accepted cases
- Error-detection recall among abstained cases
- Abstention rate
- Coverage at fixed selective risk
- Selective risk at fixed coverage
- Calibration error among accepted cases
- Calibration error among deferred cases

Report both macro-averaged and cohort-specific results. Poor-performing cohorts must not be hidden by pooled estimates.

---

## 13. Simulated target-cohort recalibration

This experiment simulates limited access to labelled data from a target population. It does not involve a local hospital.

After completing the locked external evaluation, sample the following proportions from each public target cohort:

- 10%
- 20%
- 40%

Use sampled observations only to:

- Refit the probability calibrator
- Re-estimate the abstention threshold

Do not retrain the base model in the primary adaptation analysis. Evaluate on the remaining target observations and repeat sampling approximately 200 times.

### Adaptation strategies

1. No target adaptation
2. Target probability recalibration only
3. Target threshold adjustment only
4. Target recalibration plus threshold adjustment
5. Full model retraining as an optional upper-bound benchmark

### Adaptation question

> How many labelled observations from a public target cohort are needed before an externally developed abstention policy becomes reasonably reliable?

Because some target cohorts are small, always report the absolute number of observations in addition to the percentage.

---

## 14. Dataset-shift analysis

Describe and quantify differences between source and target cohorts using:

- Outcome prevalence
- Predictor distributions
- Missingness rates
- Standardised mean differences
- Population stability index
- Source-versus-target classifier AUROC
- PCA or UMAP as descriptive visualisation only

Explore whether greater measured shift is associated with:

- Worse external calibration
- Larger risk-target violations
- Larger coverage deviations
- Higher abstention rates
- Higher false-negative rates among accepted predictions

With only four cohorts, treat these relationships as descriptive and exploratory rather than causal.

---

## 15. Missing-data analysis

### Primary approach

- Median imputation for continuous predictors
- Mode imputation for categorical predictors
- Missingness indicator variables
- All transformations fitted using the source training partition only

### Sensitivity analysis 1

Iterative or multivariate imputation fitted using the source training partition.

### Sensitivity analysis 2

Complete-case analysis, reported only as a robustness check.

### Feature-panel comparison

Compare:

- Transportable core panel
- Extended 13-feature panel

Investigate whether confidence is partly driven by cohort-specific missingness rather than clinical information.

---

## 16. Statistical analysis

### Estimation

- Patient-level stratified bootstrap with 2,000 repetitions
- 95% confidence intervals for all primary outcomes
- Paired bootstrap differences between methods
- Macro-average across target cohorts
- Cohort-specific estimates with confidence intervals

### Multiple comparisons

Use Holm correction for secondary pairwise comparisons.

### Prespecified primary comparisons

1. Uncalibrated versus Platt-calibrated logistic regression.
2. Non-selective prediction versus selective prediction at 80% intended coverage.

All additional model, calibration, and policy comparisons are secondary.

### Small-sample interpretation

- Emphasise uncertainty intervals rather than isolated p-values.
- Do not infer hospital-level causal effects from four cohorts.
- Do not claim deployment readiness.
- Treat subgroup comparisons as reliability audits.
- Report failed or undefined metrics caused by sparse subgroups transparently.

---

## 17. Subgroup audit

Use sex as the primary available subgroup.

Report by subgroup:

- Sample size and outcome prevalence
- AUROC
- Brier score
- Calibration slope
- Coverage
- Selective risk
- False-negative rate
- Abstention rate

Describe the analysis as an audit rather than a definitive fairness evaluation. Wide confidence intervals and limited demographic variables must be acknowledged.

---

## 18. Expected contributions

The paper will aim to contribute:

1. A cross-cohort assessment of whether clinical abstention policies transfer.
2. Empirical separation of probability calibration from selective error ranking.
3. Quantification of external risk-target and coverage-target violations.
4. A label-efficiency analysis for simulated target-cohort recalibration.
5. A reproducible protocol for externally validating abstaining clinical models.

### Claims to avoid

- The model is ready for clinical deployment.
- The historical UCI cohorts represent current clinical practice.
- Abstention automatically makes a model safe.
- Equal abstention rates establish algorithmic fairness.
- The study establishes causal reasons for performance differences.
- The model replaces physician decision-making.

---

## 19. Planned figures

1. **Study workflow:** source partitions, model fitting, calibration, policy selection, and locked external evaluation.
2. **Cohort audit:** cohort characteristics and missingness heatmap.
3. **External calibration:** calibration curves for each held-out target cohort.
4. **Risk–coverage analysis:** curves by cohort and calibration method.
5. **Policy transport:** intended versus achieved risk and coverage.
6. **Target adaptation:** performance against the number of labelled target observations.

### Optional figure

7. Relationship between measured cohort shift and policy-transport gaps.

---

## 20. Planned tables

1. Cohort demographics, outcome prevalence, and predictor missingness.
2. Discrimination and probability-calibration results.
3. Selective-prediction results at 70%, 80%, and 90% intended coverage.
4. Source-to-target risk and coverage gaps.
5. Simulated target-cohort recalibration results.
6. Missing-data, feature-panel, and subgroup sensitivity analyses.

---

## 21. Manuscript structure

### Abstract

- Background
- Objective
- Methods
- Results
- Conclusions

Do not write numerical claims until the analysis is locked and complete.

### Introduction

1. Clinical models can be discriminatory yet overconfident.
2. Calibration evaluates probability reliability but does not determine when a model should abstain.
3. Selective prediction may reduce accepted-case errors, but thresholds may fail after population transfer.
4. Existing internal evaluations do not establish external policy transportability.
5. State the primary objective and hypotheses.

### Methods

1. Study design and reporting framework
2. Public dataset and cohort definitions
3. Outcome and predictors
4. Data harmonisation and missingness
5. Source–target validation design
6. Base models
7. Probability calibration
8. Selective-prediction policies
9. Simulated target-cohort recalibration
10. Evaluation outcomes
11. Statistical analysis
12. Subgroup and sensitivity analyses
13. Ethics and data availability

### Results

1. Cohort composition and dataset shift
2. Standard discrimination
3. External probability calibration
4. Risk–coverage behaviour
5. Risk- and coverage-target violations
6. Simulated target-cohort recalibration
7. Missingness, feature-panel, model, and subgroup analyses

### Discussion

1. Principal findings
2. Why calibration does not guarantee safe abstention
3. Why source-defined thresholds may fail externally
4. Implications for clinical decision-support governance
5. Practical role of limited target-population labels
6. Strengths and limitations
7. Requirements for prospective and contemporary validation

### Conclusion

Conclude with the reliability and governance implications of externally transferring calibrated abstention policies. Avoid clinical-effectiveness claims.

---

## 22. Reproducibility plan

### Suggested software

- Python 3.11 or newer
- pandas
- NumPy
- scikit-learn
- XGBoost or LightGBM for the optional boosting model
- InterpretML for the optional explainable boosting machine
- matplotlib
- seaborn
- statsmodels
- calibration package for optional beta calibration

### Repository structure

```text
project/
├── README.md
├── environment.yml
├── config/
│   └── analysis.yaml
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── exploratory_audit.ipynb
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── calibration.py
│   ├── selective_prediction.py
│   ├── evaluation.py
│   └── statistics.py
├── scripts/
│   ├── run_primary_analysis.py
│   ├── run_target_recalibration.py
│   └── generate_figures.py
├── results/
│   ├── tables/
│   └── figures/
└── tests/
```

### Reproducibility safeguards

- Freeze all random seeds before the primary run.
- Store dataset checksums and download dates.
- Save the exact harmonisation rules.
- Store fitted source-only preprocessing inside each pipeline.
- Log failed experiments and undefined metrics.
- Generate tables and figures programmatically.
- Preserve raw data without manual editing.
- Release code and derived non-identifiable outputs where licences permit.

---

## 23. Eight-week execution schedule

| Week | Activities | Deliverable |
|---|---|---|
| 1 | Focused literature review, final research questions, protocol, outcome definitions, and analysis decisions | Frozen protocol and analysis checklist |
| 2 | Download, harmonise, audit cohorts, document missingness, and freeze feature panels | Analysis-ready data and cohort table |
| 3 | Implement leakage-safe preprocessing, logistic regression, and secondary models | Tested modelling pipeline |
| 4 | Implement calibration, abstention policies, and risk–coverage metrics | Internal method-validation report |
| 5 | Run leave-one-cohort-out and directed-transfer experiments | Primary external-validation results |
| 6 | Run simulated target-cohort recalibration, missingness, subgroup, and sensitivity analyses | Complete result tables |
| 7 | Bootstrap analysis, figures, interpretation, and manuscript drafting | Complete first draft |
| 8 | TRIPOD+AI audit, co-author review, ethics-status confirmation, and journal formatting | Submission-ready manuscript |

---

## 24. Primary analysis checklist

### Before modelling

- [ ] Download all four cohort files from the official source.
- [ ] Verify licences and citation requirements.
- [ ] Document cohort sample sizes before and after harmonisation.
- [ ] Confirm outcome coding.
- [ ] Audit impossible and inconsistent values.
- [ ] Audit missingness by cohort and predictor.
- [ ] Freeze core and extended feature panels.
- [ ] Freeze seed list.
- [ ] Freeze primary model, calibration method, and policy comparison.
- [ ] Define coverage-deviation tolerance.

### During modelling

- [ ] Hold out the complete target cohort.
- [ ] Fit preprocessing using source training data only.
- [ ] Use disjoint training, calibration, and policy partitions.
- [ ] Select hyperparameters without target data.
- [ ] Fit probability calibration without policy data.
- [ ] Select thresholds without target labels.
- [ ] Save every repeated run, including failures.

### During evaluation

- [ ] Report cohort-specific results.
- [ ] Report 95% confidence intervals.
- [ ] Plot calibration and risk–coverage curves.
- [ ] Quantify risk and coverage transport gaps.
- [ ] Report false negatives among accepted cases.
- [ ] Compare calibration with selective ranking explicitly.
- [ ] Keep target-recalibration results separate from zero-shot results.

### Before submission

- [ ] Complete TRIPOD+AI checklist.
- [ ] Confirm ethics-review or exemption status.
- [ ] Add data and code availability statements.
- [ ] Verify journal author guidelines.
- [ ] Avoid clinical-deployment claims.
- [ ] Document limitations of historical public data.
- [ ] Archive code, configuration, seeds, and final results.

---

## 25. Minimum viable paper versus optional extensions

### Minimum viable paper

The following components are sufficient for the main manuscript:

- Four public UCI cohorts
- Core feature panel
- Logistic regression
- Uncalibrated and Platt-calibrated probabilities
- Leave-one-cohort-out external validation
- Coverage-controlled abstention at 80% intended coverage
- Risk–coverage curves
- Risk and coverage transport gaps
- Simulated target-cohort recalibration
- Bootstrap confidence intervals

### Optional extensions

Add only if time and data stability permit:

- Random forest and gradient-boosted trees
- Isotonic and beta calibration
- Directed cohort-to-cohort transfer
- Conformal ambiguity benchmark
- Explainable boosting machine
- Population stability index
- Source-versus-target classifier
- Full base-model retraining as an upper bound

The optional analyses should not delay completion of the primary study.

---

## 26. Anticipated limitations

- The cohorts are historical and may not represent contemporary clinical practice.
- Sample sizes are small, particularly for some target and subgroup analyses.
- Predictor definitions and missingness differ across cohorts.
- Only a limited set of demographic variables is available.
- The outcome is a simplified binary representation of disease presence.
- The study simulates model transfer and target adaptation; it does not evaluate clinical workflow integration.
- Abstention is modelled as referral for further assessment, but no real referral workflow is tested.
- Only four cohorts are available, limiting site-level generalisation.
- Public-data benchmarking cannot establish prospective clinical utility.

---

## 27. Final framing

The manuscript should be positioned as:

> An external-validation and reliability-audit study examining whether a model's decision to predict or abstain remains trustworthy after transfer between historical public clinical cohorts.

The study's value is not another heart-disease accuracy comparison. Its value is showing whether probability calibration, confidence thresholds, and accepted-case safety remain reliable under cross-cohort shift—and how much simulated target-cohort data may be required to recover reliability.

