# ML methodology

## Problem formulation

The platform has two activity-level objectives:

1. **Classification:** probability that `delay_days > 10`.
2. **Regression:** expected non-negative `delay_days`.

These outputs serve different planner questions. Probability supports
prioritization and thresholding. Expected days supports exposure and Monte
Carlo magnitude. Neither is treated as the project finish variance; CPM must
propagate them through logic and float.

## Synthetic dataset

Twelve generated EPC projects contain 8,343 activities, with 616–858 per
project. Every project has a unique start/finish, logical area/discipline
chains, merge points, a critical path, and actual outcomes. The generator seed
is 42. Patterns and approximate observed means are documented in
`CANONICAL_SCHEMA.md`.

Synthetic data makes the repository safe and reproducible. It also means the
metrics demonstrate methodology and software behavior—not real-world
performance.

## Grouped split strategy

```mermaid
flowchart LR
    A[12 historical projects] --> B[10 development projects]
    A --> C[2 untouched holdout projects]
    B --> D[GroupKFold 5 folds]
    D --> E[Randomized tuning]
    E --> F[Freeze estimators and threshold]
    F --> C
    C --> G[One final metrics report]
```

Activities inside a project are not independent. Random row splitting would
leak project-specific contractor mix, standards, management, season, and
network shape. GroupKFold keeps every project wholly in train or validation and
tests transfer to unseen projects.

The final two project IDs are removed before contractor aggregates, feature
fitting, hyperparameter tuning, and threshold selection. They are touched once.
Their IDs and the development IDs are persisted in metadata.

## Leakage analysis and guards

Forbidden fields include actual start, actual finish, actual duration,
`delay_days`, future percent complete, finish variance, and actual cost.
`MODEL_FEATURES` is an explicit allowlist. `assert_no_forbidden_features`
fails closed, and `test_features.py` iterates through every forbidden name.

Uploaded CPM columns are not trusted; they are discarded and recomputed from
planned duration/logic. Contractor mean/rate comes from development historical
outcomes only, never from the live schedule or holdout projects. A production
implementation should additionally refit target-derived contractor aggregates
inside each CV fold; sharing the development aggregate can make CV selection
slightly optimistic, although the untouched holdout remains honest.

## Features

Numeric:

- planned duration, total/free float;
- predecessor/successor count and network depth;
- critical flag, crew size;
- procurement and weather flags;
- complexity score;
- historical contractor mean delay, major-delay rate, and observation count.

Categorical:

- discipline, contractor, calendar, execution season.

One-hot encoding ignores unseen categories rather than failing. Gradient
boosting learns non-linear interactions such as low float plus weak contractor
plus procurement exposure.

## Baselines

The classifier baseline flags every critical-path activity. It is plausible:
planners do watch zero float. It cannot see a risky high-float procurement
activity or distinguish reliable from weak critical work.

The regression baseline predicts the development-history mean delay for each
discipline. It captures the obvious “piping slips more than civil” pattern but
cannot personalize by contractor, float, season, or interfaces.

## Tuning protocol

Both estimators are scikit-learn HistGradientBoosting models inside a
ColumnTransformer/Pipeline. RandomizedSearchCV samples learning rate, leaf
count, iterations, L2 regularization, and minimum leaf size. Classification is
selected by grouped ROC-AUC; regression by grouped MAE. Search iterations,
folds, seed, and parallelism live in `config.yaml`.

Histogram gradient boosting was selected because this is modest tabular data.
It captures interactions with fast CPU inference, small persistence, and no
deep-learning data/serving burden.

## Held-out results

### Classifier (`delay_days > 10`)

| Metric | Gradient boosting | Critical-path baseline |
|---|---:|---:|
| Precision | 0.463 | 0.517 |
| Recall | **0.953** | 0.318 |
| F1 | **0.623** | 0.394 |
| ROC-AUC | **0.850** | 0.583 |

Model confusion matrix, rows actual `[not delayed, delayed]`, columns predicted:

| | Predicted no | Predicted yes |
|---|---:|---:|
| Actual no | 400 | 516 |
| Actual yes | 22 | 444 |

The baseline is close—and slightly better—on precision. That is reported
because hiding it would undermine trust. The model wins decisively on recall,
F1, and ranking AUC.

### Regressor

| Metric | Gradient boosting | Discipline mean |
|---|---:|---:|
| MAE | **5.17 d** | 6.79 d |
| RMSE | **6.48 d** | 8.04 d |

The model reduces MAE by about 24%. Residual standard deviation is persisted
and used as Monte Carlo spread.

## Calibration and threshold

The bundle stores a 10-bin calibration table of mean predicted probability,
observed rate, and count. The UI can plot or report it without retraining.
Synthetic holdout probabilities are useful for comparing bins but are not a
claim of field calibration.

The precision-recall curve is computed on development predictions after the
estimator is selected. The operating threshold is the point with maximum
recall subject to configured minimum precision 0.45; the selected value is
approximately 0.175. If no point meets the precision floor, the fallback is the
best F1 threshold. The saved threshold is audit metadata; UI risk tiers use
separate business-facing high/medium probability cutoffs from config.

## Why recall beats precision for delay flagging

In planner language, a false alarm costs review time. A missed real delay can
cost the recovery window, access sequence, vendor expediting opportunity,
shutdown slot, or project finish. Reviewing an extra activity in a weekly risk
meeting is usually cheaper than discovering a genuine 20-day slip after its
float has gone.

That does not mean “flag everything.” The minimum-precision constraint prevents
the threshold from becoming useless, and ranking lets planners start with the
highest probabilities/drivers. The chosen model misses 22 of 466 major-delay
activities on the holdout, while the critical-path baseline misses 318. The
tradeoff is 516 false positives versus 138 for the baseline. Product design
makes that cost visible with filters, explanations, and tiers.

## Interpretability

Permutation importance is calculated on the untouched holdout. Top features
are:

| Feature | Mean importance |
|---|---:|
| Historical contractor mean delay | 0.140 |
| Procurement dependency | 0.079 |
| Complexity score | 0.035 |
| Total float | 0.029 |
| Discipline | 0.020 |
| Execution season | 0.008 |
| Network depth | 0.007 |
| Weather sensitivity | 0.005 |

Plain-language interpretation: **float, contractor identity/history, procurement
exposure, discipline, and merge complexity dominate—matching scheduler
intuition; the model quantifies their combined effect.**

Local UI explanations are deterministic row-level driver templates. They show
values such as low float, contractor delay rate, procurement exposure, monsoon
work, merge count, and complexity. They are not exact SHAP additive values and
are labeled as drivers rather than causal proofs.

## Monte Carlo methodology

For each activity/scenario:

1. Bernoulli occurrence is sampled from classifier probability.
2. Conditional magnitude uses a positive gamma distribution anchored to
   `expected_delay / max(probability, 0.05)`.
3. Positive residual noise uses held-out regression spread.
4. A configurable fraction becomes duration impact. This avoids double-counting
   the full finish variance target as duration growth.
5. The engine recalculates the complete CPM network.

Across scenarios the app reports finish dates, P50/P80/P90, activity
criticality index, and tornado impact. Independent activity sampling is a
limitation; systemic weather/vendor/common-cause factors are roadmap work.

## Model card

**Intended use:** prioritize planner review and quantify synthetic EPC
schedule uncertainty. Support, never automate, schedule-risk decisions.

**Training data:** twelve deterministic synthetic EPC projects. Ten development
projects; two untouched holdout projects.

**Users:** planners, project controls, risk engineers, project managers, and
software/ML reviewers.

**Out of scope:** contractual completion commitments, claims analysis, resource
leveling, safety decisions, or autonomous mitigation.

**Limitations:** synthetic calibration, elapsed-day calendars, no resource
constraints, independent delay samples, limited category universe.

**Failure modes:** novel contractors, bad mappings, hidden constraints,
disconnected/over-constrained real exports, regime changes, and schedules far
outside the tested activity envelope.

**Governance:** package/config/data hashes and timestamp stamp every saved model
and report. Regeneration is seeded; held-out metrics and model parameters are
persisted beside the model.

