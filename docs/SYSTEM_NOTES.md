# System notes

## Data flow

```mermaid
flowchart TD
    A[CSV/XLSX/demo/generator] --> B[Mapping and canonical coercion]
    B --> C[Schema and network validation]
    C --> D[CPM engine]
    D --> E[Leakage-guarded features]
    H[Historical projects only] --> I[Contractor profiles]
    I --> E
    E --> F[Classifier + regressor]
    F --> G[Ranked risk register]
    G --> M[Monte Carlo + CPM propagation]
    G --> W[Mitigation transformations]
    W --> E
    W --> M
    M --> R[Excel / self-contained HTML / CSV]
```

## Module responsibilities

| Module | Responsibility |
|---|---|
| `validation.py` | Canonical schema, upload hardening, mapping suggestions, date coercion, structured findings. |
| `schedule_generator.py` | Deterministic logical schedules and learnable synthetic outcomes. |
| `network.py` | Pure graph parsing, validation, CPM passes, float, critical path, duration recomputation. |
| `features.py` | Planning-time feature list, contractor history aggregates, explicit leakage guard. |
| `model.py` | Project holdout, GroupKFold tuning, baselines, metrics, importance, atomic persistence. |
| `predict.py` | Live probability/delay scoring, tiers, local driver narratives, ranking. |
| `montecarlo.py` | Compiled network, activity sampling, finish distribution, criticality, tornado data, timeout/cancel degradation. |
| `mitigation.py` | Pure contractor/crew/procurement/lag edits and before/after evaluation. |
| `report_export.py` | In-memory Excel/HTML and atomic CLI writes with traceability. |
| `app/` | Per-session workflow, cache, progress, recovery, error/empty states, accessible presentation. |
| `run.py` | Reproducible generate → train → score → simulate → app orchestration. |

## Major design decisions

### Grouped CV by project

Activities inside one project share contractor behavior, standards, teams,
period effects, and network structure. Random activity splitting would let the
model see near-sibling work from the same project in train and validation.
GroupKFold asks the useful question: does the model generalize to an unseen
project? Two further projects are held outside development and touched once.

### Bundled model for the demo path

Training is valuable for inspection, not for every viewer. A 132 KB model
bundle keeps the public app offline, removes API/secrets risk, and makes
`Load demo → Risk Prediction` deterministic and fast. Retraining remains
available from the same synthetic history.

### Gradient boosting over deep learning

The dataset is about 8,300 tabular rows with mixed structured features. Gradient
boosting handles non-linear interactions, missing category levels, and modest
scale without the data/operations burden of a neural network. Deep learning
would add complexity without a defensible accuracy or product benefit here.

### Monte Carlo on top of ML

ML answers activity likelihood/magnitude. CPM answers network consequence.
Sampling model outputs and recalculating the network gives P50/P80/P90,
criticality index, and driver sensitivity. Predicting a project finish date
directly would hide causal path behavior and make mitigation less credible.

### Streamlit at this scope

Streamlit provides an offline Python product surface, file upload, session
state, progress, tables, Plotly, and downloads with a small code footprint. It
fits a portfolio/internal prototype. A production multi-tenant product would
separate an API, task queue, database, identity, and frontend.

### NetworkX only for validation/compilation

NetworkX supplies readable DAG validation and topological order. Monte Carlo
does not rebuild a graph per scenario; it compiles predecessor/successor index
lists once and uses tight NumPy-backed arrays inside the loop.

### Elapsed-day CPM

The current engine treats durations/lags as elapsed schedule days while
preserving calendar labels as features. A true P6 calendar engine requires
work-week definitions, holidays, shifts, time zones, and relationship-calendar
rules. This limitation is explicit; XER/calendar normalization is roadmap work.

## Resilience and multi-user safety

- Streamlit sessions never write to `data/` or `models/`.
- Each browser session receives a unique temporary artifact directory.
- Computed CSV/JSON checkpoints use temp-write, `fsync`, and atomic rename.
- “Export everything computed” creates an in-memory recovery ZIP on every page.
- Schedule Input can restore that ZIP after a restart.
- Normal uploads reject archives/executables, unsafe names, MIME/extension
  mismatches, oversized files, and excessive rows.
- Monte Carlo checks time/cancel boundaries by batch. It returns provisional
  outputs rather than discarding completed scenarios.
- Schedules above the configured activity envelope automatically use fewer
  scenarios.
- Models and reports carry package version, UTC timestamp, config hash, and
  input-data hash.

The unique temporary directory protects one session from another. A production
service should add encrypted object storage with user identity, expiry, quotas,
and server-side malware scanning.

## Performance envelope

Measured on the development laptop:

| Workload | Observed |
|---|---:|
| Read + score 800 activities | ~0.09 s |
| 1,200 CPM-aware Monte Carlo scenarios × 800 activities | ~0.78 s |
| Score + simulate | ~0.86 s |
| Streamlit AppTest home/demo | ~2 s |
| Full unit/smoke suite | ~7 s |

This is not a formal benchmark across operating systems. Guardrails are 10,000
input rows, 3,000 rows before automatic simulation downscaling, and a
28-second simulation budget. Windows compatibility follows `pathlib`, no
shell-dependent runtime paths, and Python 3.11–3.13 packaging.

## Configuration reference

| Section | Key controls |
|---|---|
| `generator` | project/activity counts, seed, start, weak contractor, severity |
| `model` | holdout projects, grouped folds, randomized search, target/operating threshold, minimum precision |
| `risk` | high/medium tier boundaries and v0.1 heuristic audit values |
| `monte_carlo` | iterations, residual spread, duration-impact fraction, timeout, batch size |
| `mitigation` | productivity exponent, compression cap, crew-day cost |
| `uploads` | size, rows, extensions, MIME allowlist |
| `performance` | cold/demo/simulation targets and downscaling |
| `display` | currency symbol/units and date format |

## Known limitations

- Synthetic data cannot establish real-world calibration.
- No resource leveling, crew sharing, cost/schedule integration, or calendar
  holiday engine.
- No XER import or native P6 constraint semantics.
- Contractor history aggregates are fitted only from development history but
  are shared inside development CV; a production encoder would refit them
  inside every fold.
- Activity delay samples are treated independently. Correlated systemic events
  need common-cause variables.
- Local explanations are transparent driver templates anchored to row values,
  not exact SHAP decompositions.
- Streamlit cancellation is cooperative at batch boundaries, not an
  asynchronous worker kill.

