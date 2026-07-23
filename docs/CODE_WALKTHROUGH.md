# Code walkthrough

## Start here

`run.py` is the reproducibility entry point. `python run.py --all` generates
data, trains, scores, simulates, and launches the app. Individual stage flags
are preferable during development. `config.yaml` contains tunable values;
`src/schedule_risk/__init__.py` contains the semantic version.

## Core files

### `exceptions.py`

Expected failures derive from `ScheduleRiskError`: schema, network, untrained
model, simulation, and mitigation errors. Public pages catch these and show an
actionable card; programming defects are not hidden behind a bare `except`.

### `validation.py`

Key signatures:

- `validate_upload(...) -> str`
- `suggest_column_mapping(columns) -> dict`
- `coerce_canonical_types(frame) -> tuple`
- `validate_schedule(frame) -> ValidationResult`

`ValidationResult` separates passed checks, blocking errors, and warnings.
Every `ValidationIssue` carries row, column, problem, and fix hint. To change an
accepted field, update `CANONICAL_SCHEMA.md`, required/optional constants,
coercion, and tests together.

### `schedule_generator.py`

`_build_project_network` creates area/discipline chains, merges, a unique start
and finish, FS/SS/FF relationships, and a deliberately longer Process A path.
It runs CPM before dates/outcomes. `_inject_outcomes` combines documented
contractor, discipline, procurement, weather, merge, float, and complexity
signals with seeded noise.

Public entry points are `generate_historical_projects`,
`generate_live_schedule`, and `write_sample_data`. To add an injected pattern,
change one explicit term, add it to the data dictionary, and test
determinism/learnability.

### `network.py`

`parse_predecessors` accepts the P6-like relationship grammar. `build_graph`
rejects dangling references, duplicates, self-links, and cycles.

The forward pass in `calculate_cpm` applies:

- FS: `ES_succ >= EF_pred + lag`
- SS: `ES_succ >= ES_pred + lag`
- FF: `ES_succ >= EF_pred + lag - duration_succ`

The reverse pass applies the corresponding latest-date constraints. Total float
is `LS - ES`; free float is the minimum relationship slack to immediate
successors. `recompute_dates` accepts duration overrides for simulation and
mitigation.

The hand-calculated A/B/C/D network in `test_network.py` is the credibility
anchor. Change CPM math only with an added hand calculation.

### `features.py`

`MODEL_FEATURES` is an allowlist. `FORBIDDEN_COLUMNS` is a denylist that causes
an immediate exception if an actual/future field is proposed. CPM fields are
discarded and recomputed. Multi-project history is processed one project at a
time because each project has its own start/finish.

Contractor performance is fitted from development history. Unknown live
contractors receive global fallback values and remain representable through
`OneHotEncoder(handle_unknown="ignore")`.

### `model.py`

`train_models`:

1. sorts project IDs and removes the last two as holdout;
2. fits contractor profiles on development projects;
3. builds the safe feature frames;
4. tunes HistGradientBoosting classifier/regressor with GroupKFold;
5. chooses a recall-oriented probability threshold on development predictions;
6. touches the holdout once;
7. calculates model/baseline metrics, calibration, residual spread, and
   permutation importance; and
8. returns the bundle.

`save_model_bundle` uses a temporary file, `fsync`, and atomic replace.
`load_model_bundle` translates missing/corrupt persistence into an actionable
exception.

### `predict.py`

`score_schedule` builds safe features, applies both estimators, assigns config
tiers, recalculates CPM, and creates three driver narratives per row. Ranking is
tier first, then probability, then expected delay. To change a tier, edit
`config.yaml`, not UI code.

### `montecarlo.py`

`_compiled_network` converts topological nodes/edges into integer-indexed
lists. `_cpm_iteration` does forward/backward passes on arrays without graph
construction. `simulate_completion` samples:

1. whether delay occurs from classifier probability;
2. conditional magnitude from a gamma distribution;
3. residual positive spread;
4. the configured fraction that acts as duration impact.

It records finish offset, scenario criticality, and activity delay. Percentiles
come from finish offsets. Tornado impact is absolute finish correlation times
mean sampled delay. Progress, timeout, and cancel checks occur by batch so a
partial result is explicit and reproducible.

### `mitigation.py`

`apply_mitigations` is pure: it deep-copies the schedule and applies actions.
Crew compression uses
`old_duration × (old_crew / new_crew)^exponent`, subject to a maximum reduction.
`evaluate_mitigation` scores and simulates both sides with the same seed so the
comparison has lower Monte Carlo noise.

### `report_export.py`

`build_excel_report` writes to memory, styles headers, colors tiers, and adds
traceability. `build_html_report` includes the Plotly runtime inline, so the
download opens offline. Recommendations are deterministic rule templates, not
an LLM. CLI writers are atomic.

## App files

- `Home.py`: product value, one-click demo, current workspace.
- `1_Schedule_Input.py`: hardened upload, mapping profile, validation,
  generation, recovery, model selection.
- `2_Network_Overview.py`: CPM/WBS/float/status planner confirmation.
- `3_Risk_Prediction.py`: KPIs, filters, register, why panel, heatmap,
  importance, limitations.
- `4_Completion_Forecast.py`: simulation controls, distribution/CDF,
  criticality, tornado, provisional state.
- `5_Mitigation_What_If.py`: action builder, comparison, plan storage.
- `6_Reports_Export.py`: section selection, narrative, preview, downloads.
- `ui_components.py`: session initialization, sidebar, cards, recovery ZIP,
  atomic checkpoints.
- `page_shell.py`: common page setup and data/model guards.
- `styles.py`: navy/white/amber theme and colorblind-paired status conventions.

## “To modify X, look here”

| Change | Primary location |
|---|---|
| Risk thresholds | `config.yaml` → `risk` |
| Delay target | `config.yaml` → `model.delay_threshold_days` |
| Model search space | `model.py` classifier/regressor parameter dictionaries |
| Feature list | `features.py` plus leakage tests |
| Relationship syntax/CPM | `network.py` and hand-calculated tests |
| Synthetic patterns | `schedule_generator.py` and `CANONICAL_SCHEMA.md` |
| Sampling distribution | `montecarlo.py` plus statistical sanity tests |
| Crew response/cost | `config.yaml` → `mitigation`, then `mitigation.py` |
| Upload aliases | `validation.py` → `ALIASES` |
| Report recommendation rules | `report_export.py` → `_recommendations` |
| Page visuals | `styles.py`, then the relevant page |

