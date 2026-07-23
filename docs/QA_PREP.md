# Interview QA preparation

## Domain and scheduling

### 1. What does total float mean, and how is it different from free float?

Total float is how long an activity can move before the project finish moves.
Free float is how long it can move before an immediate successor’s early date
moves. Total float is project protection; free float is local handoff
protection. The CPM engine and hand test calculate both.

### 2. Why does merge bias matter?

A merge waits for the latest of several uncertain predecessors. Even if each
chain is reasonable, the chance that all are ready declines as predecessor
count grows. Mechanical completion and commissioning are classic merge points.
The generator injects merge pressure and Monte Carlo recalculates it.

### 3. Why is a deterministic finish date systematically optimistic?

Activity uncertainty is usually right-skewed, float is finite, and merge points
select late arrivals. Combining “most likely” durations does not produce the
most likely project finish. P50/P80/P90 expose the range.

### 4. Is every critical-path activity high risk?

No. Critical means schedule consequence if it moves; risk also needs
likelihood/magnitude. A reliable short critical activity can be low probability.
A risky procurement activity with float can become critical after a long slip.

### 5. Can critical paths change?

Yes. Float consumption and sampled duration growth create different driving
paths. Criticality index reports how often each activity becomes critical.

### 6. Why support FS, SS, and FF with lags?

Real EPC schedules overlap engineering, procurement, installation, and testing.
FS-only logic would distort the network. The engine applies explicit start and
finish inequalities and signed lags.

### 7. Why does contractor behavior belong in a schedule-risk model?

Planning quality, supervision, productivity, turnover, and recovery capacity
vary systematically. Contractor identity and historical mean/rate quantify that
evidence while remaining explainable.

### 8. What is the danger of clearing a procurement dependency?

It is valid only if the material is genuinely secured, inspected, and available
before need date. The UI includes that assumption because changing a Boolean is
not the same as removing real supply-chain risk.

### 9. Why might adding crew fail to recover a date?

Congestion, workface limits, learning, permits, and material availability create
diminishing returns. The model caps compression. Even a real local reduction
may not affect P80 if the activity is off the driving path.

### 10. Why show Network Overview before predictions?

Prediction on bad logic is false precision. The page lets a planner verify
scope, WBS, dates, float, critical path, merges, and status before trusting ML.

## ML methodology

### 11. Why GroupKFold instead of random CV?

Activities in one project share context. Random splitting leaks project
identity and tests memorization. GroupKFold keeps complete projects together
and evaluates transfer to unseen projects.

### 12. Why hold out two more projects?

Cross-validation is used repeatedly for model selection. An untouched project
holdout provides a final estimate after features, hyperparameters, and threshold
are frozen.

### 13. How do you guarantee no target leakage?

There is a feature allowlist and forbidden-column assertion. Actual dates,
delay outcome, and derived future values are blocked. Uploaded CPM values are
discarded/recomputed. Tests intentionally attempt every forbidden column.

### 14. Is historical contractor mean delay target encoding?

It is a target-derived aggregate, fitted only on development history and applied
to live/holdout schedules. I disclose that development CV shares the aggregate;
a production pipeline would refit it per fold. The untouched holdout remains
isolated.

### 15. Why two models instead of one?

Classification supports review threshold and probability. Regression supports
magnitude. Monte Carlo needs both occurrence and size; planners need both
priority and exposure.

### 16. Why gradient boosting?

The data is modest, tabular, mixed-type, and non-linear. Histogram gradient
boosting is fast, strong, compact, and easier to operate than deep learning at
this scale.

### 17. Why does recall beat precision here?

A false positive costs review time; a false negative can remove the recovery
window and move project finish. The threshold maintains a minimum precision but
optimizes recall. The baseline is more precise yet misses most major delays.

### 18. How was the threshold selected?

On development predictions from the precision-recall curve: maximum recall
subject to at least 0.45 precision. Holdout outcomes do not choose it.

### 19. Is the classifier calibrated?

The bundle stores holdout bin calibration data. It is inspectable, but because
data is synthetic I do not claim field calibration. Real deployment needs
time/project back-testing and periodic recalibration.

### 20. What do the held-out results show?

ROC-AUC is 0.850; recall 0.953; F1 0.623. The critical baseline has F1 0.394 and
recall 0.318 but slightly higher precision. Regression MAE is 5.17 days versus
6.79 for discipline mean.

### 21. Why permutation importance, not only model internals?

Permutation measures loss of held-out performance when a feature is disrupted
and works across the full preprocessing pipeline. It remains model-agnostic and
planner-readable.

### 22. Are local driver statements causal?

No. They are row-specific risk signals, not causal proofs or exact SHAP
decompositions. They guide investigation. Field evidence and planner judgment
decide action.

### 23. Why add residual spread in Monte Carlo?

A point regression prediction understates uncertainty. Held-out residual spread
represents unexplained variation; a positive sample contributes only when a
delay event occurs.

### 24. Why scale delay into duration impact?

The target is activity finish delay and already includes some cascade. Adding
the full value to every activity duration double-counts slippage. The configured
fraction maps outcome magnitude to incremental duration and is an explicit
modeling assumption.

## Engineering

### 25. How is the CPM implementation validated?

A four-activity hand calculation documents every ES/EF/LS/LF value. The test
expects project finish 8, B total/free float 2, and A/C/D critical.

### 26. How does the app handle a cycle or missing predecessor?

Graph validation finds the exact circular path or missing ID. ValidationResult
returns a predecessor problem and fix hint; the UI shows a table, never a raw
traceback.

### 27. How is Monte Carlo fast enough?

The graph is compiled once to integer-indexed predecessor/successor lists.
Iterations reuse NumPy arrays and tight loops instead of rebuilding NetworkX.
1,200 × 800 completes in about 0.78 seconds locally.

### 28. How are models and exports traceable?

Each carries semantic version, UTC timestamp, config hash, and input-data hash.
Model metadata also stores features, seed, threshold, project split, parameters,
metrics, calibration, residual spread, and model card.

### 29. What happens if an atomic save crashes?

Content is written to a unique temporary file, flushed and `fsync`ed, then
renamed atomically. The old complete file remains or the new complete file
appears; a partial final filename is not left behind.

### 30. How do you keep Streamlit multi-user safe?

Sessions use `session_state` and a unique temporary directory. Uploads and
reports remain in memory/per-session artifacts. Sessions never overwrite shared
`data/` or `models/`.

## Product, resilience, and addendum

### 31. How does the app behave under a 200 MB upload?

It rejects metadata before parsing because the configured limit is 25 MB and
explains how to filter/split the export. Streamlit server upload size matches.
Archives and executables are rejected.

### 32. What survives a crash mid-analysis?

Completed schedule/risk/simulation artifacts are checkpointed atomically in the
session temp folder. The user can download a recovery ZIP from every page and
restore it after a server restart. A mid-batch simulation returns only at the
next boundary, so completed prior checkpoints survive.

### 33. How do you support a client whose CSV headers differ?

Fuzzy aliases suggest mappings; the planner confirms each dropdown. Validation
runs after mapping. The confirmed mapping can be downloaded as named JSON and
reused without server-side profile storage.

### 34. What happens when computation exceeds the time budget?

Monte Carlo checks elapsed time by batch and returns completed scenarios with a
provisional banner. Large schedules automatically reduce iterations. The UI
also supports cooperative stop-after-batch.

### 35. How did you make color-coded outputs accessible?

Every tier pairs color with ▲/◆/● and text. Categorical plots use a
colorblind-safe palette. Tables retain labels, controls are named, and charts
fit a 13-inch viewport without horizontal scrolling.

