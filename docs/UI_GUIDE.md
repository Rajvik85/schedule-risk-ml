# UI guide

## User journey

```mermaid
flowchart LR
    A[Input] --> B[Understand network]
    B --> C[Score risk]
    C --> D[Forecast finish]
    D --> E[Test mitigation]
    E --> F[Report]
```

The order is deliberate. A planner first proves that the product understood the
schedule, then reviews prediction. Forecast comes after activity risk because
P80 without driver evidence is hard to act on. Mitigation comes after forecast
because the goal is project-date improvement, not merely lowering a score.

## Home

The landing page states the decision value and three capabilities. **Load demo
schedule** reads the immutable 800-activity CSV, loads the 132 KB bundled model,
scores activities, checkpoints session artifacts, and moves to Risk Prediction.
No training, internet, API key, or shared write occurs.

The sidebar always shows schedule/model status, input hash prefix, semantic
version, and **Export everything computed**.

## 1. Schedule Input

### Upload tab

The app checks extension, MIME type, sanitized basename, byte size, and row
limit before analysis. It reads bytes in memory.

Fuzzy mapping suggests canonical fields from common headers. Each suggestion is
a dropdown that the user must confirm. Mapping profiles can be downloaded as
JSON and reloaded for repeat client exports. After mapping, field types and
dates are coerced, then schema and graph logic run. Success appears as a green
checklist. Failure appears as row/column/problem/fix-hint data, never a Python
traceback.

Ambiguous slash dates generate a warning. Prefer ISO dates.

### Generate tab

Activity count, delay severity, seed, and the weak-contractor pattern are
editable. The generated network is validated exactly like an upload.

### Demo tab

One click loads the immutable sample. This is the fastest path when explaining
the project.

### Model section

The bundled model is default. Retraining shows stage progress and reports final
holdout F1/MAE. A retrained model is saved only in the session-specific
temporary folder.

### Recovery

The expander restores a ZIP previously downloaded from the sidebar. This is how
results survive a server restart without unsafe shared session storage.

## 2. Network Overview

This is the planner trust gate. KPIs show activity count, planned span,
critical-path count, and merge points. Discipline counts, float histogram, WBS
timeline, data-date status, and a complete critical-path table let the user
challenge scope/logic before accepting ML.

Total versus free float is explained immediately below the listing.

## 3. Risk Prediction

KPIs separate ▲ High, ◆ Medium, and ● Low: color is never the only status
signal. Filters cover discipline, WBS area, contractor, and tier. The ranked
table remains within a laptop viewport.

Selecting an activity reveals three plain-language drivers. The WBS ×
discipline heatmap shows concentration. Permutation importance explains global
model behavior, and the limitations expander states synthetic/model boundaries.

## 4. Completion Forecast

The user selects iterations and seed. Large schedules automatically reduce
iterations. A progress bar updates by simulation batch. The optional
“stop after first batch” demonstrates cooperative cancellation and returns a
yellow provisional banner rather than an error.

The distribution combines a histogram and CDF with planned/P50/P80/P90 markers.
Below it, criticality index answers “what becomes critical?” and the tornado
answers “what moves the finish?”

## 5. Mitigation What-If

Users select up to 20 activities from the top 150 risks and choose:

- contractor reassignment;
- crew addition with diminishing returns/cost note;
- procurement de-risking;
- relationship lag change with constructability warning.

**Apply & re-run** scores and simulates both sides with the same seed. KPI
deltas, overlaid distributions, risk changes, and assumption/cost notes prevent
false precision. Up to three named plans remain in session for comparison.

## 6. Reports & Export

Sections and executive narrative are configurable. Report generation creates:

- a formatted Excel workbook with risk register, simulation, criticality,
  drivers, mitigation, and traceability;
- a self-contained HTML report with inline Plotly;
- the complete scored CSV.

The HTML preview appears before download. Downloads are built in memory.

## State, caching, and error behavior

`st.session_state` holds the active schedule, model bundle, risk register,
simulation, latest mitigation, saved plans, reports, and session artifact
directory. Immutable model loading uses `st.cache_resource`. File reading and
heavy deterministic analysis use Streamlit caching where inputs provide stable
hashes.

Changing a schedule clears downstream risk/simulation/mitigation state. All
pages handle no-schedule state. Expected domain, I/O, mapping, and value errors
become styled recovery cards. There are no bare exception handlers.

## Accessibility

- High/medium/low use ▲/◆/● as well as red/amber/green.
- Categorical charts use a colorblind-safe blue/orange/green/purple palette.
- Tables retain text values and numeric formatting.
- Buttons/inputs have labels and help.
- Layout uses bounded chart heights and full-width tables for 13-inch screens.
- The report uses semantic headings and preserves text labels outside color.

