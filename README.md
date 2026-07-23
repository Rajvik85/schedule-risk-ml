# Schedule Risk ML

[![CI](https://github.com/Rajvik85/schedule-risk-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajvik85/schedule-risk-ml/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An activity-level delay-risk platform for P6-style EPC schedules. It joins
planner-grade CPM logic with leakage-guarded machine learning, Monte Carlo
completion forecasting, mitigation what-if analysis, and exportable risk
reports. Every schedule and outcome in this repository is synthetic.

This is the schedule-intelligence companion to
**[evm-intelligence](https://github.com/Rajvik85/evm-intelligence)**:
cost intelligence + schedule intelligence = the project controls AI suite.

## Why it exists

Deterministic schedules hide uncertainty. A technically correct finish date can
still be commercially fragile when low float, merge points, supplier exposure,
weather, and contractor behavior converge. Schedule Risk ML turns those
conditions into a ranked activity risk register and then propagates the
uncertainty through the actual precedence network.

## Product journey

```mermaid
flowchart LR
    A[Upload or demo schedule] --> B[Validate schema and logic]
    B --> C[CPM and network features]
    C --> D[Classifier and regressor]
    D --> E[Activity risk register]
    E --> F[Monte Carlo completion]
    F --> G[Mitigation what-if]
    G --> H[Excel and HTML report]
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/Home.py
```

Open the displayed local URL and choose **Load demo schedule**. The bundled
schedule and model keep the money path offline and under two minutes.

To reproduce any stage:

```bash
python run.py --generate
python run.py --train
python run.py --score
python run.py --simulate
# or run the complete sequence:
python run.py --all
```

All tunable values—including the seed, thresholds, search budget, simulation
budget, upload limits, and mitigation response—live in `config.yaml`.

### Docker

```bash
docker build -t schedule-risk-ml .
docker run --rm -p 8501:8501 schedule-risk-ml
```

Then open `http://localhost:8501`.

## Streamlit Community Cloud deployment

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the entry point to `app/Home.py` and Python to 3.11.
4. Deploy—no secrets or API keys are required.

The app performs no session writes to shared project files. Uploaded data,
models, and recovery artifacts remain in per-session state or a unique
temporary directory.

If a session or server restarts, restore the ZIP created by **Export everything
computed** on any page. Completed schedule, risk, and simulation artifacts are
checkpointed atomically inside a unique session directory.

## Screenshots

| Page | Portfolio capture |
|---|---|
| Schedule Input | `docs/screenshots/01-schedule-input.png` — upload mapping and validation |
| Network Overview | `docs/screenshots/02-network-overview.png` — health, float, and timeline |
| Risk Prediction | `docs/screenshots/03-risk-prediction.png` — ranked register and drivers |
| Completion Forecast | `docs/screenshots/04-completion-forecast.png` — P50/P80/P90 distribution |
| Mitigation What-If | `docs/screenshots/05-mitigation.png` — before/after plan |
| Reports & Export | `docs/screenshots/06-reports.png` — report preview and downloads |

### 20-second demo GIF checklist

Capture: **Load demo → inspect top risk → run P80 forecast → apply one crew
mitigation → download report**. Keep the cursor visible, pause briefly on the
P80 shift, crop to the app viewport, and save as `docs/demo.gif`.

## Held-out results

The final model is evaluated once on two untouched synthetic projects. The
table is populated by `python run.py --train` so documentation and persisted
metadata cannot silently diverge.

| Objective | Model | Naive baseline | Held-out result |
|---|---|---|---|
| Delay > 10 days | F1 **0.623**, recall **0.953**, ROC-AUC **0.850** | F1 0.394, recall 0.318, ROC-AUC 0.583 | model wins; baseline is more precise (0.517 vs 0.463) |
| Delay days | MAE **5.17 d**, RMSE **6.48 d** | MAE 6.79 d, RMSE 8.04 d | model reduces MAE by 24% |

The classifier intentionally operates for recall. At its threshold, planners
review more false alarms; the critical-path baseline is slightly more precise
but misses over two-thirds of true major delays. See
[ML methodology](docs/ML_METHODOLOGY.md) for the untouched holdout protocol,
calibration, and threshold decision.

## Quality gates

```bash
ruff check .
black --check .
pytest
```

The suite includes generator determinism, a hand-calculated CPM network,
leakage guards, grouped training, statistical simulation sanity,
mitigation math, structured validation, report exports, and Streamlit AppTest.
Current source coverage is **86%**.

## Documentation

- [Canonical schema and synthetic data dictionary](docs/CANONICAL_SCHEMA.md)
- [Scheduling domain primer](docs/DOMAIN_PRIMER.md)
- [System design notes](docs/SYSTEM_NOTES.md)
- [Code walkthrough](docs/CODE_WALKTHROUGH.md)
- [ML methodology and model card](docs/ML_METHODOLOGY.md)
- [UI guide](docs/UI_GUIDE.md)
- [35 interview questions and answers](docs/QA_PREP.md)

## Repository map

```text
data/                 synthetic history, live demo, upload template
models/               regenerable model bundle and audit metadata
src/schedule_risk/    domain, ML, simulation, mitigation, export modules
app/                  Streamlit entry point, six pages, shared components
tests/                unit, statistical, export, and AppTest smoke tests
docs/                 teaching documents and screenshot checklist
run.py                reproducible stage orchestrator
config.yaml           single tunable-parameter source
```

## Roadmap

- Primavera P6 XER import and relationship/calendar normalization
- Portfolio-level multi-project resource constraints
- LLM-assisted narrative layer with deterministic evidence citations
- Back-testing on organization-owned data under formal governance

## Notice

> Developed independently as personal portfolio work on personal equipment;
> contains no employer-derived material, code, templates, or data; all datasets
> and documents are synthetic.

## License

MIT. See [LICENSE](LICENSE).
