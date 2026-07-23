"""Schedule Risk ML product landing page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.page_shell import bundled_model  # noqa: E402
from app.styles import apply_styles  # noqa: E402
from app.ui_components import (  # noqa: E402
    footer,
    init_session,
    metric_card,
    persist_session_artifacts,
    render_error,
    status_sidebar,
)
from schedule_risk.predict import score_schedule  # noqa: E402
from schedule_risk.utils import load_config  # noqa: E402

st.set_page_config(
    page_title="Schedule Risk ML",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_styles(st)
init_session()


@st.cache_data(show_spinner=False)
def load_demo(path: str) -> pd.DataFrame:
    """Load the immutable bundled schedule."""

    frame = pd.read_csv(path)
    for column in (
        "planned_start",
        "planned_finish",
        "actual_start",
        "actual_finish",
        "data_date",
    ):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


def main() -> None:
    """Render the landing experience."""

    try:
        config = load_config(ROOT / "config.yaml")
        status_sidebar()
        st.markdown(
            """
            <section class="hero">
              <div class="eyebrow">Project controls intelligence · Schedule</div>
              <h1>See delay risk before it reaches the update meeting.</h1>
              <p>Activity-level risk scoring, CPM-aware completion forecasting, and
              mitigation what-if analysis for P6-style EPC schedules—built as an
              explainable, offline product prototype.</p>
              <span class="status-pill">● Synthetic data · no client information</span>
            </section>
            """,
            unsafe_allow_html=True,
        )
        columns = st.columns(3)
        cards = (
            (
                "▲ Score Risk",
                "Rank activities by major-delay likelihood, exposure, and "
                "planner-readable drivers.",
            ),
            (
                "◔ Forecast Completion",
                "Propagate uncertainty through the real precedence network to "
                "P50/P80/P90.",
            ),
            (
                "↻ Test Mitigations",
                "Compare contractor, crew, procurement, and lag actions before "
                "committing.",
            ),
        )
        for column, (title, copy) in zip(columns, cards, strict=True):
            with column:
                st.markdown(
                    f'<div class="feature-card"><h3>{title}</h3><p>{copy}</p></div>',
                    unsafe_allow_html=True,
                )
        st.write("")
        if st.button(
            "Load demo schedule",
            type="primary",
            use_container_width=True,
            help="Loads the bundled 800-activity schedule and pre-trained model.",
        ):
            progress = st.progress(0, text="Loading the synthetic project network…")
            schedule = load_demo(str(ROOT / "data" / "sample_schedule.csv"))
            progress.progress(35, text="Loading the grouped-CV model bundle…")
            bundle = bundled_model(str(ROOT / "models" / "model_bundle.joblib"))
            progress.progress(60, text="Scoring 800 activities and explaining drivers…")
            register = score_schedule(schedule, bundle, config)
            st.session_state.schedule = schedule
            st.session_state.model_bundle = bundle
            st.session_state.risk_register = register
            st.session_state.model_ready = True
            st.session_state.simulation = None
            persist_session_artifacts()
            progress.progress(100, text="Demo workspace ready")
            st.switch_page("pages/3_Risk_Prediction.py")

        schedule = st.session_state.get("schedule")
        register = st.session_state.get("risk_register")
        if isinstance(schedule, pd.DataFrame) and isinstance(register, pd.DataFrame):
            st.markdown("## Current workspace")
            metrics = st.columns(4)
            with metrics[0]:
                metric_card("Activities", f"{len(schedule):,}", "loaded and validated")
            with metrics[1]:
                metric_card(
                    "▲ High risk",
                    f"{register['risk_tier'].eq('High').sum():,}",
                    "review priority",
                )
            with metrics[2]:
                metric_card(
                    "Critical path",
                    f"{register['is_critical'].sum():,}",
                    "zero-total-float activities",
                )
            with metrics[3]:
                metric_card(
                    "Expected exposure",
                    f"{register['expected_delay_days'].sum():,.0f} d",
                    "activity-level sum; not finish variance",
                )
            st.page_link(
                "pages/3_Risk_Prediction.py",
                label="Continue to Risk Prediction",
                icon="▲",
            )
        else:
            st.info(
                "The demo path is fully offline and needs no API keys. Load it to "
                "move directly into the ranked activity risk register."
            )
        with st.expander("What makes the analysis credible?"):
            st.markdown(
                """
                - CPM passes are verified against a hand-calculated network.
                - Model selection uses GroupKFold by project.
                - Two complete projects are held out and evaluated once.
                - Actual dates/outcomes are blocked by leakage guards.
                - Monte Carlo propagates FS/SS/FF relationships and lags.
                """
            )
        footer()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        render_error(exc, "verify the bundled data/model files and reload the app")


main()
