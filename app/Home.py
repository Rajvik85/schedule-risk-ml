"""Schedule Risk ML landing page and MVP dashboard."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.styles import PLOTLY_COLORS, apply_styles  # noqa: E402
from app.ui_components import (  # noqa: E402
    footer,
    init_session,
    metric_card,
    persist_session_artifacts,
    render_error,
    risk_label,
    status_sidebar,
)
from schedule_risk.network import calculate_cpm  # noqa: E402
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
    """Load the immutable bundled schedule.

    Args:
        path: CSV path.

    Returns:
        Parsed schedule.
    """

    return pd.read_csv(
        path, parse_dates=["planned_start", "planned_finish", "data_date"]
    )


@st.cache_data(show_spinner=False)
def mvp_risk_analysis(schedule: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Build a transparent pre-ML risk triage for the v0.1.0 dashboard.

    Args:
        schedule: Canonical live schedule.
        config: Application configuration.

    Returns:
        Schedule joined to CPM and heuristic risk fields.
    """

    cpm = calculate_cpm(schedule)
    frame = schedule.drop(
        columns=[
            "early_start_day",
            "early_finish_day",
            "late_start_day",
            "late_finish_day",
            "total_float",
            "free_float",
            "is_critical",
            "network_depth",
            "predecessor_count",
            "successor_count",
        ],
        errors="ignore",
    ).merge(cpm, on="activity_id", validate="one_to_one")
    risk = config["risk"]
    weak = (frame["contractor"] == config["generator"]["weak_contractor"]).astype(float)
    low_float = 1.0 / (1.0 + frame["total_float"].clip(lower=0) / 10.0)
    logit = (
        risk["heuristic_intercept"]
        + risk["heuristic_low_float_weight"] * low_float
        + risk["heuristic_weak_contractor_weight"] * weak
        + risk["heuristic_procurement_weight"]
        * frame["procurement_dependency"].astype(float)
        + risk["heuristic_complexity_weight"] * frame["complexity_score"]
    )
    frame["risk_probability"] = 1.0 / (1.0 + logit.map(lambda value: math.exp(-value)))
    frame["risk_tier"] = frame["risk_probability"].map(
        lambda value: risk_label(
            value,
            risk["high_probability"],
            risk["medium_probability"],
        )
    )
    return frame.sort_values("risk_probability", ascending=False)


def main() -> None:
    """Render the landing page and demo dashboard."""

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
        feature_columns = st.columns(3)
        cards = (
            (
                "▲ Score Risk",
                "Rank activities by delay likelihood and expected exposure.",
            ),
            (
                "◔ Forecast Completion",
                "Propagate uncertainty through the precedence network.",
            ),
            (
                "↻ Test Mitigations",
                "Compare contractor, crew, procurement, and lag actions.",
            ),
        )
        for column, (title, copy) in zip(feature_columns, cards, strict=True):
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
            help="Loads the bundled 800-activity synthetic EPC schedule.",
        ):
            with st.spinner("Reading the network and calculating float…"):
                schedule = load_demo(str(ROOT / "data" / "sample_schedule.csv"))
                register = mvp_risk_analysis(schedule, config)
                st.session_state.schedule = schedule
                st.session_state.risk_register = register
                st.session_state.model_ready = (
                    ROOT / "models" / "model_bundle.joblib"
                ).exists()
                persist_session_artifacts()
            st.success("Demo ready. The dashboard below is now using the live network.")

        register = st.session_state.get("risk_register")
        if register is None:
            st.info(
                "Load the demo schedule to open the risk dashboard. "
                "No training or internet connection is needed."
            )
        else:
            st.markdown("## Schedule risk pulse")
            high = register["risk_tier"].str.contains("High").sum()
            critical = int(register["is_critical"].sum())
            weak_count = int(
                (register["contractor"] == config["generator"]["weak_contractor"]).sum()
            )
            columns = st.columns(4)
            with columns[0]:
                metric_card("Activities", f"{len(register):,}", "one connected network")
            with columns[1]:
                metric_card("▲ High risk", f"{high:,}", "screening threshold")
            with columns[2]:
                metric_card(
                    "Critical path", f"{critical:,}", "zero-total-float activities"
                )
            with columns[3]:
                metric_card(
                    "Weak contractor scope", f"{weak_count:,}", "injected demo pattern"
                )

            chart_columns = st.columns([1.1, 1])
            with chart_columns[0]:
                discipline = (
                    register.groupby("discipline", as_index=False)["risk_probability"]
                    .mean()
                    .sort_values("risk_probability", ascending=False)
                )
                figure = px.bar(
                    discipline,
                    x="discipline",
                    y="risk_probability",
                    color="discipline",
                    color_discrete_sequence=PLOTLY_COLORS,
                    labels={"risk_probability": "Mean risk probability"},
                    title="Risk signal by discipline",
                )
                figure.update_layout(
                    showlegend=False, height=340, margin=dict(t=55, b=20)
                )
                st.plotly_chart(figure, use_container_width=True)
            with chart_columns[1]:
                float_figure = px.histogram(
                    register,
                    x="total_float",
                    nbins=35,
                    color_discrete_sequence=["#2C7BB6"],
                    labels={"total_float": "Total float (days)"},
                    title="Float distribution",
                )
                float_figure.update_layout(height=340, margin=dict(t=55, b=20))
                st.plotly_chart(float_figure, use_container_width=True)
            st.markdown("### Highest-priority activities")
            st.dataframe(
                register[
                    [
                        "risk_tier",
                        "activity_id",
                        "activity_name",
                        "discipline",
                        "contractor",
                        "total_float",
                        "risk_probability",
                    ]
                ].head(15),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "risk_probability": st.column_config.ProgressColumn(
                        "Risk", min_value=0.0, max_value=1.0, format="%.0f%%"
                    )
                },
            )
            st.caption(
                "v0.1.0 uses a transparent CPM-aware screening score. The full release "
                "replaces it with held-out, grouped-CV gradient boosting."
            )
        footer()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        render_error(exc, "reload the demo or verify the local data files")


main()
