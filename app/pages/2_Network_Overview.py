"""Planner confirmation page for schedule structure and CPM health."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.page_shell import page_header, require_schedule, setup_page  # noqa: E402
from app.styles import PLOTLY_COLORS  # noqa: E402
from app.ui_components import footer, metric_card, render_error  # noqa: E402
from schedule_risk.exceptions import ScheduleRiskError  # noqa: E402
from schedule_risk.network import calculate_cpm  # noqa: E402


@st.cache_data(show_spinner=False)
def network_analysis(schedule: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute canonical CPM and join it to schedule context."""

    cpm = calculate_cpm(schedule)
    context = schedule.drop(
        columns=[
            "total_float",
            "free_float",
            "is_critical",
            "network_depth",
            "predecessor_count",
            "successor_count",
            "early_start_day",
            "early_finish_day",
            "late_start_day",
            "late_finish_day",
        ],
        errors="ignore",
    ).merge(cpm, on="activity_id", validate="one_to_one")
    context["wbs_area"] = context["wbs_path"].astype(str).str.split(">").str[1]
    bands = (
        context.groupby("wbs_area", as_index=False)
        .agg(
            planned_start=("planned_start", "min"),
            planned_finish=("planned_finish", "max"),
            activities=("activity_id", "size"),
        )
        .sort_values("planned_start")
    )
    return context, bands


def main() -> None:
    """Render the network health dashboard."""

    setup_page("Network Overview", "🕸")
    page_header(
        "2 · Planner confirmation",
        "The schedule was understood before the model spoke.",
        "Confirm scope, float, driving logic, top-level timing, and data-date status. "
        "Prediction is only useful after the network passes this planner sense-check.",
    )
    try:
        schedule = require_schedule()
        with st.spinner("Running CPM forward and backward passes…"):
            context, bands = network_analysis(schedule)
        critical = context.loc[context["is_critical"]].sort_values("network_depth")
        planned_start = pd.to_datetime(context["planned_start"]).min()
        planned_finish = pd.to_datetime(context["planned_finish"]).max()
        duration_days = int((planned_finish - planned_start).days)
        merge_points = int(context["predecessor_count"].gt(1).sum())
        metrics = st.columns(4)
        with metrics[0]:
            metric_card("Activities", f"{len(context):,}", "one connected network")
        with metrics[1]:
            metric_card(
                "Planned span",
                f"{duration_days:,} d",
                f"{planned_start:%d-%b-%Y} → {planned_finish:%d-%b-%Y}",
            )
        with metrics[2]:
            metric_card(
                "Critical path",
                f"{len(critical):,}",
                "zero-total-float activities",
            )
        with metrics[3]:
            metric_card("Merge points", f"{merge_points:,}", "2+ predecessors")

        status_columns = st.columns([1.1, 1])
        with status_columns[0]:
            discipline = (
                context.groupby("discipline", as_index=False)
                .agg(activities=("activity_id", "size"))
                .sort_values("activities", ascending=False)
            )
            figure = px.bar(
                discipline,
                x="discipline",
                y="activities",
                color="discipline",
                color_discrete_sequence=PLOTLY_COLORS,
                title="Activity count by discipline",
            )
            figure.update_layout(showlegend=False, height=330, margin=dict(t=55, b=20))
            st.plotly_chart(figure, use_container_width=True)
        with status_columns[1]:
            float_figure = px.histogram(
                context,
                x="total_float",
                nbins=40,
                color_discrete_sequence=["#2C7BB6"],
                labels={"total_float": "Total float (days)"},
                title="Total-float distribution",
            )
            float_figure.update_layout(height=330, margin=dict(t=55, b=20))
            st.plotly_chart(float_figure, use_container_width=True)

        st.markdown("## Top-level WBS timeline")
        timeline = px.timeline(
            bands,
            x_start="planned_start",
            x_end="planned_finish",
            y="wbs_area",
            color="wbs_area",
            hover_data=["activities"],
            color_discrete_sequence=PLOTLY_COLORS,
        )
        timeline.update_yaxes(autorange="reversed")
        timeline.update_layout(
            height=370,
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=25),
            xaxis_title="Planned date",
            yaxis_title="WBS area",
        )
        st.plotly_chart(timeline, use_container_width=True)

        if "percent_complete" in context:
            complete = int(context["percent_complete"].ge(100).sum())
            in_progress = int(context["percent_complete"].between(0.01, 99.99).sum())
            not_started = int(context["percent_complete"].le(0).sum())
            data_date = pd.to_datetime(context["data_date"], errors="coerce").max()
            st.markdown("## Data-date status")
            status_metrics = st.columns(4)
            with status_metrics[0]:
                metric_card(
                    "Data date",
                    f"{data_date:%d-%b-%Y}",
                    "synthetic status cut-off",
                )
            with status_metrics[1]:
                metric_card("● Complete", f"{complete:,}", "100%")
            with status_metrics[2]:
                metric_card("◆ In progress", f"{in_progress:,}", "between 0% and 100%")
            with status_metrics[3]:
                metric_card("○ Not started", f"{not_started:,}", "0%")

        st.markdown("## Critical path listing")
        st.dataframe(
            critical[
                [
                    "activity_id",
                    "activity_name",
                    "wbs_path",
                    "discipline",
                    "planned_duration",
                    "planned_start",
                    "planned_finish",
                    "total_float",
                    "free_float",
                ]
            ],
            hide_index=True,
            use_container_width=True,
            height=360,
        )
        st.caption(
            "Total float measures finish protection; free float measures protection "
            "before an immediate successor moves. Both are elapsed schedule days here."
        )
        footer()
    except (ScheduleRiskError, OSError, ValueError, KeyError) as exc:
        render_error(exc, "return to Schedule Input and correct the network logic")


main()
