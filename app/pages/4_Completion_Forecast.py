"""CPM-aware Monte Carlo completion forecast page."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.page_shell import (  # noqa: E402
    ensure_risk_register,
    page_header,
    require_schedule,
    setup_page,
)
from app.ui_components import (  # noqa: E402
    footer,
    metric_card,
    persist_session_artifacts,
    render_error,
)
from schedule_risk.exceptions import ScheduleRiskError  # noqa: E402
from schedule_risk.montecarlo import SimulationResult, simulate_completion  # noqa: E402


def _distribution_figure(result: SimulationResult) -> go.Figure:
    finish_dates = pd.to_datetime(result.finish_dates).sort_values()
    cdf = np.arange(1, len(finish_dates) + 1) / len(finish_dates)
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Histogram(
            x=finish_dates,
            nbinsx=40,
            name="Scenarios",
            marker_color="#2C7BB6",
            opacity=0.78,
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=finish_dates,
            y=cdf,
            name="Cumulative probability",
            mode="lines",
            line=dict(color="#173A57", width=3),
        ),
        secondary_y=True,
    )
    markers = {
        "planned_finish": ("Planned", "#5D6D7E"),
        "p50_date": ("P50", "#1B9E77"),
        "p80_date": ("P80", "#D89B2B"),
        "p90_date": ("P90", "#B83B3B"),
    }
    for key, (label, color) in markers.items():
        date = pd.Timestamp(result.summary[key])
        figure.add_vline(
            x=date.timestamp() * 1000,
            line_dash="dash",
            line_color=color,
            annotation_text=f"{label}<br>{date:%d-%b-%Y}",
            annotation_position="top",
        )
    figure.update_yaxes(title_text="Scenario count", secondary_y=False)
    figure.update_yaxes(
        title_text="Cumulative probability",
        tickformat=".0%",
        range=[0, 1],
        secondary_y=True,
    )
    figure.update_layout(
        height=470,
        margin=dict(l=40, r=40, t=45, b=35),
        legend=dict(orientation="h", y=1.12),
        bargap=0.04,
        xaxis_title="Project finish date",
    )
    return figure


def main() -> None:
    """Run and explain project completion simulation."""

    config = setup_page("Completion Forecast", "◔")
    page_header(
        "4 · Probabilistic finish",
        "Turn activity risk into a project completion range.",
        "Each scenario samples activity delay, recalculates FS/SS/FF logic, and "
        "records the finish date and activities that became critical.",
    )
    try:
        schedule = require_schedule()
        register = ensure_risk_register(schedule, config)
        model_bundle = st.session_state.model_bundle
        controls = st.columns([1, 1, 1.4])
        requested = controls[0].number_input(
            "Iterations",
            min_value=int(config["monte_carlo"]["minimum_iterations"]),
            max_value=5000,
            value=int(config["monte_carlo"]["iterations"]),
            step=100,
        )
        seed = controls[1].number_input(
            "Simulation seed",
            min_value=1,
            max_value=999_999,
            value=int(config["seed"]),
        )
        quick_stop = controls[2].toggle(
            "Stop after first batch",
            value=False,
            help=(
                "Cooperative cancellation: returns a clearly marked provisional "
                "forecast after the next completed batch."
            ),
        )
        effective_iterations = int(requested)
        if len(schedule) > config["performance"]["downscale_row_threshold"]:
            effective_iterations = min(
                effective_iterations,
                int(config["performance"]["downscaled_iterations"]),
            )
            st.warning(
                f"Scale guardrail: {len(schedule):,} activities exceeds the "
                f"{config['performance']['downscale_row_threshold']:,}-row envelope, "
                f"so this run is reduced to {effective_iterations:,} scenarios."
            )
        if st.button("Run simulation", type="primary", use_container_width=True):
            progress = st.progress(0, text="Compiling the precedence network…")

            def update(value: float, message: str) -> None:
                progress.progress(int(value * 100), text=message)

            simulation = simulate_completion(
                schedule,
                register,
                iterations=effective_iterations,
                seed=int(seed),
                residual_std_days=float(model_bundle["metadata"]["residual_std_days"]),
                timeout_seconds=float(config["monte_carlo"]["timeout_seconds"]),
                progress_callback=update,
                cancel_callback=(lambda: quick_stop),
                config=config,
            )
            st.session_state.simulation = simulation
            st.session_state.provisional = simulation.provisional
            persist_session_artifacts()
            progress.progress(
                100,
                text=f"{simulation.completed_iterations:,} scenarios summarized",
            )

        result = st.session_state.get("simulation")
        if not isinstance(result, SimulationResult):
            st.info(
                "Run the simulation to create the finish distribution, criticality "
                "index, and tornado drivers. The 800-activity demo typically completes "
                "in about one second on a laptop."
            )
            footer()
            return
        if result.provisional:
            st.markdown(
                (
                    '<div class="provisional-card"><strong>Provisional results</strong>'
                    f"<br>{result.completed_iterations:,} of "
                    f"{result.requested_iterations:,} scenarios completed before the "
                    "cancel/time boundary. Percentiles remain usable as an early view "
                    "but should not be issued as the final risk position.</div>"
                ),
                unsafe_allow_html=True,
            )

        summary = result.summary
        metrics = st.columns(4)
        with metrics[0]:
            metric_card(
                "Planned finish",
                f"{pd.Timestamp(summary['planned_finish']):%d-%b-%Y}",
                "deterministic date",
            )
        with metrics[1]:
            metric_card(
                "P50 finish",
                f"{pd.Timestamp(summary['p50_date']):%d-%b-%Y}",
                f"{summary['p50_variance_days']:+.0f} d vs planned",
            )
        with metrics[2]:
            metric_card(
                "P80 finish",
                f"{pd.Timestamp(summary['p80_date']):%d-%b-%Y}",
                f"{summary['p80_variance_days']:+.0f} d vs planned",
            )
        with metrics[3]:
            metric_card(
                "P90 finish",
                f"{pd.Timestamp(summary['p90_date']):%d-%b-%Y}",
                f"{summary['p90_variance_days']:+.0f} d vs planned",
            )
        st.plotly_chart(_distribution_figure(result), use_container_width=True)

        top_driver = result.tornado.iloc[0]
        area = str(top_driver["wbs_path"]).split(">")[1]
        st.info(
            f"P80 completion is {summary['p80_variance_days']:.0f} days after the "
            f"planned finish. {top_driver['discipline']} work in {area} contains the "
            "strongest sampled finish driver; prioritize path-protecting mitigation "
            "there before reducing risk on high-float activities."
        )

        columns = st.columns([1.05, 1])
        with columns[0]:
            st.markdown("### Activities most often critical")
            st.dataframe(
                result.criticality_index.head(25),
                hide_index=True,
                use_container_width=True,
                height=430,
                column_config={
                    "criticality_index": st.column_config.ProgressColumn(
                        "Criticality index",
                        min_value=0,
                        max_value=100,
                        format="%.0f%%",
                    )
                },
            )
        with columns[1]:
            st.markdown("### Tornado: finish drivers")
            tornado = result.tornado.head(15).sort_values("impact_score")
            figure = go.Figure(
                go.Bar(
                    x=tornado["impact_score"],
                    y=tornado["activity_id"],
                    orientation="h",
                    marker_color="#D89B2B",
                    customdata=tornado[["activity_name", "discipline"]],
                    hovertemplate=(
                        "%{y}<br>%{customdata[0]}<br>%{customdata[1]}"
                        "<br>Impact %{x:.3f}<extra></extra>"
                    ),
                )
            )
            figure.update_layout(
                height=430,
                margin=dict(l=15, r=20, t=10, b=35),
                xaxis_title="Finish sensitivity × mean sampled delay",
                yaxis_title="",
            )
            st.plotly_chart(figure, use_container_width=True)
        footer()
    except (ScheduleRiskError, OSError, ValueError, KeyError) as exc:
        render_error(exc, "re-score the current schedule or reduce simulation size")


main()
