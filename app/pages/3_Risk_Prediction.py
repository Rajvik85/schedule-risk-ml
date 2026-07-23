"""Ranked activity risk register and explainability page."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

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

TIER_ICON = {"High": "▲", "Medium": "◆", "Low": "●"}


def main() -> None:
    """Render risk scoring, filters, explanations, and limitations."""

    config = setup_page("Risk Prediction", "▲")
    page_header(
        "3 · Activity intelligence",
        "Prioritize the work that can hurt the date.",
        "The classifier flags major delay; the regressor estimates days. Drivers "
        "translate network and historical signals back into planner language.",
    )
    try:
        schedule = require_schedule()
        with st.spinner("Scoring the current schedule and preparing explanations…"):
            register = ensure_risk_register(schedule, config)
            persist_session_artifacts()
        bundle = st.session_state.model_bundle

        high = int(register["risk_tier"].eq("High").sum())
        medium = int(register["risk_tier"].eq("Medium").sum())
        low = int(register["risk_tier"].eq("Low").sum())
        exposure = float(register["expected_delay_days"].sum())
        critical = register["is_critical"].astype(bool)
        critical_high = (
            100 * register.loc[critical, "risk_tier"].eq("High").mean()
            if critical.any()
            else 0.0
        )
        metrics = st.columns(5)
        with metrics[0]:
            metric_card("▲ High", f"{high:,}", "immediate review")
        with metrics[1]:
            metric_card("◆ Medium", f"{medium:,}", "monitor/prepare")
        with metrics[2]:
            metric_card("● Low", f"{low:,}", "routine control")
        with metrics[3]:
            metric_card(
                "Expected exposure",
                f"{exposure:,.0f} d",
                "activity sum, not project slip",
            )
        with metrics[4]:
            metric_card(
                "Critical path high risk",
                f"{critical_high:.0f}%",
                "zero-float work",
            )

        st.markdown("## Ranked risk register")
        filter_columns = st.columns(4)
        disciplines = filter_columns[0].multiselect(
            "Discipline",
            sorted(register["discipline"].unique()),
        )
        areas = sorted(
            register["wbs_path"].astype(str).str.split(">").str[1].dropna().unique()
        )
        selected_areas = filter_columns[1].multiselect("WBS area", areas)
        contractors = filter_columns[2].multiselect(
            "Contractor",
            sorted(register["contractor"].unique()),
        )
        tiers = filter_columns[3].multiselect(
            "Risk tier",
            ["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
        filtered = register.copy()
        if disciplines:
            filtered = filtered.loc[filtered["discipline"].isin(disciplines)]
        if selected_areas:
            area_series = filtered["wbs_path"].astype(str).str.split(">").str[1]
            filtered = filtered.loc[area_series.isin(selected_areas)]
        if contractors:
            filtered = filtered.loc[filtered["contractor"].isin(contractors)]
        filtered = filtered.loc[filtered["risk_tier"].isin(tiers)]
        display = filtered[
            [
                "risk_rank",
                "risk_tier",
                "activity_id",
                "activity_name",
                "wbs_path",
                "discipline",
                "contractor",
                "total_float",
                "risk_probability",
                "expected_delay_days",
            ]
        ].copy()
        display["risk_tier"] = display["risk_tier"].map(
            lambda value: f"{TIER_ICON[value]} {value}"
        )
        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True,
            height=430,
            column_config={
                "risk_probability": st.column_config.ProgressColumn(
                    "Risk probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.0f%%",
                ),
                "expected_delay_days": st.column_config.NumberColumn(
                    "Expected delay",
                    format="%.1f d",
                ),
                "total_float": st.column_config.NumberColumn(
                    "Total float",
                    format="%.0f d",
                ),
            },
        )

        st.markdown("### Why is this activity ranked here?")
        if filtered.empty:
            st.info("No activities match the current filters.")
        else:
            labels = {
                f"{row.activity_id} · {row.activity_name}": row.activity_id
                for row in filtered.head(100).itertuples()
            }
            selected_label = st.selectbox("Activity", list(labels))
            row = register.loc[register["activity_id"].eq(labels[selected_label])].iloc[
                0
            ]
            driver_columns = st.columns(3)
            for index, column in enumerate(driver_columns, start=1):
                with column:
                    st.markdown(
                        (
                            '<div class="feature-card"><div class="metric-label">'
                            f"Driver {index}</div><p>{row[f'top_driver_{index}']}</p>"
                            "</div>"
                        ),
                        unsafe_allow_html=True,
                    )
            st.caption(
                f"Model output: {row['risk_probability']:.0%} probability of delay "
                f"> {bundle['metadata']['delay_threshold_days']:.0f} days; "
                f"{row['expected_delay_days']:.1f} expected delay days."
            )

        st.markdown("## Risk heatmap")
        heatmap_frame = register.assign(
            wbs_area=register["wbs_path"].astype(str).str.split(">").str[1]
        )
        pivot = heatmap_frame.pivot_table(
            index="wbs_area",
            columns="discipline",
            values="risk_probability",
            aggfunc="mean",
        )
        heatmap = px.imshow(
            pivot,
            text_auto=".0%",
            color_continuous_scale=[
                [0.0, "#E7F2EF"],
                [0.5, "#F6D58A"],
                [1.0, "#B83B3B"],
            ],
            zmin=0,
            zmax=1,
            aspect="auto",
            labels={"color": "Mean risk"},
        )
        heatmap.update_layout(height=390, margin=dict(t=25, b=20))
        st.plotly_chart(heatmap, use_container_width=True)

        st.markdown("## What the model learned")
        importance = bundle["feature_importance"].head(12).sort_values("importance")
        importance_figure = px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            error_x="spread",
            color_discrete_sequence=["#2C7BB6"],
            labels={"importance": "Permutation importance", "feature": ""},
        )
        importance_figure.update_layout(height=410, margin=dict(t=20, b=20))
        st.plotly_chart(importance_figure, use_container_width=True)
        st.info(
            "Float, contractor history, procurement exposure, discipline, and merge "
            "complexity dominate—matching scheduler intuition. The model's value is "
            "quantifying their combined effect consistently across 800 activities."
        )
        with st.expander("Model limitations and responsible use"):
            card = bundle["metadata"]["model_card"]
            st.markdown(
                f"""
                **Intended use:** {card['intended_use']}

                **Training data:** {card['training_data']}

                **Limitations:** {card['limitations']}

                **Failure modes:** {card['failure_modes']}

                The output is a prioritization and probabilistic planning aid. It is
                not a contractual forecast, an automatic change instruction, or a
                substitute for scheduler and construction-team judgment.
                """
            )
        footer()
    except (ScheduleRiskError, OSError, ValueError, KeyError) as exc:
        render_error(
            exc, "load a validated schedule and working model on Schedule Input"
        )


main()
