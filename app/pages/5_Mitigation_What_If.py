"""Mitigation action builder and before/after analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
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
from schedule_risk.mitigation import MitigationResult, evaluate_mitigation  # noqa: E402
from schedule_risk.network import parse_predecessors  # noqa: E402


def _overlay(result: MitigationResult) -> go.Figure:
    figure = go.Figure()
    figure.add_histogram(
        x=pd.to_datetime(result.before_simulation.finish_dates),
        nbinsx=35,
        name="Before",
        opacity=0.55,
        marker_color="#B83B3B",
    )
    figure.add_histogram(
        x=pd.to_datetime(result.after_simulation.finish_dates),
        nbinsx=35,
        name="After",
        opacity=0.58,
        marker_color="#1B9E77",
    )
    figure.update_layout(
        barmode="overlay",
        height=420,
        margin=dict(l=35, r=15, t=35, b=35),
        xaxis_title="Project finish date",
        yaxis_title="Scenario count",
        legend=dict(orientation="h", y=1.12),
    )
    return figure


def main() -> None:
    """Build, evaluate, save, and compare mitigation plans."""

    config = setup_page("Mitigation What-If", "↻")
    page_header(
        "5 · Decision support",
        "Test the recovery logic before spending the money.",
        "Apply realistic planner actions, re-score the changed attributes, and "
        "propagate the modified durations/logic through the same Monte Carlo engine.",
    )
    try:
        schedule = require_schedule()
        register = ensure_risk_register(schedule, config)
        bundle = st.session_state.model_bundle
        st.markdown("## Action builder")
        candidates = register.head(150)
        label_to_id = {
            (
                f"{row.risk_rank:03d} · {row.activity_id} · " f"{row.activity_name}"
            ): row.activity_id
            for row in candidates.itertuples()
        }
        selected_labels = st.multiselect(
            "Activities from the ranked risk register",
            list(label_to_id),
            max_selections=20,
        )
        selected_ids = [label_to_id[label] for label in selected_labels]
        action_label = st.selectbox(
            "Action",
            [
                "Reassign contractor",
                "Add crew",
                "De-risk procurement",
                "Change relationship lag",
            ],
        )
        action: dict[str, object] = {"activity_ids": selected_ids}
        if action_label == "Reassign contractor":
            action["action"] = "contractor_swap"
            action["contractor"] = st.selectbox(
                "Replacement contractor",
                sorted(schedule["contractor"].unique()),
            )
            st.caption(
                "Changes the contractor identity and historical profile; mobilization "
                "and commercial transfer cost remain a decision note."
            )
        elif action_label == "Add crew":
            action["action"] = "crew_add"
            action["added_crew"] = st.number_input(
                "Additional crew per selected activity",
                min_value=1,
                max_value=30,
                value=4,
            )
            st.caption(
                "Duration compression follows a configurable diminishing-returns curve "
                "and cannot exceed the configured maximum reduction."
            )
        elif action_label == "De-risk procurement":
            action["action"] = "derisk_procurement"
            st.caption(
                "Assumes the material is secured, inspected, and available before the "
                "need date; it does not erase the relationship logic."
            )
        else:
            action["action"] = "lag_change"
            if len(selected_ids) != 1:
                st.warning("Select exactly one successor activity for a lag change.")
            else:
                successor = schedule.set_index("activity_id").loc[selected_ids[0]]
                predecessor_ids = [
                    item.activity_id
                    for item in parse_predecessors(successor["predecessors"])
                ]
                if predecessor_ids:
                    action["predecessor_id"] = st.selectbox(
                        "Predecessor relationship",
                        predecessor_ids,
                    )
                else:
                    st.warning(
                        "The selected activity has no predecessor to resequence."
                    )
                action["new_lag"] = st.number_input(
                    "New lag (days)",
                    min_value=-30,
                    max_value=60,
                    value=0,
                )
                st.caption(
                    "Negative lag can create constructability risk. The result always "
                    "carries a planner confirmation note."
                )

        iterations = st.slider(
            "What-if simulation scenarios",
            min_value=250,
            max_value=1500,
            value=500,
            step=250,
        )
        if st.button("Apply & re-run", type="primary", use_container_width=True):
            if not selected_ids:
                raise ValueError(
                    "Select at least one activity before applying an action."
                )
            with st.spinner("Re-scoring and propagating the mitigation through CPM…"):
                result = evaluate_mitigation(
                    schedule,
                    [action],
                    bundle,
                    iterations=iterations,
                    config=config,
                )
                st.session_state.latest_mitigation = result
                persist_session_artifacts()

        result = st.session_state.get("latest_mitigation")
        if not isinstance(result, MitigationResult):
            st.info(
                "Choose a ranked activity and action to produce a before/after P80 "
                "comparison. No change is written back to the source schedule."
            )
        else:
            st.markdown("## Before / after")
            comparison = result.comparison
            metrics = st.columns(4)
            with metrics[0]:
                metric_card(
                    "P80 shift",
                    f"{comparison['p80_shift_days']:+.1f} d",
                    "negative is earlier",
                )
            with metrics[1]:
                metric_card(
                    "▲ High risk",
                    (
                        f"{int(comparison['high_risk_before'])} → "
                        f"{int(comparison['high_risk_after'])}"
                    ),
                    f"{comparison['high_risk_change']:+.0f} activities",
                )
            with metrics[2]:
                metric_card(
                    "Exposure before",
                    f"{comparison['expected_delay_before']:,.0f} d",
                    "activity-level sum",
                )
            with metrics[3]:
                metric_card(
                    "Exposure after",
                    f"{comparison['expected_delay_after']:,.0f} d",
                    "activity-level sum",
                )
            st.plotly_chart(_overlay(result), use_container_width=True)
            for note in result.cost_notes:
                st.warning(f"◆ {note}")
            st.markdown("### Largest activity-level changes")
            st.dataframe(
                result.risk_deltas.head(30),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "probability_delta": st.column_config.NumberColumn(
                        "Risk Δ",
                        format="%+.1%",
                    ),
                    "expected_delay_delta": st.column_config.NumberColumn(
                        "Expected delay Δ",
                        format="%+.1f d",
                    ),
                },
            )

            plan_columns = st.columns([1.4, 1])
            plan_name = plan_columns[0].text_input(
                "Plan name",
                value=f"Plan {len(st.session_state.mitigation_plans) + 1}",
            )
            if plan_columns[1].button(
                "Save plan",
                use_container_width=True,
                disabled=len(st.session_state.mitigation_plans) >= 3,
            ):
                st.session_state.mitigation_plans.append(
                    {
                        "name": plan_name.strip()
                        or f"Plan {len(st.session_state.mitigation_plans) + 1}",
                        **comparison,
                        "cost_note": " | ".join(result.cost_notes),
                    }
                )
                st.success("Mitigation plan saved for comparison.")

        if st.session_state.mitigation_plans:
            st.markdown("## Saved plan comparison")
            st.dataframe(
                pd.DataFrame(st.session_state.mitigation_plans),
                hide_index=True,
                use_container_width=True,
            )
            st.caption("Up to three plans are retained in this browser session.")
        footer()
    except (ScheduleRiskError, OSError, ValueError, KeyError) as exc:
        render_error(exc, "check the selected activities and action parameters")


main()
