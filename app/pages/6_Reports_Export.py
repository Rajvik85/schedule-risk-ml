"""Configurable report preview and export page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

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
from app.ui_components import footer, render_error  # noqa: E402
from schedule_risk.exceptions import ScheduleRiskError  # noqa: E402
from schedule_risk.mitigation import MitigationResult  # noqa: E402
from schedule_risk.montecarlo import SimulationResult  # noqa: E402
from schedule_risk.report_export import (  # noqa: E402
    build_excel_report,
    build_html_report,
)


def main() -> None:
    """Configure, render, and download planner-grade artifacts."""

    config = setup_page("Reports & Export", "⬇")
    page_header(
        "6 · Decision record",
        "Package the evidence for the risk review.",
        "Create a color-tiered Excel workbook, a self-contained HTML briefing, "
        "and a scored CSV—with version, timestamp, config hash, and input hash.",
    )
    try:
        schedule = require_schedule()
        register = ensure_risk_register(schedule, config)
        simulation = st.session_state.get("simulation")
        if not isinstance(simulation, SimulationResult):
            simulation = None
        mitigation = st.session_state.get("latest_mitigation")
        if not isinstance(mitigation, MitigationResult):
            mitigation = None

        st.markdown("## Configure report")
        section_labels = {
            "Executive summary": "executive",
            "Completion forecast": "forecast",
            "Top-25 risk register": "risk_register",
            "Driver analysis": "drivers",
            "Mitigation comparison": "mitigation",
            "Recommendations": "recommendations",
        }
        selected_labels = st.multiselect(
            "Sections",
            list(section_labels),
            default=[
                "Executive summary",
                "Completion forecast",
                "Top-25 risk register",
                "Driver analysis",
                "Recommendations",
            ],
        )
        narrative = st.text_area(
            "Executive narrative",
            value=(
                "This probabilistic review prioritizes low-float, contractor, "
                "procurement, and merge-point exposure. Dates should be read with the "
                "approved schedule narrative and current field constraints."
            ),
            height=120,
            max_chars=2000,
        )
        if simulation is None and any(
            label in selected_labels
            for label in ("Completion forecast", "Driver analysis")
        ):
            st.warning(
                "No completion simulation is stored. Forecast/driver sections will "
                "be omitted until Completion Forecast is run."
            )
        if mitigation is None and "Mitigation comparison" in selected_labels:
            st.warning("No mitigation result is stored. That section will be omitted.")

        if st.button(
            "Build report preview",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Formatting planner-grade report artifacts…"):
                enabled = {section_labels[label] for label in selected_labels}
                st.session_state.report_html = build_html_report(
                    register,
                    simulation,
                    mitigation,
                    narrative=narrative,
                    sections=enabled,
                    config=config,
                )
                st.session_state.report_excel = build_excel_report(
                    register,
                    simulation,
                    mitigation,
                    config=config,
                )
            st.success("Report artifacts are ready.")

        scored_csv = register.to_csv(index=False).encode("utf-8")
        download_columns = st.columns(3)
        with download_columns[0]:
            st.download_button(
                "Download scored CSV",
                scored_csv,
                file_name="scored-schedule.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with download_columns[1]:
            st.download_button(
                "Download Excel report",
                st.session_state.get("report_excel", b""),
                file_name="schedule-risk-report.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                ),
                use_container_width=True,
                disabled="report_excel" not in st.session_state,
            )
        with download_columns[2]:
            report_html = st.session_state.get("report_html", "")
            st.download_button(
                "Download self-contained HTML",
                report_html.encode("utf-8"),
                file_name="schedule-risk-report.html",
                mime="text/html",
                use_container_width=True,
                disabled=not bool(report_html),
            )

        if st.session_state.get("report_html"):
            st.markdown("## HTML preview")
            components.html(
                st.session_state.report_html,
                height=760,
                scrolling=True,
            )
        else:
            st.info(
                "Choose sections and build the preview. Downloads remain in memory; "
                "partial files are never written to shared storage."
            )

        st.markdown("## Export contents")
        contents = pd.DataFrame(
            [
                {
                    "artifact": "Excel",
                    "contents": (
                        "Risk register, Monte Carlo summary, criticality, drivers, "
                        "mitigation deltas, traceability"
                    ),
                    "available": (
                        "Yes" if st.session_state.get("report_excel") else "Build first"
                    ),
                },
                {
                    "artifact": "HTML",
                    "contents": (
                        "Executive narrative, inline Plotly distribution, top risks, "
                        "drivers, recommendations, traceability"
                    ),
                    "available": (
                        "Yes" if st.session_state.get("report_html") else "Build first"
                    ),
                },
                {
                    "artifact": "CSV",
                    "contents": (
                        "All activity scores, tiers, expected delay, and drivers"
                    ),
                    "available": "Yes",
                },
            ]
        )
        st.dataframe(contents, hide_index=True, use_container_width=True)
        footer()
    except (ScheduleRiskError, OSError, ValueError, KeyError) as exc:
        render_error(exc, "ensure scoring is complete and rebuild the report")


main()
