"""Report export tests."""

from __future__ import annotations

from io import BytesIO

from openpyxl import load_workbook

from schedule_risk.montecarlo import simulate_completion
from schedule_risk.report_export import build_excel_report, build_html_report
from schedule_risk.schedule_generator import generate_live_schedule


def test_excel_and_html_reports_are_complete() -> None:
    """Exports contain formatted worksheets, inline chart runtime, and audit stamp."""

    schedule = generate_live_schedule(activity_count=70, seed=41)
    risk = schedule.copy()
    risk.insert(0, "risk_rank", range(1, len(risk) + 1))
    risk["risk_probability"] = 0.5
    risk["expected_delay_days"] = 7.0
    risk["risk_tier"] = "Medium"
    simulation = simulate_completion(schedule, risk, iterations=30, seed=4)
    excel = build_excel_report(risk, simulation)
    workbook = load_workbook(BytesIO(excel))
    assert {"Risk Register", "Monte Carlo Summary", "Traceability"}.issubset(
        workbook.sheetnames
    )
    report = build_html_report(risk, simulation, narrative="Test narrative")
    assert "<!doctype html>" in report
    assert "Test narrative" in report
    assert "plotly" in report.lower()
    assert "Traceability" in report
