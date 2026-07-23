"""Planner-grade Excel and self-contained HTML risk report exports."""

from __future__ import annotations

import html
import json
import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from openpyxl import load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from schedule_risk.mitigation import MitigationResult, SimulationResult
from schedule_risk.utils import load_config, traceability_stamp

TIER_ICON = {"High": "▲", "Medium": "◆", "Low": "●"}
TIER_FILL = {"High": "F4CCCC", "Medium": "FCE5CD", "Low": "D9EAD3"}


def _stamp_frame(stamp: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"field": key, "value": value} for key, value in stamp.items()]
    )


def _autosize_sheet(sheet: Any, maximum: int = 45) -> None:
    for index, column in enumerate(sheet.columns, start=1):
        values = [str(cell.value or "") for cell in column[:250]]
        width = min(maximum, max([len(value) for value in values] + [8]) + 2)
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions


def build_excel_report(
    risk_register: pd.DataFrame,
    simulation: SimulationResult | None = None,
    mitigation: MitigationResult | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> bytes:
    """Build a formatted Excel workbook entirely in memory.

    Args:
        risk_register: Ranked activity risk table.
        simulation: Optional completion forecast.
        mitigation: Optional before/after result.
        config: Optional central configuration.

    Returns:
        XLSX bytes.
    """

    cfg = config or load_config()
    stamp = traceability_stamp(risk_register, cfg)
    export_register = risk_register.copy()
    export_register.insert(
        export_register.columns.get_loc("risk_tier"),
        "risk_status",
        export_register["risk_tier"].map(TIER_ICON).fillna("○"),
    )
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        export_register.to_excel(writer, sheet_name="Risk Register", index=False)
        _stamp_frame(stamp).to_excel(writer, sheet_name="Traceability", index=False)
        if simulation is not None:
            pd.DataFrame(
                [
                    {"metric": key, "value": value}
                    for key, value in simulation.summary.items()
                ]
            ).to_excel(writer, sheet_name="Monte Carlo Summary", index=False)
            simulation.criticality_index.to_excel(
                writer,
                sheet_name="Criticality Index",
                index=False,
            )
            simulation.tornado.head(50).to_excel(
                writer,
                sheet_name="Risk Drivers",
                index=False,
            )
        if mitigation is not None:
            pd.DataFrame(
                [
                    {"metric": key, "value": value}
                    for key, value in mitigation.comparison.items()
                ]
            ).to_excel(writer, sheet_name="Mitigation Summary", index=False)
            mitigation.risk_deltas.to_excel(
                writer,
                sheet_name="Mitigation Deltas",
                index=False,
            )
    buffer.seek(0)
    workbook = load_workbook(buffer)
    header_fill = PatternFill("solid", fgColor="173A57")
    header_font = Font(color="FFFFFF", bold=True)
    for sheet in workbook.worksheets:
        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(vertical="center")
        _autosize_sheet(sheet)
    risk_sheet = workbook["Risk Register"]
    tier_column = None
    for cell in risk_sheet[1]:
        if cell.value == "risk_tier":
            tier_column = cell.column
            break
    if tier_column:
        letter = get_column_letter(tier_column)
        last_row = risk_sheet.max_row
        for tier, color in TIER_FILL.items():
            risk_sheet.conditional_formatting.add(
                f"A2:{get_column_letter(risk_sheet.max_column)}{last_row}",
                FormulaRule(
                    formula=[f'${letter}2="{tier}"'],
                    fill=PatternFill("solid", fgColor=color),
                ),
            )
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def _recommendations(risk_register: pd.DataFrame) -> list[str]:
    high = risk_register.loc[risk_register["risk_tier"].eq("High")]
    if high.empty:
        return [
            "Maintain routine look-ahead reviews; no activity crosses the "
            "high-risk threshold."
        ]
    discipline = str(high["discipline"].value_counts().index[0])
    contractor = str(high["contractor"].value_counts().index[0])
    procurement_count = int(high["procurement_dependency"].astype(bool).sum())
    recommendations = [
        f"Run a discipline-led recovery review for {discipline}, which has the "
        "largest concentration of high-risk activities.",
        f"Agree a measurable two-week look-ahead with {contractor}; verify constraints "
        "and commitments activity by activity.",
    ]
    if procurement_count:
        recommendations.append(
            f"Expedite and independently verify need dates for {procurement_count} "
            "high-risk procurement-dependent activities."
        )
    recommendations.append(
        "Protect zero/low-float merge points first; local recovery away from the "
        "driving path may not improve the project P80."
    )
    return recommendations


def build_html_report(
    risk_register: pd.DataFrame,
    simulation: SimulationResult | None = None,
    mitigation: MitigationResult | None = None,
    *,
    narrative: str = "",
    sections: set[str] | None = None,
    config: dict[str, Any] | None = None,
) -> str:
    """Build a self-contained executive HTML risk report.

    Args:
        risk_register: Ranked activity risk table.
        simulation: Optional completion forecast.
        mitigation: Optional before/after result.
        narrative: User-provided executive context.
        sections: Optional section allowlist.
        config: Optional central configuration.

    Returns:
        Complete HTML document with inline Plotly runtime.
    """

    cfg = config or load_config()
    enabled = sections or {
        "executive",
        "forecast",
        "risk_register",
        "drivers",
        "mitigation",
        "recommendations",
    }
    stamp = traceability_stamp(risk_register, cfg)
    high = int(risk_register["risk_tier"].eq("High").sum())
    medium = int(risk_register["risk_tier"].eq("Medium").sum())
    exposure = float(risk_register["expected_delay_days"].sum())
    blocks: list[str] = []
    if "executive" in enabled:
        escaped_narrative = html.escape(narrative).replace("\n", "<br>")
        executive_narrative = escaped_narrative or (
            "This report prioritizes planner review; it does not replace "
            "approved contractual schedule governance."
        )
        blocks.append(
            f"""
            <section><h2>Executive summary</h2>
              <div class="kpis">
                <div><span>▲ High risk</span><strong>{high:,}</strong></div>
                <div><span>◆ Medium risk</span><strong>{medium:,}</strong></div>
                <div><span>Expected exposure</span>
                <strong>{exposure:,.0f} d</strong></div>
              </div>
              <p>{executive_narrative}</p>
            </section>
            """
        )
    if "forecast" in enabled and simulation is not None:
        finish_dates = pd.to_datetime(simulation.finish_dates)
        figure = go.Figure()
        figure.add_histogram(
            x=finish_dates,
            nbinsx=35,
            marker_color="#2C7BB6",
            opacity=0.86,
            name="Scenarios",
        )
        marker_colors = {"P50": "#1B9E77", "P80": "#D89B2B", "P90": "#B83B3B"}
        for label in ("P50", "P80", "P90"):
            date = simulation.summary[f"{label.lower()}_date"]
            figure.add_vline(
                x=pd.Timestamp(date).timestamp() * 1000,
                line_dash="dash",
                line_color=marker_colors[label],
                annotation_text=f"{label} {pd.Timestamp(date):%d-%b-%Y}",
            )
        figure.update_layout(
            title="Project finish-date distribution",
            xaxis_title="Finish date",
            yaxis_title="Scenario count",
            template="plotly_white",
            height=430,
            margin=dict(l=50, r=25, t=65, b=50),
        )
        chart = figure.to_html(
            full_html=False,
            include_plotlyjs=True,
            config={"displayModeBar": False, "responsive": True},
        )
        provisional = (
            "<p class='provisional'>Provisional result: computation stopped at the "
            "time/cancel boundary after "
            f"{simulation.completed_iterations:,} scenarios.</p>"
            if simulation.provisional
            else ""
        )
        blocks.append(
            f"<section><h2>Completion forecast</h2>{provisional}{chart}</section>"
        )
    if "risk_register" in enabled:
        table = risk_register.head(25).copy()
        table["risk_tier"] = table["risk_tier"].map(
            lambda value: f"{TIER_ICON.get(value, '○')} {value}"
        )
        selected = [
            "risk_rank",
            "risk_tier",
            "activity_id",
            "activity_name",
            "discipline",
            "contractor",
            "total_float",
            "risk_probability",
            "expected_delay_days",
        ]
        table["risk_probability"] = table["risk_probability"].map(
            lambda value: f"{value:.0%}"
        )
        blocks.append(
            "<section><h2>Top 25 activity risks</h2>"
            + table[selected].to_html(index=False, border=0, escape=True)
            + "</section>"
        )
    if "drivers" in enabled and simulation is not None:
        drivers = simulation.tornado.head(12)[
            [
                "activity_id",
                "activity_name",
                "discipline",
                "finish_correlation",
                "mean_sampled_delay",
            ]
        ]
        blocks.append(
            "<section><h2>Schedule driver analysis</h2>"
            "<p>Drivers combine sampled activity delay with correlation to project "
            "finish; a high-risk activity with float may rank below a lower-risk "
            "activity that repeatedly drives the completion path.</p>"
            + drivers.to_html(index=False, border=0, escape=True)
            + "</section>"
        )
    if "mitigation" in enabled and mitigation is not None:
        blocks.append(
            "<section><h2>Mitigation comparison</h2>"
            + pd.DataFrame(
                [
                    {"metric": key.replace("_", " ").title(), "value": value}
                    for key, value in mitigation.comparison.items()
                ]
            ).to_html(index=False, border=0, escape=True)
            + "<ul>"
            + "".join(f"<li>{html.escape(note)}</li>" for note in mitigation.cost_notes)
            + "</ul></section>"
        )
    if "recommendations" in enabled:
        blocks.append(
            "<section><h2>Recommended planner actions</h2><ol>"
            + "".join(
                f"<li>{html.escape(item)}</li>"
                for item in _recommendations(risk_register)
            )
            + "</ol></section>"
        )
    stamp_json = html.escape(json.dumps(stamp, indent=2))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Schedule Risk ML Report</title>
<style>
body{{margin:0;background:#eef3f7;color:#14283d;
font:15px/1.55 Arial,sans-serif}}
main{{max-width:1100px;margin:0 auto;background:white;
min-height:100vh;padding:38px 48px}}
header{{background:#11283f;color:white;padding:28px 34px;border-radius:15px}}
header h1{{margin:0;color:white}} header p{{color:#cad8e5}}
h2{{color:#173a57;border-bottom:2px solid #d89b2b;padding-bottom:8px}}
section{{margin:34px 0}}
.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
.kpis div{{border:1px solid #d8e0e8;border-radius:10px;padding:14px}}
.kpis span{{display:block;color:#61758a;font-size:12px;font-weight:bold}}
.kpis strong{{font-size:24px}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th{{background:#173a57;color:white;text-align:left}}
th,td{{padding:8px;border:1px solid #d8e0e8}}
tr:nth-child(even){{background:#f6f8fb}}
.provisional{{background:#fff5d8;padding:10px;
border-left:4px solid #d89b2b}}
footer{{color:#61758a;border-top:1px solid #d8e0e8;padding-top:18px;font-size:11px}}
@media(max-width:700px){{main{{padding:20px}}.kpis{{grid-template-columns:1fr}}}}
</style></head><body><main>
<header><h1>Schedule Risk Intelligence Report</h1>
<p>CPM-aware activity risk, probabilistic completion, and mitigation evidence
</p></header>
{''.join(blocks)}
<footer><strong>Traceability</strong><pre>{stamp_json}</pre>
Synthetic portfolio data only. Planner judgment and approved change control
remain authoritative.
</footer></main></body></html>"""


def write_atomic_bytes(path: Path, content: bytes) -> Path:
    """Write bytes with fsync and atomic rename.

    Args:
        path: Final destination.
        content: Complete file content.

    Returns:
        Final path.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary_name).replace(path)
    finally:
        temporary = Path(temporary_name)
        if temporary.exists():
            temporary.unlink()
    return path


def write_atomic_text(path: Path, content: str) -> Path:
    """Write UTF-8 text with atomic completion semantics.

    Args:
        path: Final destination.
        content: Complete text.

    Returns:
        Final path.
    """

    return write_atomic_bytes(path, content.encode("utf-8"))
