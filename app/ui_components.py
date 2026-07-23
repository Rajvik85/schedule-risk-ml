"""Reusable product UI components and safe session artifacts."""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from schedule_risk import __version__
from schedule_risk.utils import dataframe_hash


def init_session() -> None:
    """Initialize per-browser state without writing shared project files."""

    defaults: dict[str, Any] = {
        "schedule": None,
        "risk_register": None,
        "simulation": None,
        "mitigation_plans": [],
        "model_ready": False,
        "model_bundle": None,
        "provisional": False,
        "artifact_dir": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state.artifact_dir is None:
        st.session_state.artifact_dir = tempfile.mkdtemp(
            prefix="schedule-risk-session-"
        )


def status_sidebar() -> None:
    """Render data/model status and the recovery escape hatch."""

    schedule = st.session_state.get("schedule")
    model_ready = st.session_state.get("model_ready", False)
    st.sidebar.markdown("### Workspace status")
    st.sidebar.markdown(
        f"{'✅' if schedule is not None else '○'} Schedule "
        f"{'loaded' if schedule is not None else 'not loaded'}"
    )
    st.sidebar.markdown(
        f"{'✅' if model_ready else '○'} Model "
        f"{'ready' if model_ready else 'not loaded'}"
    )
    if schedule is not None:
        st.sidebar.caption(
            f"{len(schedule):,} activities · {dataframe_hash(schedule)[:8]}"
        )
    st.sidebar.divider()
    st.sidebar.download_button(
        "⬇ Export everything computed",
        data=build_artifact_zip(),
        file_name="schedule-risk-session-artifacts.zip",
        mime="application/zip",
        use_container_width=True,
        help="A recovery bundle of every result currently held in this session.",
    )
    st.sidebar.caption(f"Schedule Risk ML · v{__version__}")


def metric_card(label: str, value: str, note: str = "") -> None:
    """Render a compact KPI card.

    Args:
        label: Short KPI name.
        value: Formatted value.
        note: Optional supporting context.
    """

    st.markdown(
        (
            '<div class="metric-card">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f'<div style="color:#61758a;font-size:.76rem">{note}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_error(
    exc: Exception, action: str = "review the input and try again"
) -> None:
    """Render an expected failure without exposing a traceback.

    Args:
        exc: Caught exception.
        action: User-facing recovery action.
    """

    st.markdown(
        (
            '<div class="error-card"><strong>We could not complete this step.</strong>'
            f"<br>{str(exc)}<br><small>Next: {action}.</small></div>"
        ),
        unsafe_allow_html=True,
    )


def footer() -> None:
    """Render the semantic-version and synthetic-data footer."""

    st.markdown(
        (
            '<div class="footer">Schedule Risk ML v'
            f"{__version__} · Synthetic data only · Offline-first portfolio prototype"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def persist_session_artifacts() -> None:
    """Checkpoint computed results inside the session's temporary folder."""

    artifact_dir = Path(st.session_state.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for state_key in ("schedule", "risk_register"):
        frame = st.session_state.get(state_key)
        if isinstance(frame, pd.DataFrame):
            target = artifact_dir / f"{state_key}.csv"
            temporary = target.with_suffix(".csv.tmp")
            frame.to_csv(temporary, index=False)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            temporary.replace(target)
    simulation = st.session_state.get("simulation")
    if hasattr(simulation, "to_serializable"):
        simulation_target = artifact_dir / "simulation.json"
        simulation_temporary = simulation_target.with_suffix(".json.tmp")
        simulation_temporary.write_text(
            json.dumps(simulation.to_serializable(), default=str, indent=2),
            encoding="utf-8",
        )
        with simulation_temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        simulation_temporary.replace(simulation_target)
    metadata = {
        "version": __version__,
        "model_ready": st.session_state.get("model_ready", False),
        "provisional": st.session_state.get("provisional", False),
        "mitigation_plans": st.session_state.get("mitigation_plans", []),
    }
    target_json = artifact_dir / "session.json"
    temporary_json = target_json.with_suffix(".json.tmp")
    temporary_json.write_text(
        json.dumps(metadata, default=str, indent=2), encoding="utf-8"
    )
    with temporary_json.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary_json.replace(target_json)


def restore_artifact_zip(content: bytes) -> list[str]:
    """Restore CSV/JSON results from a previously exported recovery archive.

    Archive members are read in memory, path traversal is rejected, and only
    known artifact names are accepted.

    Args:
        content: Recovery ZIP bytes.

    Returns:
        Names of restored session objects.
    """

    if len(content) > 50 * 1024 * 1024:
        raise ValueError("Recovery bundle exceeds the 50 MB safety limit.")
    restored: list[str] = []
    allowed = {
        "schedule.csv": "schedule",
        "risk_register.csv": "risk_register",
        "simulation.json": "simulation",
        "mitigation-comparison.json": None,
        "session.json": None,
    }
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if len(archive.infolist()) > 10:
            raise ValueError("Recovery bundle contains too many files.")
        for member in archive.infolist():
            name = Path(member.filename).name
            if member.filename != name or name not in allowed:
                raise ValueError(
                    "Recovery bundle contains an unexpected or unsafe path."
                )
            if member.file_size > 40 * 1024 * 1024:
                raise ValueError(f"Recovery artifact '{name}' is too large.")
            state_key = allowed[name]
            if state_key in {"schedule", "risk_register"}:
                frame = pd.read_csv(io.BytesIO(archive.read(member)))
                for column in (
                    "planned_start",
                    "planned_finish",
                    "actual_start",
                    "actual_finish",
                    "data_date",
                ):
                    if column in frame:
                        frame[column] = pd.to_datetime(frame[column], errors="coerce")
                st.session_state[state_key] = frame
                restored.append(str(state_key))
            elif name == "session.json":
                metadata = json.loads(archive.read(member))
                st.session_state.model_ready = bool(
                    metadata.get("model_ready", st.session_state.model_ready)
                )
            elif name == "simulation.json":
                from schedule_risk.montecarlo import SimulationResult

                payload = json.loads(archive.read(member))
                summary = payload["summary"]
                for key in ("planned_finish", "p50_date", "p80_date", "p90_date"):
                    summary[key] = pd.Timestamp(summary[key])
                st.session_state.simulation = SimulationResult(
                    finish_offsets=np.asarray(payload["finish_offsets"], dtype=float),
                    finish_dates=pd.Series(
                        pd.to_datetime(payload["finish_dates"]),
                        name="finish_date",
                    ),
                    summary=summary,
                    criticality_index=pd.DataFrame(payload["criticality_index"]),
                    tornado=pd.DataFrame(payload["tornado"]),
                    completed_iterations=int(payload["completed_iterations"]),
                    requested_iterations=int(payload["requested_iterations"]),
                    provisional=bool(payload["provisional"]),
                )
                restored.append("simulation")
    persist_session_artifacts()
    return restored


def build_artifact_zip() -> bytes:
    """Build an in-memory recovery archive from current session state."""

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for state_key in ("schedule", "risk_register"):
            frame = st.session_state.get(state_key)
            if isinstance(frame, pd.DataFrame):
                archive.writestr(f"{state_key}.csv", frame.to_csv(index=False))
        simulation = st.session_state.get("simulation")
        if simulation is not None:
            archive.writestr(
                "simulation.json",
                json.dumps(
                    (
                        simulation.to_serializable()
                        if hasattr(simulation, "to_serializable")
                        else simulation
                    ),
                    default=str,
                    indent=2,
                ),
            )
        mitigation = st.session_state.get("latest_mitigation")
        if mitigation is not None and hasattr(mitigation, "comparison"):
            archive.writestr(
                "mitigation-comparison.json",
                json.dumps(
                    {
                        "comparison": mitigation.comparison,
                        "cost_notes": mitigation.cost_notes,
                    },
                    default=str,
                    indent=2,
                ),
            )
        archive.writestr(
            "session.json",
            json.dumps(
                {
                    "version": __version__,
                    "model_ready": st.session_state.get("model_ready", False),
                    "provisional": st.session_state.get("provisional", False),
                },
                indent=2,
            ),
        )
    return buffer.getvalue()


def risk_label(probability: float, high: float, medium: float) -> str:
    """Return icon-paired risk tier text."""

    if probability >= high:
        return "▲ High"
    if probability >= medium:
        return "◆ Medium"
    return "● Low"
