"""Reusable product UI components and safe session artifacts."""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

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
            temporary.replace(target)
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
    temporary_json.replace(target_json)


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
                json.dumps(simulation, default=str, indent=2),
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
