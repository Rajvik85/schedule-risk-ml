"""Shared page setup and data/model helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.styles import apply_styles
from app.ui_components import init_session, status_sidebar
from schedule_risk.model import load_model_bundle
from schedule_risk.predict import score_schedule
from schedule_risk.utils import load_config, mapping_hash

ROOT = Path(__file__).resolve().parents[1]


def setup_page(title: str, icon: str = "◈") -> dict[str, Any]:
    """Initialize page chrome, theme, state, and configuration.

    Args:
        title: Browser/page title.
        icon: Text-safe page icon.

    Returns:
        Loaded application configuration.
    """

    st.set_page_config(
        page_title=f"{title} · Schedule Risk ML",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_styles(st)
    init_session()
    status_sidebar()
    return load_config(ROOT / "config.yaml")


def page_header(eyebrow: str, title: str, description: str) -> None:
    """Render a consistent compact page header."""

    st.markdown(
        (
            '<section class="hero" style="padding:1.4rem 1.7rem">'
            f'<div class="eyebrow">{eyebrow}</div>'
            f'<h1 style="font-size:2rem">{title}</h1>'
            f"<p>{description}</p></section>"
        ),
        unsafe_allow_html=True,
    )


def require_schedule() -> pd.DataFrame:
    """Return the active schedule or stop with an actionable empty state."""

    schedule = st.session_state.get("schedule")
    if not isinstance(schedule, pd.DataFrame):
        st.info(
            "No schedule is loaded yet. Open **Schedule Input** to use the demo, "
            "generate a schedule, or upload your own."
        )
        st.stop()
    return schedule


@st.cache_resource(show_spinner=False)
def bundled_model(path: str) -> dict[str, Any]:
    """Load the immutable persisted model once per server process."""

    return load_model_bundle(Path(path))


@st.cache_data(show_spinner=False)
def cached_score(
    schedule: pd.DataFrame,
    model_path: str,
    config: dict[str, Any],
    config_fingerprint: str,
) -> pd.DataFrame:
    """Cache risk scoring by data, model path, and config fingerprint."""

    del config_fingerprint
    return score_schedule(schedule, bundled_model(model_path), config)


def ensure_risk_register(
    schedule: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Return or create the session risk register using the bundled model."""

    existing = st.session_state.get("risk_register")
    if isinstance(existing, pd.DataFrame) and set(existing["activity_id"]) == set(
        schedule["activity_id"]
    ):
        return existing
    model_path = ROOT / "models" / "model_bundle.joblib"
    bundle = st.session_state.get("model_bundle")
    if bundle is None:
        bundle = bundled_model(str(model_path))
        st.session_state.model_bundle = bundle
    register = score_schedule(schedule, bundle, config)
    st.session_state.risk_register = register
    st.session_state.model_ready = True
    return register


def config_fingerprint(config: dict[str, Any]) -> str:
    """Return the current configuration hash for cache keys."""

    return mapping_hash(config)
