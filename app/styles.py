"""Professional visual theme shared by every Streamlit page."""

from __future__ import annotations

APP_CSS = """
<style>
    :root {
        --navy: #11283f;
        --navy-2: #1d3d5c;
        --amber: #d89b2b;
        --paper: #f6f8fb;
        --ink: #14283d;
        --muted: #61758a;
        --high: #b83b3b;
        --medium: #b7791f;
        --low: #287a68;
        --line: #d8e0e8;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--navy) 0%, #183650 100%);
    }
    [data-testid="stSidebar"] * { color: #f7fafc; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
    h1, h2, h3 { color: var(--navy); letter-spacing: -0.02em; }
    .hero {
        padding: 2.1rem 2.3rem;
        border-radius: 18px;
        color: white;
        background:
            radial-gradient(circle at 90% 15%, rgba(216,155,43,.25), transparent 28%),
            linear-gradient(135deg, #0d2236, #1d4668);
        box-shadow: 0 16px 42px rgba(17,40,63,.16);
        margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; margin: 0 0 .45rem; font-size: 2.3rem; }
    .hero p { color: #dce8f2; max-width: 780px; font-size: 1.04rem; }
    .eyebrow {
        color: #f2c66f; font-size: .76rem; font-weight: 800;
        letter-spacing: .13em; text-transform: uppercase;
    }
    .metric-card, .feature-card, .info-card, .error-card {
        background: white; border: 1px solid var(--line);
        border-radius: 14px; padding: 1.05rem 1.15rem; height: 100%;
        box-shadow: 0 8px 24px rgba(17,40,63,.055);
    }
    .feature-card { border-top: 4px solid var(--amber); }
    .metric-label { color: var(--muted); font-size: .78rem; font-weight: 700; }
    .metric-value { color: var(--navy); font-size: 1.65rem; font-weight: 800; }
    .status-pill {
        display: inline-block; padding: .25rem .58rem; border-radius: 999px;
        background: rgba(40,122,104,.13); color: #206455; font-weight: 750;
        font-size: .77rem;
    }
    .error-card { border-left: 5px solid var(--high); }
    .provisional-card {
        border: 1px solid #e8c474; background: #fff9e9; color: #604813;
        border-radius: 12px; padding: .8rem 1rem; margin: .6rem 0;
    }
    .footer {
        color: var(--muted); font-size: .76rem; text-align: center;
        padding: 2rem 0 .6rem; border-top: 1px solid var(--line); margin-top: 2rem;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 9px; border: 1px solid var(--navy-2); font-weight: 720;
    }
    div.stButton > button[kind="primary"] {
        background: var(--amber); color: #10263c; border-color: var(--amber);
    }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; }
    @media (max-width: 800px) {
        .hero { padding: 1.35rem; }
        .hero h1 { font-size: 1.75rem; }
    }
</style>
"""

PLOTLY_COLORS = ["#2C7BB6", "#FDAE61", "#1B9E77", "#D95F02", "#7570B3", "#66A61E"]
RISK_COLORS = {"High": "#B83B3B", "Medium": "#B7791F", "Low": "#287A68"}
RISK_ICONS = {"High": "▲", "Medium": "◆", "Low": "●"}


def apply_styles(streamlit_module: object) -> None:
    """Inject shared CSS into a Streamlit page.

    Args:
        streamlit_module: Imported Streamlit module.
    """

    streamlit_module.markdown(APP_CSS, unsafe_allow_html=True)
