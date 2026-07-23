"""Streamlit product smoke tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_home_boots_and_demo_loads() -> None:
    """The fresh-clone money path renders without an exception."""

    app_path = Path(__file__).resolve().parents[1] / "app" / "Home.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert app.title or app.markdown
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert app.dataframe


def test_all_pages_have_safe_empty_states() -> None:
    """Every page boots without schedule state or a raw exception."""

    pages_dir = Path(__file__).resolve().parents[1] / "app" / "pages"
    for page in sorted(pages_dir.glob("*.py")):
        app = AppTest.from_file(str(page), default_timeout=30).run()
        assert not app.exception, page.name
