"""Synthetic generator tests."""

from __future__ import annotations

import pandas as pd

from schedule_risk.schedule_generator import (
    generate_historical_projects,
    generate_live_schedule,
)


def test_live_generator_is_deterministic() -> None:
    """The configured seed reproduces the complete activity table."""

    first = generate_live_schedule(activity_count=90, seed=17)
    second = generate_live_schedule(activity_count=90, seed=17)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 90
    assert first["activity_id"].is_unique


def test_historical_generator_has_outcomes_and_projects() -> None:
    """Completed history includes the grouped-CV key and outcomes."""

    history = generate_historical_projects(
        project_count=2,
        min_activities=70,
        max_activities=70,
        seed=3,
    )
    assert history["project_id"].nunique() == 2
    assert {"actual_start", "actual_finish", "delay_days"}.issubset(history)
    assert history["delay_days"].ge(0).all()
