"""Feature engineering and leakage-guard tests."""

from __future__ import annotations

import pytest

from schedule_risk.exceptions import ScheduleSchemaError
from schedule_risk.features import (
    FORBIDDEN_COLUMNS,
    MODEL_FEATURES,
    assert_no_forbidden_features,
    build_feature_frame,
    contractor_performance_table,
)
from schedule_risk.schedule_generator import (
    generate_historical_projects,
    generate_live_schedule,
)


def test_forbidden_columns_can_never_enter_matrix() -> None:
    """The explicit guard fails if any future outcome is selected."""

    for forbidden in FORBIDDEN_COLUMNS:
        with pytest.raises(ScheduleSchemaError, match="Leakage guard"):
            assert_no_forbidden_features([*MODEL_FEATURES, forbidden])


def test_feature_frame_uses_history_stats_but_not_outcomes() -> None:
    """Live feature output contains only the stable, planning-time feature list."""

    history = generate_historical_projects(
        project_count=2,
        min_activities=65,
        max_activities=65,
        seed=8,
    )
    live = generate_live_schedule(activity_count=70, seed=8)
    stats = contractor_performance_table(history)
    features = build_feature_frame(live, stats)
    assert tuple(features.columns) == MODEL_FEATURES
    assert not FORBIDDEN_COLUMNS.intersection(features.columns)
    assert features.notna().all().all()
