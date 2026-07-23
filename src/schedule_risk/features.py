"""Leakage-guarded activity and network feature engineering."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from schedule_risk.exceptions import ScheduleSchemaError
from schedule_risk.network import calculate_cpm

FORBIDDEN_COLUMNS = frozenset(
    {
        "actual_start",
        "actual_finish",
        "actual_duration",
        "delay_days",
        "finish_variance",
        "future_percent_complete",
        "actual_cost",
    }
)

NUMERIC_FEATURES = (
    "planned_duration",
    "total_float",
    "free_float",
    "predecessor_count",
    "successor_count",
    "network_depth",
    "is_critical",
    "crew_size",
    "procurement_dependency",
    "weather_sensitive",
    "complexity_score",
    "historical_contractor_mean_delay",
    "historical_contractor_delay_rate",
    "historical_contractor_observations",
)
CATEGORICAL_FEATURES = (
    "discipline",
    "contractor",
    "calendar",
    "execution_season",
)
MODEL_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
NETWORK_COLUMNS = (
    "early_start_day",
    "early_finish_day",
    "late_start_day",
    "late_finish_day",
    "total_float",
    "free_float",
    "is_critical",
    "network_depth",
    "predecessor_count",
    "successor_count",
)


def assert_no_forbidden_features(columns: Iterable[str]) -> None:
    """Fail closed if future outcome fields enter the model matrix.

    Args:
        columns: Proposed feature names.

    Raises:
        ScheduleSchemaError: If any forbidden field is present.
    """

    present = FORBIDDEN_COLUMNS.intersection(columns)
    if present:
        raise ScheduleSchemaError(
            "Leakage guard blocked future/actual fields from model features: "
            f"{', '.join(sorted(present))}."
        )


def contractor_performance_table(
    history: pd.DataFrame,
    *,
    delay_threshold_days: float = 10.0,
) -> pd.DataFrame:
    """Aggregate contractor outcomes from historical projects only.

    Args:
        history: Completed-project history with contractor and delay outcome.
        delay_threshold_days: Classification target boundary.

    Returns:
        One row per contractor with mean delay, delay rate, and observation count.

    Raises:
        ScheduleSchemaError: If required historical fields are absent.
    """

    required = {"contractor", "delay_days"}
    missing = required.difference(history.columns)
    if missing:
        raise ScheduleSchemaError(
            "Historical contractor performance needs: " f"{', '.join(sorted(missing))}."
        )
    frame = history[["contractor", "delay_days"]].copy()
    frame["delayed"] = frame["delay_days"] > delay_threshold_days
    return (
        frame.groupby("contractor", as_index=False)
        .agg(
            historical_contractor_mean_delay=("delay_days", "mean"),
            historical_contractor_delay_rate=("delayed", "mean"),
            historical_contractor_observations=("delay_days", "size"),
        )
        .sort_values("contractor")
        .reset_index(drop=True)
    )


def build_feature_frame(
    schedule: pd.DataFrame,
    contractor_stats: pd.DataFrame,
) -> pd.DataFrame:
    """Create the planning/status-time-only feature matrix.

    Existing CPM columns are discarded and recomputed from planned logic so an
    uploaded value cannot silently override the canonical network engine.

    Args:
        schedule: Canonical historical or live schedule.
        contractor_stats: Lookup fitted from development history, never live
            future outcomes.

    Returns:
        Model-ready DataFrame with stable column order.
    """

    assert_no_forbidden_features(MODEL_FEATURES)
    required = {
        "activity_id",
        "planned_duration",
        "predecessors",
        "discipline",
        "contractor",
        "calendar",
        "execution_season",
        "crew_size",
        "procurement_dependency",
        "weather_sensitive",
        "complexity_score",
    }
    missing = required.difference(schedule.columns)
    if missing:
        raise ScheduleSchemaError(
            f"Feature engineering needs: {', '.join(sorted(missing))}."
        )
    safe = schedule.drop(columns=list(FORBIDDEN_COLUMNS), errors="ignore").copy()
    safe = safe.drop(columns=list(NETWORK_COLUMNS), errors="ignore")
    if "project_id" in safe and safe["project_id"].nunique() > 1:
        cpm = pd.concat(
            [
                calculate_cpm(project)
                for _, project in safe.groupby("project_id", sort=False)
            ],
            ignore_index=True,
        )
    else:
        cpm = calculate_cpm(safe)
    safe = safe.merge(cpm, on="activity_id", validate="one_to_one")
    safe = safe.merge(
        contractor_stats,
        on="contractor",
        how="left",
        validate="many_to_one",
    )
    global_mean = float(contractor_stats["historical_contractor_mean_delay"].mean())
    global_rate = float(contractor_stats["historical_contractor_delay_rate"].mean())
    safe["historical_contractor_mean_delay"] = safe[
        "historical_contractor_mean_delay"
    ].fillna(global_mean)
    safe["historical_contractor_delay_rate"] = safe[
        "historical_contractor_delay_rate"
    ].fillna(global_rate)
    safe["historical_contractor_observations"] = safe[
        "historical_contractor_observations"
    ].fillna(0)
    for column in ("is_critical", "procurement_dependency", "weather_sensitive"):
        safe[column] = safe[column].astype(int)
    feature_frame = safe.loc[:, MODEL_FEATURES].copy()
    assert_no_forbidden_features(feature_frame.columns)
    if not np.isfinite(feature_frame[list(NUMERIC_FEATURES)].to_numpy()).all():
        raise ScheduleSchemaError(
            "Numeric model features contain missing or infinite values after coercion."
        )
    return feature_frame
