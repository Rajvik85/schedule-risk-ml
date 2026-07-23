"""Score live schedules and build a ranked, explainable risk register."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schedule_risk.features import NETWORK_COLUMNS, build_feature_frame
from schedule_risk.model import load_model_bundle
from schedule_risk.network import calculate_cpm
from schedule_risk.utils import load_config


def _driver_candidates(row: pd.Series) -> list[tuple[float, str]]:
    candidates = [
        (
            1.6 / (1.0 + max(float(row["total_float"]), 0.0) / 6.0),
            (
                f"Low total float ({row['total_float']:.0f} d) leaves little "
                "schedule protection"
            ),
        ),
        (
            float(row["historical_contractor_delay_rate"]) * 1.4,
            (
                "Contractor history shows "
                f"{row['historical_contractor_delay_rate']:.0%} major-delay rate"
            ),
        ),
        (
            0.85 if bool(row["procurement_dependency"]) else 0.0,
            "Procurement dependency exposes the start to late delivery",
        ),
        (
            (
                0.78
                if bool(row["weather_sensitive"])
                and row["execution_season"] == "MONSOON"
                else 0.0
            ),
            "Weather-sensitive work is planned in the monsoon window",
        ),
        (
            max(0.0, float(row["predecessor_count"]) - 1.0) * 0.32,
            (
                f"Merge point has {int(row['predecessor_count'])} predecessors "
                "that can accumulate delay"
            ),
        ),
        (
            float(row["complexity_score"]) * 0.14,
            f"Complexity score is {int(row['complexity_score'])}/5",
        ),
        (
            0.60 if row["discipline"] in {"PIPING", "E&I"} else 0.0,
            f"{row['discipline']} carries higher synthetic execution variability",
        ),
    ]
    return sorted(candidates, key=lambda item: item[0], reverse=True)[:3]


def _tier(probability: float, high: float, medium: float) -> str:
    if probability >= high:
        return "High"
    if probability >= medium:
        return "Medium"
    return "Low"


def score_schedule(
    schedule: pd.DataFrame,
    bundle: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    *,
    model_path: Path | None = None,
) -> pd.DataFrame:
    """Score each activity for major-delay risk and expected delay.

    Args:
        schedule: Canonical live schedule.
        bundle: Optional in-memory trained model.
        config: Optional application configuration.
        model_path: Optional persisted bundle path.

    Returns:
        Ranked risk register with risk tier and three plain-language drivers.
    """

    cfg = config or load_config()
    trained = bundle or load_model_bundle(model_path)
    features = build_feature_frame(schedule, trained["contractor_stats"])
    probabilities = trained["classifier"].predict_proba(features)[:, 1]
    expected_delay = np.maximum(0.0, trained["regressor"].predict(features))
    cpm = calculate_cpm(
        schedule.drop(columns=list(NETWORK_COLUMNS), errors="ignore")
    ).set_index("activity_id")
    register = schedule.drop(columns=list(NETWORK_COLUMNS), errors="ignore").copy()
    register = register.join(
        cpm[
            [
                "total_float",
                "free_float",
                "is_critical",
                "network_depth",
                "predecessor_count",
                "successor_count",
            ]
        ],
        on="activity_id",
    )
    register["risk_probability"] = probabilities
    register["expected_delay_days"] = expected_delay
    register["risk_tier"] = [
        _tier(
            value,
            float(cfg["risk"]["high_probability"]),
            float(cfg["risk"]["medium_probability"]),
        )
        for value in probabilities
    ]
    explanation_source = register.merge(
        trained["contractor_stats"],
        on="contractor",
        how="left",
        validate="many_to_one",
    )
    explanations = [_driver_candidates(row) for _, row in explanation_source.iterrows()]
    for driver_index in range(3):
        register[f"top_driver_{driver_index + 1}"] = [
            drivers[driver_index][1] for drivers in explanations
        ]
    tier_order = pd.Categorical(
        register["risk_tier"],
        categories=["High", "Medium", "Low"],
        ordered=True,
    )
    register = (
        register.assign(_tier_order=tier_order)
        .sort_values(
            ["_tier_order", "risk_probability", "expected_delay_days"],
            ascending=[True, False, False],
        )
        .drop(columns="_tier_order")
        .reset_index(drop=True)
    )
    register.insert(0, "risk_rank", np.arange(1, len(register) + 1))
    return register
