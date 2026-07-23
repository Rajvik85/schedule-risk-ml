"""Pure mitigation transformations and before/after evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from schedule_risk.exceptions import MitigationError
from schedule_risk.montecarlo import SimulationResult, simulate_completion
from schedule_risk.network import parse_predecessors
from schedule_risk.predict import score_schedule
from schedule_risk.utils import load_config


@dataclass
class MitigationResult:
    """Before/after mitigation analysis."""

    modified_schedule: pd.DataFrame
    before_register: pd.DataFrame
    after_register: pd.DataFrame
    before_simulation: SimulationResult
    after_simulation: SimulationResult
    risk_deltas: pd.DataFrame
    comparison: dict[str, float]
    cost_notes: list[str]


def _activity_ids(action: dict[str, Any]) -> list[str]:
    raw = action.get("activity_ids", [])
    if isinstance(raw, str):
        return [raw]
    return [str(value) for value in raw]


def _format_relationship(activity_id: str, relation: str, lag: int) -> str:
    suffix = f"{lag:+d}" if lag else ""
    return f"{activity_id}:{relation}{suffix}"


def apply_mitigations(
    schedule: pd.DataFrame,
    actions: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply selected mitigation actions without mutating the source schedule.

    Supported action values are ``contractor_swap``, ``crew_add``,
    ``derisk_procurement``, and ``lag_change``.

    Args:
        schedule: Canonical live schedule.
        actions: Action dictionaries with activity IDs and parameters.
        config: Optional application configuration.

    Returns:
        Modified schedule and transparent cost/assumption notes.

    Raises:
        MitigationError: If an action is incomplete or references unknown work.
    """

    cfg = config or load_config()
    result = schedule.copy(deep=True)
    result["planned_duration"] = result["planned_duration"].astype(float)
    known = set(result["activity_id"].astype(str))
    notes: list[str] = []
    for action in actions:
        action_type = str(action.get("action", "")).strip()
        activities = _activity_ids(action)
        if not activities:
            raise MitigationError("Choose at least one activity for each action.")
        unknown = set(activities).difference(known)
        if unknown:
            raise MitigationError(
                "Mitigation references unknown activities: "
                f"{', '.join(sorted(unknown))}."
            )
        mask = result["activity_id"].isin(activities)
        if action_type == "contractor_swap":
            contractor = str(action.get("contractor", "")).strip()
            if not contractor:
                raise MitigationError("Select a replacement contractor.")
            result.loc[mask, "contractor"] = contractor
            notes.append(
                f"Reassigned {len(activities)} activities to {contractor}; "
                "commercial transfer and mobilization costs are excluded."
            )
        elif action_type == "crew_add":
            added_crew = int(action.get("added_crew", 0))
            if added_crew <= 0:
                raise MitigationError("Added crew must be a positive whole number.")
            old_crew = result.loc[mask, "crew_size"].astype(float).clip(lower=1.0)
            old_duration = (
                result.loc[mask, "planned_duration"].astype(float).clip(lower=0.0)
            )
            exponent = float(cfg["mitigation"]["crew_productivity_exponent"])
            maximum_reduction = float(cfg["mitigation"]["maximum_duration_reduction"])
            productivity_duration = (
                old_duration * (old_crew / (old_crew + added_crew)) ** exponent
            )
            minimum_duration = old_duration * (1.0 - maximum_reduction)
            new_duration = productivity_duration.clip(lower=minimum_duration).round(1)
            result.loc[mask, "planned_duration"] = new_duration
            result.loc[mask, "crew_size"] = old_crew + added_crew
            crew_day_cost = float(cfg["mitigation"]["crew_day_cost_usd"])
            cost = float((new_duration * added_crew * crew_day_cost).sum())
            notes.append(
                f"Added {added_crew} crew to {len(activities)} activities with "
                f"diminishing returns; indicative incremental crew cost ${cost:,.0f}."
            )
        elif action_type == "derisk_procurement":
            result.loc[mask, "procurement_dependency"] = False
            notes.append(
                f"De-risked procurement for {len(activities)} activities; assumes "
                "delivery is secured and inspected before need date."
            )
        elif action_type == "lag_change":
            if len(activities) != 1:
                raise MitigationError("Lag change applies to one successor activity.")
            predecessor_id = str(action.get("predecessor_id", "")).strip()
            new_lag = int(action.get("new_lag", 0))
            successor_index = result.index[mask][0]
            relationships = list(
                parse_predecessors(result.at[successor_index, "predecessors"])
            )
            found = False
            updated: list[str] = []
            for relationship in relationships:
                if relationship.activity_id == predecessor_id:
                    updated.append(
                        _format_relationship(
                            relationship.activity_id,
                            relationship.relation,
                            new_lag,
                        )
                    )
                    found = True
                else:
                    updated.append(
                        _format_relationship(
                            relationship.activity_id,
                            relationship.relation,
                            relationship.lag,
                        )
                    )
            if not found:
                raise MitigationError(
                    f"'{predecessor_id}' is not a predecessor of {activities[0]}."
                )
            result.at[successor_index, "predecessors"] = ",".join(updated)
            notes.append(
                f"Changed {predecessor_id} → {activities[0]} lag to {new_lag:+d} days; "
                "planner must confirm constructability and access logic."
            )
        else:
            raise MitigationError(
                f"Unsupported action '{action_type}'. Choose contractor, crew, "
                "procurement, or lag mitigation."
            )
    return result, notes


def evaluate_mitigation(
    schedule: pd.DataFrame,
    actions: list[dict[str, Any]],
    bundle: dict[str, Any],
    *,
    iterations: int = 500,
    config: dict[str, Any] | None = None,
) -> MitigationResult:
    """Re-score and re-simulate a mitigation plan.

    Args:
        schedule: Original live schedule.
        actions: Selected actions.
        bundle: Trained model bundle.
        iterations: Scenario count for each side.
        config: Optional central configuration.

    Returns:
        Complete before/after comparison.
    """

    cfg = config or load_config()
    modified, notes = apply_mitigations(schedule, actions, cfg)
    before_register = score_schedule(schedule, bundle, cfg)
    after_register = score_schedule(modified, bundle, cfg)
    residual_std = float(
        bundle["metadata"].get(
            "residual_std_days",
            cfg["monte_carlo"]["residual_std_days"],
        )
    )
    before_simulation = simulate_completion(
        schedule,
        before_register,
        iterations=iterations,
        seed=cfg["seed"],
        residual_std_days=residual_std,
        config=cfg,
    )
    after_simulation = simulate_completion(
        modified,
        after_register,
        iterations=iterations,
        seed=cfg["seed"],
        residual_std_days=residual_std,
        config=cfg,
    )
    risk_deltas = before_register[
        ["activity_id", "risk_probability", "expected_delay_days", "risk_tier"]
    ].merge(
        after_register[
            ["activity_id", "risk_probability", "expected_delay_days", "risk_tier"]
        ],
        on="activity_id",
        suffixes=("_before", "_after"),
        validate="one_to_one",
    )
    risk_deltas["probability_delta"] = (
        risk_deltas["risk_probability_after"] - risk_deltas["risk_probability_before"]
    )
    risk_deltas["expected_delay_delta"] = (
        risk_deltas["expected_delay_days_after"]
        - risk_deltas["expected_delay_days_before"]
    )
    risk_deltas = risk_deltas.sort_values("probability_delta").reset_index(drop=True)
    before_high = int(before_register["risk_tier"].eq("High").sum())
    after_high = int(after_register["risk_tier"].eq("High").sum())
    before_p80 = pd.Timestamp(before_simulation.summary["p80_date"])
    after_p80 = pd.Timestamp(after_simulation.summary["p80_date"])
    comparison = {
        "p80_shift_days": float((after_p80 - before_p80).total_seconds() / 86400),
        "high_risk_before": float(before_high),
        "high_risk_after": float(after_high),
        "high_risk_change": float(after_high - before_high),
        "expected_delay_before": float(before_register["expected_delay_days"].sum()),
        "expected_delay_after": float(after_register["expected_delay_days"].sum()),
    }
    return MitigationResult(
        modified_schedule=modified,
        before_register=before_register,
        after_register=after_register,
        before_simulation=before_simulation,
        after_simulation=after_simulation,
        risk_deltas=risk_deltas,
        comparison=comparison,
        cost_notes=notes,
    )
