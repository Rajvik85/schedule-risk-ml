"""Mitigation transformation tests."""

from __future__ import annotations

import pandas as pd
import pytest

from schedule_risk.exceptions import MitigationError
from schedule_risk.mitigation import apply_mitigations
from schedule_risk.schedule_generator import generate_live_schedule
from schedule_risk.utils import load_config


def test_crew_compression_has_cap_and_diminishing_returns() -> None:
    """Crew additions reduce duration but never exceed the configured cap."""

    schedule = generate_live_schedule(activity_count=75, seed=31)
    activity = schedule.loc[schedule["planned_duration"].gt(0)].iloc[0]
    modified, notes = apply_mitigations(
        schedule,
        [
            {
                "action": "crew_add",
                "activity_ids": [activity["activity_id"]],
                "added_crew": 8,
            }
        ],
    )
    new_duration = float(
        modified.loc[
            modified["activity_id"].eq(activity["activity_id"]),
            "planned_duration",
        ].iloc[0]
    )
    maximum_reduction = load_config()["mitigation"]["maximum_duration_reduction"]
    assert new_duration < float(activity["planned_duration"])
    assert (
        new_duration
        >= float(activity["planned_duration"]) * (1 - maximum_reduction) - 0.1
    )
    assert "diminishing returns" in notes[0]
    pd.testing.assert_frame_equal(
        schedule,
        generate_live_schedule(activity_count=75, seed=31),
    )


def test_contractor_procurement_and_lag_actions() -> None:
    """Non-crew mitigation edits only the selected canonical fields."""

    schedule = generate_live_schedule(activity_count=70, seed=32)
    procurement_activity = schedule.loc[schedule["procurement_dependency"]].iloc[0]
    successor = schedule.loc[schedule["predecessors"].astype(str).str.len().gt(0)].iloc[
        0
    ]
    predecessor_id = str(successor["predecessors"]).split(",")[0].split(":")[0]
    modified, _ = apply_mitigations(
        schedule,
        [
            {
                "action": "contractor_swap",
                "activity_ids": [procurement_activity["activity_id"]],
                "contractor": "Atlas EPC",
            },
            {
                "action": "derisk_procurement",
                "activity_ids": [procurement_activity["activity_id"]],
            },
            {
                "action": "lag_change",
                "activity_ids": [successor["activity_id"]],
                "predecessor_id": predecessor_id,
                "new_lag": 3,
            },
        ],
    )
    changed = modified.set_index("activity_id").loc[procurement_activity["activity_id"]]
    assert changed["contractor"] == "Atlas EPC"
    assert not bool(changed["procurement_dependency"])
    assert (
        f"{predecessor_id}:FS+3"
        in modified.set_index("activity_id").loc[
            successor["activity_id"], "predecessors"
        ]
    )
    with pytest.raises(MitigationError, match="Unsupported"):
        apply_mitigations(
            schedule,
            [{"action": "teleport", "activity_ids": [schedule.iloc[0]["activity_id"]]}],
        )
