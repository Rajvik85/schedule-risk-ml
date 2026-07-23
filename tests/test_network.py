"""Credibility-anchor tests for the CPM engine."""

from __future__ import annotations

import pandas as pd

from schedule_risk.network import calculate_cpm, parse_predecessors


def test_predecessor_parser_supports_p6_relationships() -> None:
    """FS/SS/FF relationships and signed lags are parsed explicitly."""

    parsed = parse_predecessors("A:FS+2, B:SS-1,C:FF")
    assert [(item.activity_id, item.relation, item.lag) for item in parsed] == [
        ("A", "FS", 2),
        ("B", "SS", -1),
        ("C", "FF", 0),
    ]


def test_cpm_matches_hand_calculated_network() -> None:
    """Verify CPM against a four-activity hand calculation.

    Hand calculation (elapsed days):

    A(3) -> B(2) -> D(1)
       \\-> C(4) -/

    Forward: A 0-3, B 3-5, C 3-7, D 7-8.
    Backward: D 7-8, C 3-7, B 5-7, A 0-3.
    Therefore B has 2 days total/free float; A/C/D are critical.
    """

    schedule = pd.DataFrame(
        [
            {"activity_id": "A", "planned_duration": 3, "predecessors": ""},
            {"activity_id": "B", "planned_duration": 2, "predecessors": "A:FS"},
            {"activity_id": "C", "planned_duration": 4, "predecessors": "A:FS"},
            {"activity_id": "D", "planned_duration": 1, "predecessors": "B:FS,C:FS"},
        ]
    )
    result = calculate_cpm(schedule).set_index("activity_id")
    assert result.loc["D", "early_finish_day"] == 8
    assert result.loc["B", "total_float"] == 2
    assert result.loc["B", "free_float"] == 2
    assert result.loc["A", "is_critical"]
    assert result.loc["C", "is_critical"]
    assert result.loc["D", "is_critical"]
