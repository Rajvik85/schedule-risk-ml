"""Structured validation and upload-hardening tests."""

from __future__ import annotations

import pandas as pd
import pytest

from schedule_risk.exceptions import ScheduleSchemaError
from schedule_risk.validation import (
    CANONICAL_REQUIRED_COLUMNS,
    parse_flexible_dates,
    sanitize_filename,
    suggest_column_mapping,
    validate_schedule,
    validate_upload,
)


def test_missing_columns_return_fix_hints() -> None:
    """Schema failures are returned as data, not raw exceptions."""

    result = validate_schedule(pd.DataFrame({"activity_id": ["A"]}))
    assert not result.is_valid
    assert result.errors
    assert all(issue.fix_hint for issue in result.errors)


def test_circular_predecessor_is_friendly_error() -> None:
    """Circular logic becomes an actionable predecessor finding."""

    row = {column: "x" for column in CANONICAL_REQUIRED_COLUMNS}
    rows = []
    for activity, predecessor in (("A", "B:FS"), ("B", "A:FS")):
        item = row.copy()
        item.update(
            {
                "activity_id": activity,
                "discipline": "CIVIL",
                "planned_start": "2025-01-01",
                "planned_finish": "2025-01-02",
                "planned_duration": 1,
                "predecessors": predecessor,
                "crew_size": 4,
                "complexity_score": 2,
                "procurement_dependency": False,
                "weather_sensitive": False,
            }
        )
        rows.append(item)
    result = validate_schedule(pd.DataFrame(rows))
    assert not result.is_valid
    assert "Circular logic" in result.errors[0].problem


def test_upload_rejects_traversal_and_oversize() -> None:
    """Upload metadata is sanitized and size limits are enforced."""

    assert sanitize_filename("../../normal schedule.csv") == "normal_schedule.csv"
    with pytest.raises(ScheduleSchemaError, match="safe limit"):
        validate_upload(
            filename="schedule.csv",
            content_type="text/csv",
            size_bytes=30 * 1024 * 1024,
            max_file_mb=25,
            allowed_extensions=[".csv", ".xlsx"],
            allowed_content_types=["text/csv"],
        )


def test_mapping_and_date_flexibility() -> None:
    """Common headers and mixed date formats receive useful handling."""

    mapping = suggest_column_mapping(["Activity ID", "Original Duration", "Finish"])
    assert mapping["activity_id"] == "Activity ID"
    dates, warnings = parse_flexible_dates(
        pd.Series(["2025-01-10", "11/12/2025", 45_000])
    )
    assert dates.notna().all()
    assert warnings
