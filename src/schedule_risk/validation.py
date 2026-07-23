"""Canonical schema, upload hardening, mapping, and network validation."""

from __future__ import annotations

import json
import mimetypes
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path

import pandas as pd

from schedule_risk.exceptions import NetworkLogicError, ScheduleSchemaError
from schedule_risk.network import validate_network_integrity

CANONICAL_REQUIRED_COLUMNS = (
    "activity_id",
    "activity_name",
    "wbs_path",
    "discipline",
    "planned_start",
    "planned_finish",
    "planned_duration",
    "predecessors",
    "calendar",
    "contractor",
    "crew_size",
    "procurement_dependency",
    "weather_sensitive",
    "execution_season",
    "complexity_score",
)
CANONICAL_OPTIONAL_COLUMNS = (
    "project_id",
    "percent_complete",
    "data_date",
    "actual_start",
    "actual_finish",
)
DATE_COLUMNS = (
    "planned_start",
    "planned_finish",
    "actual_start",
    "actual_finish",
    "data_date",
)
NUMERIC_COLUMNS = ("planned_duration", "crew_size", "complexity_score")
BOOLEAN_COLUMNS = ("procurement_dependency", "weather_sensitive")
ALLOWED_DISCIPLINES = {"CIVIL", "MECH", "PIPING", "E&I", "COMM", "PROC"}
ALIASES = {
    "activity_id": ("activity id", "activity code", "task id", "id"),
    "activity_name": ("activity name", "task name", "description"),
    "wbs_path": ("wbs", "wbs path", "eps wbs"),
    "planned_start": ("planned start", "start", "baseline start"),
    "planned_finish": ("planned finish", "finish", "baseline finish"),
    "planned_duration": (
        "planned duration",
        "original duration",
        "duration",
        "od",
    ),
    "predecessors": ("predecessors", "predecessor details", "pred"),
    "calendar": ("calendar", "calendar name"),
    "contractor": ("contractor", "responsible party", "vendor"),
    "crew_size": ("crew size", "resources", "manpower"),
    "procurement_dependency": (
        "procurement dependency",
        "material dependency",
        "proc dependent",
    ),
    "weather_sensitive": ("weather sensitive", "weather risk"),
    "execution_season": ("execution season", "season"),
    "complexity_score": ("complexity", "complexity score"),
    "discipline": ("discipline", "trade"),
}


@dataclass(frozen=True)
class ValidationIssue:
    """One actionable validation finding."""

    row: int | None
    column: str | None
    problem: str
    fix_hint: str
    severity: str = "error"


@dataclass
class ValidationResult:
    """Structured validation response shared by the UI and automation."""

    passed_checks: list[str] = field(default_factory=list)
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Whether no blocking errors were found."""

        return not self.errors

    def issues_frame(self) -> pd.DataFrame:
        """Return errors and warnings in a UI/export-friendly table."""

        issues = [*self.errors, *self.warnings]
        return pd.DataFrame([asdict(issue) for issue in issues])


def sanitize_filename(filename: str) -> str:
    """Remove path traversal and unsafe characters from an upload name.

    Args:
        filename: Client-provided filename.

    Returns:
        Safe basename.

    Raises:
        ScheduleSchemaError: If no usable filename remains.
    """

    basename = Path(filename).name
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", basename)
    if not safe or safe in {".", ".."}:
        raise ScheduleSchemaError("The uploaded file has an invalid filename.")
    return safe


def validate_upload(
    *,
    filename: str,
    content_type: str | None,
    size_bytes: int,
    max_file_mb: int,
    allowed_extensions: list[str],
    allowed_content_types: list[str],
) -> str:
    """Validate upload metadata before parsing any content.

    Args:
        filename: Original upload name.
        content_type: Browser-reported MIME type.
        size_bytes: File size in bytes.
        max_file_mb: Configured maximum.
        allowed_extensions: Safe extension allowlist.
        allowed_content_types: Safe MIME allowlist.

    Returns:
        Sanitized filename.

    Raises:
        ScheduleSchemaError: If the file is oversized or unsafe.
    """

    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower()
    if extension not in {item.lower() for item in allowed_extensions}:
        raise ScheduleSchemaError(
            f"'{extension or 'no extension'}' is not supported. Upload CSV or XLSX."
        )
    if size_bytes > max_file_mb * 1024 * 1024:
        raise ScheduleSchemaError(
            f"The file is {size_bytes / 1024 / 1024:.1f} MB; the safe limit is "
            f"{max_file_mb} MB. Export only activity-level fields or split the file."
        )
    guessed = mimetypes.guess_type(safe_name)[0]
    reported = (content_type or guessed or "").lower()
    if reported and reported not in {item.lower() for item in allowed_content_types}:
        raise ScheduleSchemaError(
            f"The file content type '{reported}' does not match an allowed CSV/XLSX "
            "upload. Archives and executables are rejected."
        )
    return safe_name


def read_schedule_bytes(content: bytes, filename: str) -> pd.DataFrame:
    """Read validated CSV/XLSX bytes without writing shared files.

    Args:
        content: Uploaded file bytes.
        filename: Sanitized name.

    Returns:
        Parsed activity table.

    Raises:
        ScheduleSchemaError: If content cannot be parsed.
    """

    try:
        if Path(filename).suffix.lower() == ".xlsx":
            return pd.read_excel(BytesIO(content))
        return pd.read_csv(BytesIO(content), thousands=",")
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ScheduleSchemaError(
            "The upload could not be read as a normal CSV/XLSX activity table. "
            "Check encoding, delimiters, and workbook structure."
        ) from exc


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Suggest source-to-canonical mappings with fuzzy header similarity.

    Args:
        columns: Source column labels.

    Returns:
        Mapping from canonical names to the best source label or ``None``.
    """

    normalized = {
        column: re.sub(r"[_-]+", " ", column.lower()).strip() for column in columns
    }
    suggestions: dict[str, str | None] = {}
    for canonical in CANONICAL_REQUIRED_COLUMNS:
        candidates = (canonical.replace("_", " "), *ALIASES.get(canonical, ()))
        scored = [
            (
                max(
                    SequenceMatcher(None, normalized[column], alias).ratio()
                    for alias in candidates
                ),
                column,
            )
            for column in columns
        ]
        best_score, best_column = max(scored, default=(0.0, ""))
        suggestions[canonical] = best_column if best_score >= 0.58 else None
    return suggestions


def apply_column_mapping(
    frame: pd.DataFrame,
    mapping: Mapping[str, str | None],
) -> pd.DataFrame:
    """Apply a confirmed canonical-to-source column mapping.

    Args:
        frame: Source activity table.
        mapping: Canonical name to source column.

    Returns:
        Canonically named copy.

    Raises:
        ScheduleSchemaError: If two canonical fields map to one source field.
    """

    selected = [value for value in mapping.values() if value]
    if len(selected) != len(set(selected)):
        raise ScheduleSchemaError(
            "Each uploaded column can map to only one canonical field."
        )
    rename = {source: canonical for canonical, source in mapping.items() if source}
    return frame.rename(columns=rename).copy()


def mapping_profile_json(name: str, mapping: Mapping[str, str | None]) -> str:
    """Serialize a reusable mapping profile without server-side writes.

    Args:
        name: User-supplied profile label.
        mapping: Confirmed mapping.

    Returns:
        Downloadable JSON profile.
    """

    return json.dumps({"name": name.strip() or "mapping", "mapping": mapping}, indent=2)


def parse_flexible_dates(series: pd.Series) -> tuple[pd.Series, list[str]]:
    """Parse ISO, day-first, month-first, and Excel serial dates.

    Ambiguous slash dates are parsed month-first but explicitly reported.

    Args:
        series: Raw date values.

    Returns:
        Parsed dates and human-readable ambiguity warnings.
    """

    parsed: list[pd.Timestamp | pd.NaT] = []
    warnings: list[str] = []
    for index, value in series.items():
        if pd.isna(value) or str(value).strip() == "":
            parsed.append(pd.NaT)
            continue
        if isinstance(value, int | float) and 1 <= float(value) <= 100_000:
            parsed.append(pd.Timestamp("1899-12-30") + pd.to_timedelta(value, unit="D"))
            continue
        text = str(value).strip()
        slash_match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", text)
        if slash_match:
            first, second = int(slash_match.group(1)), int(slash_match.group(2))
            if first <= 12 and second <= 12:
                warnings.append(
                    f"Row {index + 2}: '{text}' is ambiguous; "
                    "interpreted as MM/DD/YYYY."
                )
        timestamp = pd.to_datetime(text, errors="coerce", dayfirst=False)
        if pd.isna(timestamp):
            timestamp = pd.to_datetime(text, errors="coerce", dayfirst=True)
        parsed.append(timestamp)
    return pd.Series(parsed, index=series.index, dtype="datetime64[ns]"), warnings


def coerce_canonical_types(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Coerce canonical numeric, Boolean, and date values.

    Args:
        frame: Mapped schedule.

    Returns:
        Coerced copy and date ambiguity warnings.
    """

    result = frame.copy()
    warnings: list[str] = []
    for column in DATE_COLUMNS:
        if column in result:
            result[column], date_warnings = parse_flexible_dates(result[column])
            warnings.extend(date_warnings)
    for column in NUMERIC_COLUMNS:
        if column in result:
            cleaned = result[column].astype(str).str.replace(",", "", regex=False)
            result[column] = pd.to_numeric(cleaned, errors="coerce")
    truthy = {"true", "1", "yes", "y", "x"}
    falsy = {"false", "0", "no", "n", ""}
    for column in BOOLEAN_COLUMNS:
        if column in result:
            normalized = result[column].astype(str).str.lower().str.strip()
            result[column] = normalized.map(
                lambda value: (
                    True if value in truthy else False if value in falsy else pd.NA
                )
            )
    return result, warnings


def validate_schedule(
    frame: pd.DataFrame,
    *,
    max_rows: int = 10_000,
    require_single_start_finish: bool = True,
) -> ValidationResult:
    """Validate canonical schema, values, dates, and precedence logic.

    Args:
        frame: Canonical schedule.
        max_rows: Configured activity ceiling.
        require_single_start_finish: Whether open ends are blocking.

    Returns:
        Structured validation result with fix hints.
    """

    result = ValidationResult()
    missing = [column for column in CANONICAL_REQUIRED_COLUMNS if column not in frame]
    if missing:
        result.errors.extend(
            ValidationIssue(
                row=None,
                column=column,
                problem="Required column is missing.",
                fix_hint="Map an uploaded field or use the downloadable template.",
            )
            for column in missing
        )
        return result
    result.passed_checks.append("All required canonical columns are present")

    if len(frame) > max_rows:
        result.errors.append(
            ValidationIssue(
                row=None,
                column=None,
                problem=(
                    f"Schedule has {len(frame):,} rows; " f"safe limit is {max_rows:,}."
                ),
                fix_hint="Filter summary/LOE rows or split the schedule by project.",
            )
        )
    else:
        result.passed_checks.append(
            f"Activity count is within the {max_rows:,}-row limit"
        )

    coerced, date_warnings = coerce_canonical_types(frame)
    result.warnings.extend(
        ValidationIssue(
            row=None,
            column="planned_start",
            problem=warning,
            fix_hint="Confirm the intended date and prefer ISO YYYY-MM-DD.",
            severity="warning",
        )
        for warning in date_warnings
    )
    duplicate_mask = coerced["activity_id"].astype(str).duplicated(keep=False)
    for index in coerced.index[duplicate_mask][:20]:
        result.errors.append(
            ValidationIssue(
                row=int(index) + 2,
                column="activity_id",
                problem=f"Duplicate activity ID '{coerced.at[index, 'activity_id']}'.",
                fix_hint="Assign a unique activity ID.",
            )
        )

    for column in ("planned_start", "planned_finish", *NUMERIC_COLUMNS):
        invalid = coerced[column].isna()
        for index in coerced.index[invalid][:20]:
            result.errors.append(
                ValidationIssue(
                    row=int(index) + 2,
                    column=column,
                    problem="Value is missing or cannot be parsed.",
                    fix_hint="Provide a valid date/number in the canonical format.",
                )
            )
    inconsistent = coerced["planned_finish"] < coerced["planned_start"]
    for index in coerced.index[inconsistent][:20]:
        result.errors.append(
            ValidationIssue(
                row=int(index) + 2,
                column="planned_finish",
                problem="Planned finish is before planned start.",
                fix_hint="Correct the dates or activity duration.",
            )
        )
    bad_disciplines = ~coerced["discipline"].isin(ALLOWED_DISCIPLINES)
    for index in coerced.index[bad_disciplines][:20]:
        result.errors.append(
            ValidationIssue(
                row=int(index) + 2,
                column="discipline",
                problem=f"Unsupported discipline '{coerced.at[index, 'discipline']}'.",
                fix_hint=f"Use one of: {', '.join(sorted(ALLOWED_DISCIPLINES))}.",
            )
        )
    if result.errors:
        return result
    result.passed_checks.extend(
        [
            "Dates and numeric fields are parseable",
            "Activity values are internally valid",
        ]
    )
    try:
        graph, starts, finishes = validate_network_integrity(
            coerced,
            require_single_start_finish=require_single_start_finish,
        )
        result.passed_checks.append(
            f"Network is acyclic and connected ({graph.number_of_edges():,} links)"
        )
        result.passed_checks.append(
            f"Start/finish integrity passed ({starts[0]} → {finishes[0]})"
        )
    except NetworkLogicError as exc:
        result.errors.append(
            ValidationIssue(
                row=None,
                column="predecessors",
                problem=str(exc),
                fix_hint=(
                    "Review predecessor IDs/relationships and remove open ends "
                    "or loops."
                ),
            )
        )
    return result
