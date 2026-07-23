"""Deterministic synthetic EPC schedule and history generation.

Every organization, activity, and outcome is fictional. The generator embeds
documented statistical patterns for demonstration and testing; it does not
reproduce any employer or client schedule.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schedule_risk.network import calculate_cpm, parse_predecessors
from schedule_risk.utils import load_config, project_root

LOGGER = logging.getLogger(__name__)

DISCIPLINES = ("CIVIL", "MECH", "PIPING", "E&I", "COMM", "PROC")
EXECUTION_ORDER = ("PROC", "CIVIL", "MECH", "PIPING", "E&I", "COMM")
CONTRACTORS = (
    "Atlas EPC",
    "Bluewater Works",
    "Orion Industrial",
    "Summit Projects",
)
AREAS = ("Utilities", "Process A", "Process B", "Tank Farm", "Offsites")
CALENDARS = ("5d", "6d", "7d")

BASE_DURATION = {
    "PROC": 18,
    "CIVIL": 12,
    "MECH": 9,
    "PIPING": 8,
    "E&I": 7,
    "COMM": 5,
}
DISCIPLINE_DELAY = {
    "PROC": 4.0,
    "CIVIL": 1.5,
    "MECH": 3.5,
    "PIPING": 6.0,
    "E&I": 5.5,
    "COMM": 4.0,
}
ACTIVITY_VERBS = {
    "PROC": ("Approve", "Fabricate", "Inspect", "Deliver"),
    "CIVIL": ("Excavate", "Form", "Pour", "Backfill"),
    "MECH": ("Set", "Align", "Grout", "Test"),
    "PIPING": ("Fabricate", "Erect", "Weld", "Hydrotest"),
    "E&I": ("Pull", "Terminate", "Loop-check", "Energize"),
    "COMM": ("Pre-commission", "Function-test", "Start up", "Handover"),
}


def _season(date: pd.Timestamp) -> str:
    if date.month in {6, 7, 8, 9}:
        return "MONSOON"
    if date.month in {11, 12, 1, 2}:
        return "COOL"
    return "DRY"


def _bucket_counts(total: int, buckets: int) -> list[int]:
    counts = [total // buckets] * buckets
    for index in range(total % buckets):
        counts[index] += 1
    return counts


def _build_project_network(
    project_id: str,
    activity_count: int,
    rng: np.random.Generator,
    start_date: pd.Timestamp,
) -> pd.DataFrame:
    if activity_count < 62:
        raise ValueError("At least 62 activities are needed for a logical EPC network.")

    rows: list[dict[str, Any]] = []
    start_id = f"{project_id}-A0001"
    rows.append(
        {
            "project_id": project_id,
            "activity_id": start_id,
            "activity_name": "Project start milestone",
            "wbs_path": f"{project_id}>Project",
            "discipline": "PROC",
            "planned_duration": 0,
            "predecessors": "",
            "calendar": "7d",
            "contractor": "Atlas EPC",
            "crew_size": 0,
            "procurement_dependency": False,
            "weather_sensitive": False,
            "complexity_score": 1,
        }
    )

    counts = _bucket_counts(activity_count - 2, len(AREAS) * len(EXECUTION_ORDER))
    bucket_index = 0
    serial = 2
    bucket_activities: dict[tuple[int, str], list[str]] = {}
    for area_index, area in enumerate(AREAS):
        for discipline_index, discipline in enumerate(EXECUTION_ORDER):
            count = counts[bucket_index]
            bucket_index += 1
            current_ids: list[str] = []
            for local_index in range(count):
                activity_id = f"{project_id}-A{serial:04d}"
                serial += 1
                if local_index == 0:
                    if discipline_index == 0:
                        predecessors = f"{start_id}:FS"
                    else:
                        previous_discipline = EXECUTION_ORDER[discipline_index - 1]
                        upstream = bucket_activities[(area_index, previous_discipline)]
                        relations = [f"{upstream[-1]}:FS"]
                        if len(upstream) > 2:
                            relations.append(f"{upstream[-3]}:FF+1")
                        predecessors = ",".join(relations)
                else:
                    relations = [f"{current_ids[-1]}:FS"]
                    if local_index >= 3 and local_index % 6 == 0:
                        relations.append(f"{current_ids[-3]}:SS+2")
                    predecessors = ",".join(relations)

                area_factor = 1.16 if area_index == 1 else rng.uniform(0.78, 1.02)
                duration = max(
                    1,
                    int(
                        round(
                            rng.lognormal(
                                mean=np.log(BASE_DURATION[discipline]),
                                sigma=0.30,
                            )
                            * area_factor
                        )
                    ),
                )
                complexity = int(
                    np.clip(
                        round(rng.normal(2.7 + (discipline in {"PIPING", "E&I"}), 1.0)),
                        1,
                        5,
                    )
                )
                contractor_probabilities = [0.26, 0.24, 0.28, 0.22]
                contractor = str(rng.choice(CONTRACTORS, p=contractor_probabilities))
                procurement = bool(
                    discipline == "PROC"
                    or (discipline in {"MECH", "PIPING", "E&I"} and rng.random() < 0.28)
                )
                weather_sensitive = bool(
                    discipline in {"CIVIL", "PIPING"} and rng.random() < 0.48
                )
                calendar = str(
                    rng.choice(
                        CALENDARS,
                        p=(
                            [0.10, 0.64, 0.26]
                            if discipline != "PROC"
                            else [0.05, 0.25, 0.70]
                        ),
                    )
                )
                verb = ACTIVITY_VERBS[discipline][local_index % 4]
                rows.append(
                    {
                        "project_id": project_id,
                        "activity_id": activity_id,
                        "activity_name": (
                            f"{verb} {area} {discipline} work pack "
                            f"{local_index + 1:02d}"
                        ),
                        "wbs_path": f"{project_id}>{area}>{discipline}",
                        "discipline": discipline,
                        "planned_duration": duration,
                        "predecessors": predecessors,
                        "calendar": calendar,
                        "contractor": contractor,
                        "crew_size": int(rng.integers(4, 29)),
                        "procurement_dependency": procurement,
                        "weather_sensitive": weather_sensitive,
                        "complexity_score": complexity,
                    }
                )
                current_ids.append(activity_id)
            bucket_activities[(area_index, discipline)] = current_ids

    finish_id = f"{project_id}-A{activity_count:04d}"
    finish_predecessors = ",".join(
        f"{bucket_activities[(area_index, 'COMM')][-1]}:FS"
        for area_index in range(len(AREAS))
    )
    rows.append(
        {
            "project_id": project_id,
            "activity_id": finish_id,
            "activity_name": "Project finish milestone",
            "wbs_path": f"{project_id}>Project",
            "discipline": "COMM",
            "planned_duration": 0,
            "predecessors": finish_predecessors,
            "calendar": "7d",
            "contractor": "Summit Projects",
            "crew_size": 0,
            "procurement_dependency": False,
            "weather_sensitive": False,
            "complexity_score": 2,
        }
    )
    frame = pd.DataFrame(rows)
    cpm = calculate_cpm(frame)
    frame = frame.merge(cpm, on="activity_id", validate="one_to_one")
    frame["planned_start"] = start_date + pd.to_timedelta(
        frame["early_start_day"], unit="D"
    )
    frame["planned_finish"] = start_date + pd.to_timedelta(
        frame["early_finish_day"], unit="D"
    )
    frame["execution_season"] = frame["planned_start"].map(_season)
    return frame


def _inject_outcomes(
    planned: pd.DataFrame,
    rng: np.random.Generator,
    delay_severity: float,
    weak_contractor: bool,
) -> pd.DataFrame:
    frame = planned.copy()
    merge_load = frame["predecessor_count"].clip(upper=6)
    low_float = np.maximum(0.0, 8.0 - frame["total_float"].clip(upper=8.0))
    weak = (
        (frame["contractor"] == "Orion Industrial").astype(float)
        if weak_contractor
        else 0.0
    )
    weather = frame["weather_sensitive"].astype(float) * (
        frame["execution_season"] == "MONSOON"
    ).astype(float)
    mean_delay = (
        frame["discipline"].map(DISCIPLINE_DELAY).astype(float)
        + 7.0 * weak
        + 5.0 * frame["procurement_dependency"].astype(float)
        + 6.0 * weather
        + 1.3 * (frame["complexity_score"] - 1)
        + 1.7 * np.maximum(0, merge_load - 1)
        + 0.55 * low_float
    ) * delay_severity
    noise = rng.normal(0.0, 4.2, len(frame))
    occurrence = rng.random(len(frame)) < np.clip(mean_delay / 24.0, 0.08, 0.92)
    delay = np.where(occurrence, np.maximum(0, np.rint(mean_delay + noise)), 0)
    delay = delay.astype(int)
    delay[frame["planned_duration"].eq(0)] = 0
    frame["delay_days"] = delay

    inherited: dict[str, int] = {}
    for row in frame.sort_values("network_depth").itertuples(index=False):
        predecessors = parse_predecessors(row.predecessors)
        inherited_delay = max(
            (inherited.get(item.activity_id, 0) for item in predecessors),
            default=0,
        )
        inherited[str(row.activity_id)] = int(
            round(0.18 * inherited_delay + int(row.delay_days))
        )
    inherited_series = frame["activity_id"].map(inherited).astype(int)
    start_slip = np.minimum(inherited_series, 8)
    frame["actual_start"] = frame["planned_start"] + pd.to_timedelta(
        start_slip, unit="D"
    )
    frame["actual_finish"] = frame["planned_finish"] + pd.to_timedelta(
        inherited_series, unit="D"
    )
    return frame


def generate_historical_projects(
    *,
    project_count: int = 12,
    min_activities: int = 600,
    max_activities: int = 900,
    seed: int = 42,
    delay_severity: float = 1.0,
    weak_contractor: bool = True,
) -> pd.DataFrame:
    """Generate completed synthetic EPC projects with activity outcomes.

    Args:
        project_count: Number of independent projects.
        min_activities: Minimum activities per project.
        max_activities: Maximum activities per project.
        seed: Reproducibility seed.
        delay_severity: Global multiplier for injected delay.
        weak_contractor: Whether to enable the systematic weak-contractor signal.

    Returns:
        Concatenated historical activity table.
    """

    if min_activities > max_activities:
        raise ValueError("min_activities cannot exceed max_activities.")
    rng = np.random.default_rng(seed)
    projects: list[pd.DataFrame] = []
    for project_index in range(project_count):
        project_id = f"HIST-{project_index + 1:02d}"
        activity_count = int(rng.integers(min_activities, max_activities + 1))
        start = pd.Timestamp("2018-01-08") + pd.DateOffset(months=8 * project_index)
        LOGGER.info("Generating %s with %s activities", project_id, activity_count)
        planned = _build_project_network(project_id, activity_count, rng, start)
        projects.append(_inject_outcomes(planned, rng, delay_severity, weak_contractor))
    return pd.concat(projects, ignore_index=True)


def generate_live_schedule(
    *,
    activity_count: int = 800,
    seed: int = 42,
    delay_severity: float = 1.0,
    weak_contractor: bool = True,
) -> pd.DataFrame:
    """Generate one in-progress synthetic live schedule.

    Actual dates are populated only where the activity has started or finished
    by the synthetic data date. They are status evidence, never model features.

    Args:
        activity_count: Target number of activities.
        seed: Reproducibility seed.
        delay_severity: Severity used for observed progress slippage.
        weak_contractor: Whether to enable the weak-contractor pattern.

    Returns:
        Canonical live schedule.
    """

    rng = np.random.default_rng(seed + 10_000)
    planned = _build_project_network(
        "LIVE-01",
        activity_count,
        rng,
        pd.Timestamp("2025-01-06"),
    )
    observed = _inject_outcomes(planned, rng, delay_severity, weak_contractor)
    project_span = (
        observed["planned_finish"].max() - observed["planned_start"].min()
    ).days
    data_date = observed["planned_start"].min() + pd.Timedelta(
        days=int(project_span * 0.44)
    )
    actual_duration = (
        observed["actual_finish"] - observed["actual_start"]
    ).dt.days.clip(lower=1)
    elapsed = (data_date - observed["actual_start"]).dt.days
    observed["percent_complete"] = (
        (100 * elapsed / actual_duration).clip(lower=0, upper=100).round(1)
    )
    observed["data_date"] = data_date
    not_started = observed["percent_complete"].eq(0)
    not_finished = observed["percent_complete"].lt(100)
    observed.loc[not_started, "actual_start"] = pd.NaT
    observed.loc[not_finished, "actual_finish"] = pd.NaT
    return observed.drop(columns=["delay_days"])


def write_sample_data(config: dict[str, Any] | None = None) -> tuple[Path, Path]:
    """Generate the configured historical and live CSV files.

    Args:
        config: Optional loaded configuration.

    Returns:
        Historical and live output paths.
    """

    cfg = config or load_config()
    generator = cfg["generator"]
    data_dir = project_root() / cfg["paths"]["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    history = generate_historical_projects(
        project_count=generator["historical_projects"],
        min_activities=generator["min_activities"],
        max_activities=generator["max_activities"],
        seed=cfg["seed"],
        delay_severity=generator["delay_severity"],
    )
    live = generate_live_schedule(
        activity_count=generator["demo_activities"],
        seed=cfg["seed"],
        delay_severity=generator["delay_severity"],
    )
    history_path = data_dir / "sample_history.csv"
    live_path = data_dir / "sample_schedule.csv"
    history.to_csv(history_path, index=False, date_format="%Y-%m-%d")
    live.to_csv(live_path, index=False, date_format="%Y-%m-%d")
    LOGGER.info("Wrote %s historical and %s live activities", len(history), len(live))
    return history_path, live_path
