"""Pure Critical Path Method (CPM) calculations for P6-style networks.

The engine uses elapsed schedule days. Calendar-aware date display remains a
presentation concern; precedence math is deterministic and independent of I/O.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx
import pandas as pd

from schedule_risk.exceptions import NetworkLogicError

LOGGER = logging.getLogger(__name__)
RELATION_PATTERN = re.compile(r"^(.+?)(?::(FS|SS|FF)([+-]\d+)?)?$")


@dataclass(frozen=True)
class Predecessor:
    """A parsed precedence relationship.

    Attributes:
        activity_id: Predecessor activity identifier.
        relation: Finish-start, start-start, or finish-finish relationship.
        lag: Signed elapsed-day lag.
    """

    activity_id: str
    relation: str = "FS"
    lag: int = 0


def parse_predecessors(value: object) -> tuple[Predecessor, ...]:
    """Parse a comma-separated P6-like predecessor field.

    Accepted examples are ``A100:FS``, ``A200:SS+3``, ``A300:FF-2`` and a
    bare activity ID, which defaults to FS with zero lag.

    Args:
        value: Raw predecessor cell.

    Returns:
        Parsed relationships in source order.

    Raises:
        NetworkLogicError: If a token has an unsupported syntax.
    """

    if value is None or pd.isna(value) or not str(value).strip():
        return ()
    parsed: list[Predecessor] = []
    for raw_token in str(value).split(","):
        token = raw_token.strip()
        match = RELATION_PATTERN.fullmatch(token)
        if not match:
            raise NetworkLogicError(
                f"Predecessor token '{token}' is invalid. Use ACTIVITY:FS+2, "
                "ACTIVITY:SS-1, or ACTIVITY:FF."
            )
        activity_id, relation, lag_text = match.groups()
        parsed.append(
            Predecessor(
                activity_id=activity_id.strip(),
                relation=relation or "FS",
                lag=int(lag_text or 0),
            )
        )
    return tuple(parsed)


def build_graph(schedule: pd.DataFrame) -> nx.DiGraph:
    """Build and validate a directed precedence graph.

    Args:
        schedule: Activity table containing ``activity_id`` and
            ``predecessors``.

    Returns:
        A directed acyclic graph with relationship metadata.

    Raises:
        NetworkLogicError: For duplicate IDs, missing references, or cycles.
    """

    required = {"activity_id", "predecessors"}
    missing = required.difference(schedule.columns)
    if missing:
        raise NetworkLogicError(
            f"Network analysis needs columns: {', '.join(sorted(missing))}."
        )
    ids = schedule["activity_id"].astype(str)
    if ids.duplicated().any():
        duplicate = ids[ids.duplicated()].iloc[0]
        raise NetworkLogicError(
            f"Activity ID '{duplicate}' is duplicated. IDs must be unique."
        )
    graph = nx.DiGraph()
    graph.add_nodes_from(ids)
    known = set(ids)
    for row in schedule.itertuples(index=False):
        successor = str(row.activity_id)
        relationships = parse_predecessors(row.predecessors)
        if len(relationships) > 40:
            LOGGER.warning(
                "Activity %s has %s predecessors — unusual merge complexity",
                successor,
                len(relationships),
            )
        for predecessor in relationships:
            if predecessor.activity_id not in known:
                raise NetworkLogicError(
                    f"Activity '{successor}' references missing predecessor "
                    f"'{predecessor.activity_id}'. Add it or correct the ID."
                )
            if predecessor.activity_id == successor:
                raise NetworkLogicError(
                    f"Activity '{successor}' cannot be its own predecessor."
                )
            graph.add_edge(
                predecessor.activity_id,
                successor,
                relation=predecessor.relation,
                lag=predecessor.lag,
            )
    try:
        cycle = nx.find_cycle(graph)
    except nx.NetworkXNoCycle:
        cycle = []
    if cycle:
        cycle_path = " → ".join([edge[0] for edge in cycle] + [cycle[0][0]])
        raise NetworkLogicError(
            f"Circular logic detected: {cycle_path}. Break one relationship "
            "before running CPM."
        )
    return graph


def validate_network_integrity(
    schedule: pd.DataFrame,
    *,
    require_single_start_finish: bool = True,
) -> tuple[nx.DiGraph, list[str], list[str]]:
    """Validate graph logic and start/finish integrity.

    Args:
        schedule: Activity table.
        require_single_start_finish: Whether more than one open start or finish
            is an error.

    Returns:
        Graph, start IDs, and finish IDs.

    Raises:
        NetworkLogicError: If integrity rules fail.
    """

    graph = build_graph(schedule)
    starts = [node for node, degree in graph.in_degree() if degree == 0]
    finishes = [node for node, degree in graph.out_degree() if degree == 0]
    if require_single_start_finish and (len(starts) != 1 or len(finishes) != 1):
        raise NetworkLogicError(
            "The schedule must have one open start and one open finish; found "
            f"{len(starts)} start(s) and {len(finishes)} finish(es). Connect "
            "open ends to project start/finish milestones."
        )
    if graph and not nx.is_weakly_connected(graph):
        raise NetworkLogicError(
            "The schedule contains disconnected activity islands. Connect every "
            "activity to the main project network."
        )
    return graph, starts, finishes


def _forward_candidate(
    predecessor: str,
    successor: str,
    graph: nx.DiGraph,
    early_start: Mapping[str, float],
    early_finish: Mapping[str, float],
    durations: Mapping[str, float],
) -> float:
    relation = graph.edges[predecessor, successor]["relation"]
    lag = float(graph.edges[predecessor, successor]["lag"])
    if relation == "SS":
        return early_start[predecessor] + lag
    if relation == "FF":
        return early_finish[predecessor] + lag - durations[successor]
    return early_finish[predecessor] + lag


def calculate_cpm(
    schedule: pd.DataFrame,
    durations: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Run CPM forward/backward passes and calculate float.

    Total float is how long an activity can move without moving the project
    finish. Free float is how long it can move without moving the early date of
    an immediate successor.

    Args:
        schedule: Activity table with ID, duration, and predecessor columns.
        durations: Optional activity-duration overrides used by simulation.

    Returns:
        One row per activity with early/late offsets, total/free float,
        critical-path flag, network depth, and degree counts.

    Raises:
        NetworkLogicError: If durations or network logic are invalid.
    """

    graph, _, _ = validate_network_integrity(schedule)
    base_durations = dict(
        zip(
            schedule["activity_id"].astype(str),
            pd.to_numeric(schedule["planned_duration"], errors="coerce"),
            strict=True,
        )
    )
    if durations is not None:
        base_durations.update(
            {str(key): float(value) for key, value in durations.items()}
        )
    if any(pd.isna(value) or value < 0 for value in base_durations.values()):
        raise NetworkLogicError(
            "Durations must be numeric and non-negative before CPM can run."
        )

    order = list(nx.topological_sort(graph))
    early_start: dict[str, float] = {}
    early_finish: dict[str, float] = {}
    depth: dict[str, int] = {}
    for activity in order:
        predecessors = list(graph.predecessors(activity))
        early_start[activity] = max(
            (
                _forward_candidate(
                    predecessor,
                    activity,
                    graph,
                    early_start,
                    early_finish,
                    base_durations,
                )
                for predecessor in predecessors
            ),
            default=0.0,
        )
        early_start[activity] = max(0.0, early_start[activity])
        early_finish[activity] = early_start[activity] + base_durations[activity]
        depth[activity] = max(
            (depth[predecessor] + 1 for predecessor in predecessors),
            default=0,
        )

    project_finish = max(early_finish.values(), default=0.0)
    late_start: dict[str, float] = {}
    late_finish: dict[str, float] = {}
    for activity in reversed(order):
        successors = list(graph.successors(activity))
        finish_candidates: list[float] = []
        for successor in successors:
            relation = graph.edges[activity, successor]["relation"]
            lag = float(graph.edges[activity, successor]["lag"])
            if relation == "SS":
                finish_candidates.append(
                    late_start[successor] - lag + base_durations[activity]
                )
            elif relation == "FF":
                finish_candidates.append(late_finish[successor] - lag)
            else:
                finish_candidates.append(late_start[successor] - lag)
        late_finish[activity] = min(finish_candidates, default=project_finish)
        late_start[activity] = late_finish[activity] - base_durations[activity]

    rows: list[dict[str, object]] = []
    for activity in order:
        successor_slacks: list[float] = []
        for successor in graph.successors(activity):
            relation = graph.edges[activity, successor]["relation"]
            lag = float(graph.edges[activity, successor]["lag"])
            if relation == "SS":
                slack = early_start[successor] - (early_start[activity] + lag)
            elif relation == "FF":
                slack = early_finish[successor] - (early_finish[activity] + lag)
            else:
                slack = early_start[successor] - (early_finish[activity] + lag)
            successor_slacks.append(slack)
        total_float = late_start[activity] - early_start[activity]
        free_float = min(
            successor_slacks,
            default=project_finish - early_finish[activity],
        )
        rows.append(
            {
                "activity_id": activity,
                "early_start_day": round(early_start[activity], 3),
                "early_finish_day": round(early_finish[activity], 3),
                "late_start_day": round(late_start[activity], 3),
                "late_finish_day": round(late_finish[activity], 3),
                "total_float": round(max(0.0, total_float), 3),
                "free_float": round(max(0.0, free_float), 3),
                "is_critical": bool(abs(total_float) < 1e-8),
                "network_depth": depth[activity],
                "predecessor_count": graph.in_degree(activity),
                "successor_count": graph.out_degree(activity),
            }
        )
    return pd.DataFrame(rows)


def recompute_dates(
    schedule: pd.DataFrame,
    durations: Mapping[str, float],
) -> pd.DataFrame:
    """Recompute schedule offsets using modified durations.

    Args:
        schedule: Canonical activity table.
        durations: Duration overrides keyed by activity ID.

    Returns:
        CPM result with the modified duration included.
    """

    result = calculate_cpm(schedule, durations)
    duration_series = pd.Series(durations, name="modified_duration")
    return result.merge(
        duration_series.rename_axis("activity_id").reset_index(),
        on="activity_id",
        how="left",
    )


def critical_path(schedule: pd.DataFrame) -> list[str]:
    """Return critical activity IDs in topological order.

    Args:
        schedule: Canonical activity table.

    Returns:
        Ordered critical-path activity identifiers.
    """

    result = calculate_cpm(schedule)
    return result.loc[result["is_critical"], "activity_id"].tolist()
