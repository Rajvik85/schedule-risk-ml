"""Fast CPM-aware Monte Carlo project completion forecasting."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from schedule_risk.exceptions import SimulationError
from schedule_risk.network import build_graph
from schedule_risk.utils import load_config

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]


@dataclass
class SimulationResult:
    """Monte Carlo forecast outputs."""

    finish_offsets: np.ndarray
    finish_dates: pd.Series
    summary: dict[str, Any]
    criticality_index: pd.DataFrame
    tornado: pd.DataFrame
    completed_iterations: int
    requested_iterations: int
    provisional: bool

    def to_serializable(self) -> dict[str, Any]:
        """Return the result as JSON-safe objects."""

        return {
            "finish_offsets": self.finish_offsets.tolist(),
            "finish_dates": [
                value.isoformat() for value in pd.to_datetime(self.finish_dates)
            ],
            "summary": {
                key: value.isoformat() if isinstance(value, pd.Timestamp) else value
                for key, value in self.summary.items()
            },
            "criticality_index": self.criticality_index.to_dict(orient="records"),
            "tornado": self.tornado.to_dict(orient="records"),
            "completed_iterations": self.completed_iterations,
            "requested_iterations": self.requested_iterations,
            "provisional": self.provisional,
        }


def _compiled_network(
    schedule: pd.DataFrame,
) -> tuple[
    list[str],
    np.ndarray,
    list[list[tuple[int, str, float]]],
    list[list[tuple[int, str, float]]],
]:
    graph = build_graph(schedule)
    order = list(__import__("networkx").topological_sort(graph))
    index = {activity: position for position, activity in enumerate(order)}
    duration_lookup = schedule.set_index("activity_id")["planned_duration"].astype(
        float
    )
    base_durations = np.array(
        [duration_lookup.loc[activity] for activity in order],
        dtype=float,
    )
    predecessors: list[list[tuple[int, str, float]]] = [[] for _ in order]
    successors: list[list[tuple[int, str, float]]] = [[] for _ in order]
    for predecessor, successor, attributes in graph.edges(data=True):
        predecessor_index = index[predecessor]
        successor_index = index[successor]
        relation = str(attributes["relation"])
        lag = float(attributes["lag"])
        predecessors[successor_index].append((predecessor_index, relation, lag))
        successors[predecessor_index].append((successor_index, relation, lag))
    return order, base_durations, predecessors, successors


def _cpm_iteration(
    durations: np.ndarray,
    predecessors: list[list[tuple[int, str, float]]],
    successors: list[list[tuple[int, str, float]]],
) -> tuple[float, np.ndarray]:
    count = len(durations)
    early_start = np.zeros(count, dtype=float)
    early_finish = np.zeros(count, dtype=float)
    for activity in range(count):
        candidates: list[float] = []
        for predecessor, relation, lag in predecessors[activity]:
            if relation == "SS":
                candidates.append(early_start[predecessor] + lag)
            elif relation == "FF":
                candidates.append(early_finish[predecessor] + lag - durations[activity])
            else:
                candidates.append(early_finish[predecessor] + lag)
        early_start[activity] = max(0.0, max(candidates, default=0.0))
        early_finish[activity] = early_start[activity] + durations[activity]
    project_finish = float(early_finish.max(initial=0.0))

    late_finish = np.full(count, project_finish, dtype=float)
    late_start = np.zeros(count, dtype=float)
    for activity in range(count - 1, -1, -1):
        candidates = []
        for successor, relation, lag in successors[activity]:
            if relation == "SS":
                candidates.append(late_start[successor] - lag + durations[activity])
            elif relation == "FF":
                candidates.append(late_finish[successor] - lag)
            else:
                candidates.append(late_start[successor] - lag)
        if candidates:
            late_finish[activity] = min(candidates)
        late_start[activity] = late_finish[activity] - durations[activity]
    critical = np.isclose(late_start, early_start, atol=1e-7)
    return project_finish, critical


def simulate_completion(
    schedule: pd.DataFrame,
    risk_register: pd.DataFrame,
    *,
    iterations: int | None = None,
    seed: int | None = None,
    residual_std_days: float | None = None,
    timeout_seconds: float | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
    config: dict[str, Any] | None = None,
) -> SimulationResult:
    """Sample activity delay, propagate CPM, and summarize finish uncertainty.

    Activity delay occurrence comes from the classifier probability. Conditional
    delay magnitude is sampled from a gamma distribution anchored to the
    regressor's unconditional expected delay, with residual spread added only
    when a delay occurs.

    Args:
        schedule: Canonical live activity table.
        risk_register: Scored activities with probability and expected delay.
        iterations: Optional simulation count.
        seed: Optional reproducibility seed.
        residual_std_days: Optional model residual spread.
        timeout_seconds: Hard computation budget.
        progress_callback: Optional progress callback.
        cancel_callback: Optional cooperative cancellation check.
        config: Optional central configuration.

    Returns:
        Completion percentiles, activity criticality, and tornado data.

    Raises:
        SimulationError: If inputs cannot be aligned or no iteration completes.
    """

    cfg = config or load_config()
    simulation_cfg = cfg["monte_carlo"]
    requested = int(iterations or simulation_cfg["iterations"])
    if requested < 1:
        raise SimulationError("At least one simulation iteration is required.")
    random_seed = int(seed if seed is not None else cfg["seed"])
    residual = float(
        residual_std_days
        if residual_std_days is not None
        else simulation_cfg["residual_std_days"]
    )
    duration_impact_fraction = float(simulation_cfg["duration_impact_fraction"])
    timeout = float(
        timeout_seconds
        if timeout_seconds is not None
        else simulation_cfg["timeout_seconds"]
    )
    order, base_durations, predecessors, successors = _compiled_network(schedule)
    risk_by_id = risk_register.set_index("activity_id")
    missing = set(order).difference(risk_by_id.index)
    if missing:
        raise SimulationError(
            "Risk register does not cover every schedule activity. Re-score the "
            "current schedule before simulation."
        )
    probability = risk_by_id.loc[order, "risk_probability"].astype(float).to_numpy()
    expected = (
        risk_by_id.loc[order, "expected_delay_days"]
        .astype(float)
        .clip(lower=0)
        .to_numpy()
    )
    conditional_mean = np.divide(
        expected,
        np.maximum(probability, 0.05),
        out=np.zeros_like(expected),
    )
    conditional_mean = np.clip(conditional_mean, 0.0, 120.0)
    rng = np.random.default_rng(random_seed)
    finish_offsets = np.zeros(requested, dtype=float)
    critical_counts = np.zeros(len(order), dtype=int)
    delay_matrix = np.zeros((requested, len(order)), dtype=np.float32)
    start_clock = time.monotonic()
    completed = 0
    batch_size = int(simulation_cfg["batch_size"])
    provisional = False

    for iteration in range(requested):
        occurs = rng.random(len(order)) < probability
        magnitude = rng.gamma(shape=2.0, scale=np.maximum(conditional_mean, 0.1) / 2.0)
        noise = np.maximum(0.0, rng.normal(0.0, residual, len(order)))
        delays = (
            occurs * np.clip(magnitude + noise, 0.0, 150.0) * duration_impact_fraction
        )
        delays[base_durations == 0] = 0.0
        finish, critical = _cpm_iteration(
            base_durations + delays,
            predecessors,
            successors,
        )
        finish_offsets[iteration] = finish
        critical_counts += critical.astype(int)
        delay_matrix[iteration] = delays
        completed = iteration + 1
        boundary = completed % batch_size == 0 or completed == requested
        if boundary and progress_callback:
            progress_callback(
                completed / requested,
                f"Propagated {completed:,} of {requested:,} schedule scenarios",
            )
        if boundary and cancel_callback and cancel_callback():
            provisional = True
            break
        if boundary and time.monotonic() - start_clock >= timeout:
            provisional = True
            break

    if completed == 0:
        raise SimulationError(
            "The simulation ended before any scenario completed. Reduce schedule "
            "size or increase the configured time budget."
        )
    finish_offsets = finish_offsets[:completed]
    delay_matrix = delay_matrix[:completed]
    project_start = pd.to_datetime(schedule["planned_start"]).min()
    finish_dates = pd.Series(
        project_start + pd.to_timedelta(finish_offsets, unit="D"),
        name="finish_date",
    )
    quantile_offsets = np.quantile(finish_offsets, [0.50, 0.80, 0.90])
    planned_finish_date = pd.to_datetime(schedule["planned_finish"]).max()
    planned_finish_offset = float((planned_finish_date - project_start).days)
    summary = {
        "planned_finish": pd.Timestamp(planned_finish_date),
        "p50_date": pd.Timestamp(
            project_start + pd.to_timedelta(quantile_offsets[0], unit="D")
        ),
        "p80_date": pd.Timestamp(
            project_start + pd.to_timedelta(quantile_offsets[1], unit="D")
        ),
        "p90_date": pd.Timestamp(
            project_start + pd.to_timedelta(quantile_offsets[2], unit="D")
        ),
        "p50_variance_days": float(quantile_offsets[0] - planned_finish_offset),
        "p80_variance_days": float(quantile_offsets[1] - planned_finish_offset),
        "p90_variance_days": float(quantile_offsets[2] - planned_finish_offset),
        "mean_finish_offset_days": float(finish_offsets.mean()),
    }
    schedule_lookup = schedule.set_index("activity_id")
    criticality = pd.DataFrame(
        {
            "activity_id": order,
            "criticality_index": 100.0 * critical_counts / completed,
        }
    )
    criticality["activity_name"] = criticality["activity_id"].map(
        schedule_lookup["activity_name"]
    )
    criticality["discipline"] = criticality["activity_id"].map(
        schedule_lookup["discipline"]
    )
    criticality = criticality.sort_values(
        "criticality_index", ascending=False
    ).reset_index(drop=True)

    finish_std = float(finish_offsets.std())
    correlations = np.zeros(len(order), dtype=float)
    if finish_std > 0:
        for activity in range(len(order)):
            delay_values = delay_matrix[:, activity].astype(float)
            if delay_values.std() > 0:
                correlations[activity] = np.corrcoef(
                    delay_values,
                    finish_offsets,
                )[0, 1]
    tornado = pd.DataFrame(
        {
            "activity_id": order,
            "finish_correlation": np.nan_to_num(correlations),
            "mean_sampled_delay": delay_matrix.mean(axis=0),
        }
    )
    tornado["activity_name"] = tornado["activity_id"].map(
        schedule_lookup["activity_name"]
    )
    tornado["discipline"] = tornado["activity_id"].map(schedule_lookup["discipline"])
    tornado["wbs_path"] = tornado["activity_id"].map(schedule_lookup["wbs_path"])
    tornado["impact_score"] = (
        tornado["finish_correlation"].abs() * tornado["mean_sampled_delay"]
    )
    tornado = tornado.sort_values("impact_score", ascending=False).reset_index(
        drop=True
    )
    return SimulationResult(
        finish_offsets=finish_offsets,
        finish_dates=finish_dates,
        summary=summary,
        criticality_index=criticality,
        tornado=tornado,
        completed_iterations=completed,
        requested_iterations=requested,
        provisional=provisional or completed < requested,
    )
