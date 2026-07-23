"""Monte Carlo reproducibility and statistical sanity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedule_risk.montecarlo import simulate_completion
from schedule_risk.schedule_generator import generate_live_schedule
from schedule_risk.utils import load_config


def _risk_for(schedule: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    return pd.DataFrame(
        {
            "activity_id": schedule["activity_id"],
            "risk_probability": rng.uniform(0.15, 0.70, len(schedule)),
            "expected_delay_days": rng.uniform(2.0, 14.0, len(schedule)),
        }
    )


def test_monte_carlo_is_reproducible_and_percentiles_are_ordered() -> None:
    """Same seed returns the same finish distribution with P50 <= P80 <= P90."""

    schedule = generate_live_schedule(activity_count=75, seed=21)
    risk = _risk_for(schedule)
    first = simulate_completion(schedule, risk, iterations=150, seed=9)
    second = simulate_completion(schedule, risk, iterations=150, seed=9)
    np.testing.assert_allclose(first.finish_offsets, second.finish_offsets)
    assert first.summary["p50_date"] <= first.summary["p80_date"]
    assert first.summary["p80_date"] <= first.summary["p90_date"]
    assert first.criticality_index["criticality_index"].between(0, 100).all()
    assert not first.tornado.empty


def test_timeout_returns_provisional_results() -> None:
    """Hard time budgets degrade to an explicitly provisional result."""

    schedule = generate_live_schedule(activity_count=70, seed=22)
    result = simulate_completion(
        schedule,
        _risk_for(schedule),
        iterations=1000,
        seed=10,
        timeout_seconds=0.00001,
        config=load_config(),
    )
    assert result.provisional
    assert 0 < result.completed_iterations < result.requested_iterations
