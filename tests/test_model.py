"""Grouped-CV training and scoring tests."""

from __future__ import annotations

from pathlib import Path

import joblib

from schedule_risk.model import load_model_bundle, save_model_bundle, train_models
from schedule_risk.predict import score_schedule
from schedule_risk.schedule_generator import (
    generate_historical_projects,
    generate_live_schedule,
)
from schedule_risk.utils import load_config


def _fast_config() -> dict:
    config = load_config()
    config["model"].update(
        {
            "holdout_projects": 2,
            "cv_folds": 3,
            "search_iterations": 1,
            "n_jobs": 1,
        }
    )
    return config


def test_grouped_training_holds_out_complete_projects(tmp_path: Path) -> None:
    """No holdout project appears in development or contractor fitting."""

    history = generate_historical_projects(
        project_count=6,
        min_activities=65,
        max_activities=66,
        seed=11,
    )
    bundle = train_models(history, _fast_config())
    metadata = bundle["metadata"]
    assert not set(metadata["holdout_project_ids"]).intersection(
        metadata["development_project_ids"]
    )
    assert 0 <= metadata["classifier_metrics"]["roc_auc"] <= 1
    assert metadata["regressor_metrics"]["mae"] >= 0
    path = save_model_bundle(bundle, tmp_path / "bundle.joblib")
    assert path.exists()
    assert load_model_bundle(path)["metadata"]["seed"] == 42
    assert joblib.load(path)["classifier"] is not None


def test_live_scoring_is_ranked_and_explained() -> None:
    """Every scored row receives probabilities, delay, tier, and three drivers."""

    history = generate_historical_projects(
        project_count=6,
        min_activities=65,
        max_activities=65,
        seed=13,
    )
    bundle = train_models(history, _fast_config())
    live = generate_live_schedule(activity_count=70, seed=13)
    risk = score_schedule(live, bundle, _fast_config())
    assert risk["risk_rank"].tolist() == list(range(1, len(risk) + 1))
    assert risk["risk_probability"].between(0, 1).all()
    assert risk["expected_delay_days"].ge(0).all()
    assert risk[["top_driver_1", "top_driver_2", "top_driver_3"]].notna().all().all()
