"""Command-line orchestrator for the complete reproducible workflow."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

from schedule_risk.logging_config import configure_logging
from schedule_risk.model import load_model_bundle, train_and_save
from schedule_risk.montecarlo import simulate_completion
from schedule_risk.predict import score_schedule
from schedule_risk.report_export import write_atomic_bytes, write_atomic_text
from schedule_risk.schedule_generator import write_sample_data
from schedule_risk.utils import load_config, project_root

LOGGER = logging.getLogger(__name__)


def _read_schedule(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in (
        "planned_start",
        "planned_finish",
        "actual_start",
        "actual_finish",
        "data_date",
    ):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


def generate() -> None:
    """Regenerate all synthetic data from the central seed."""

    write_sample_data(load_config())


def train() -> None:
    """Train and persist the grouped-CV classifier/regressor bundle."""

    root = project_root()
    history = _read_schedule(root / "data" / "sample_history.csv")

    def progress(value: float, message: str) -> None:
        LOGGER.info("%.0f%% %s", value * 100, message)

    train_and_save(
        history,
        path=root / "models" / "model_bundle.joblib",
        config=load_config(),
        progress_callback=progress,
    )


def score() -> pd.DataFrame:
    """Score the bundled live schedule and save the ranked CSV atomically."""

    root = project_root()
    schedule = _read_schedule(root / "data" / "sample_schedule.csv")
    register = score_schedule(schedule, load_model_bundle(), load_config())
    write_atomic_bytes(
        root / ".artifacts" / "cli" / "sample_scored_schedule.csv",
        register.to_csv(index=False).encode("utf-8"),
    )
    return register


def simulate() -> None:
    """Run the configured completion forecast and save a JSON summary."""

    root = project_root()
    config = load_config()
    schedule = _read_schedule(root / "data" / "sample_schedule.csv")
    register_path = root / ".artifacts" / "cli" / "sample_scored_schedule.csv"
    register = (
        pd.read_csv(register_path)
        if register_path.exists()
        else score_schedule(schedule, load_model_bundle(), config)
    )
    bundle = load_model_bundle()

    def progress(value: float, message: str) -> None:
        LOGGER.info("%.0f%% %s", value * 100, message)

    result = simulate_completion(
        schedule,
        register,
        iterations=config["monte_carlo"]["iterations"],
        seed=config["seed"],
        residual_std_days=bundle["metadata"]["residual_std_days"],
        progress_callback=progress,
        config=config,
    )
    write_atomic_text(
        root / ".artifacts" / "cli" / "sample_simulation_summary.json",
        json.dumps(result.to_serializable(), indent=2),
    )


def launch_app() -> None:
    """Launch the Streamlit product using the active Python environment."""

    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "app/Home.py"],
        cwd=project_root(),
        check=True,
    )


def main() -> None:
    """Parse workflow stages and execute them in dependency order."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Regenerate CSV data")
    parser.add_argument("--train", action="store_true", help="Retrain the model bundle")
    parser.add_argument("--score", action="store_true", help="Score the live schedule")
    parser.add_argument("--simulate", action="store_true", help="Run Monte Carlo")
    parser.add_argument("--app", action="store_true", help="Launch Streamlit")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate, train, score, simulate, then launch the app",
    )
    args = parser.parse_args()
    configure_logging()
    if not any(vars(args).values()):
        parser.print_help()
        return
    if args.generate or args.all:
        generate()
    if args.train or args.all:
        train()
    if args.score or args.all:
        score()
    if args.simulate or args.all:
        simulate()
    if args.app or args.all:
        launch_app()


if __name__ == "__main__":
    main()
