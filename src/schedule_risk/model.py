"""Grouped-CV model training, honest held-out evaluation, and persistence."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from schedule_risk import __version__
from schedule_risk.exceptions import ModelNotTrainedError, ScheduleSchemaError
from schedule_risk.features import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    build_feature_frame,
    contractor_performance_table,
)
from schedule_risk.utils import load_config, project_root, traceability_stamp

LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[float, str], None]


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", list(NUMERIC_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _safe_auc(y_true: pd.Series, probabilities: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return 0.5
    return float(roc_auc_score(y_true, probabilities))


def _classification_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predicted = probabilities >= threshold
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    return {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": _safe_auc(y_true, probabilities),
        "confusion_matrix": matrix.tolist(),
    }


def _select_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    minimum_precision: float,
    fallback: float,
) -> tuple[float, dict[str, list[float]]]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    eligible = np.flatnonzero(precision[:-1] >= minimum_precision)
    if len(eligible):
        best = eligible[np.argmax(recall[:-1][eligible])]
        chosen = float(thresholds[best])
    else:
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
        chosen = float(thresholds[int(np.argmax(f1))]) if len(thresholds) else fallback
    curve_indices = np.linspace(
        0,
        max(0, len(thresholds) - 1),
        min(80, len(thresholds)),
        dtype=int,
    )
    curve = {
        "threshold": (
            thresholds[curve_indices].astype(float).tolist() if len(thresholds) else []
        ),
        "precision": (
            precision[:-1][curve_indices].astype(float).tolist()
            if len(thresholds)
            else []
        ),
        "recall": (
            recall[:-1][curve_indices].astype(float).tolist() if len(thresholds) else []
        ),
    }
    return chosen, curve


def _calibration_data(
    y_true: pd.Series,
    probabilities: np.ndarray,
    bins: int = 10,
) -> dict[str, list[float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.clip(np.digitize(probabilities, edges) - 1, 0, bins - 1)
    predicted: list[float] = []
    observed: list[float] = []
    counts: list[int] = []
    for bin_index in range(bins):
        mask = assignments == bin_index
        if not mask.any():
            continue
        predicted.append(float(probabilities[mask].mean()))
        observed.append(float(y_true.to_numpy()[mask].mean()))
        counts.append(int(mask.sum()))
    return {"predicted": predicted, "observed": observed, "count": counts}


def _jsonable_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in parameters.items()
    }


def train_models(
    history: pd.DataFrame,
    config: dict[str, Any] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Train classifier/regressor with grouped CV and untouched project holdout.

    The last configured project IDs are removed before any contractor aggregate,
    feature fitting, hyperparameter search, or threshold selection. They are
    evaluated once after the development choices are frozen.

    Args:
        history: Synthetic completed-project activities.
        config: Optional central configuration.
        progress_callback: Optional ``(fraction, message)`` UI callback.

    Returns:
        Persistable model bundle with estimators, lookup tables, and metadata.
    """

    cfg = config or load_config()
    model_cfg = cfg["model"]
    required = {"project_id", "delay_days"}
    missing = required.difference(history.columns)
    if missing:
        raise ScheduleSchemaError(
            f"Training history needs: {', '.join(sorted(missing))}."
        )
    project_ids = sorted(history["project_id"].astype(str).unique())
    holdout_count = int(model_cfg["holdout_projects"])
    if len(project_ids) <= holdout_count + 2:
        raise ScheduleSchemaError(
            "Training requires enough projects for grouped CV plus the holdout."
        )
    holdout_ids = project_ids[-holdout_count:]
    development = history.loc[~history["project_id"].isin(holdout_ids)].copy()
    holdout = history.loc[history["project_id"].isin(holdout_ids)].copy()
    threshold_days = float(model_cfg["delay_threshold_days"])

    if progress_callback:
        progress_callback(0.05, "Fitting historical contractor profiles")
    contractor_stats = contractor_performance_table(
        development,
        delay_threshold_days=threshold_days,
    )
    x_development = build_feature_frame(development, contractor_stats)
    x_holdout = build_feature_frame(holdout, contractor_stats)
    y_classification = development["delay_days"].gt(threshold_days).astype(int)
    y_regression = development["delay_days"].astype(float)
    y_holdout_classification = holdout["delay_days"].gt(threshold_days).astype(int)
    y_holdout_regression = holdout["delay_days"].astype(float)
    groups = development["project_id"].astype(str)
    folds = min(int(model_cfg["cv_folds"]), groups.nunique())
    cv = GroupKFold(n_splits=folds)

    classifier = Pipeline(
        [
            ("preprocess", _preprocessor()),
            (
                "estimator",
                HistGradientBoostingClassifier(
                    random_state=cfg["seed"],
                    class_weight="balanced",
                    early_stopping=True,
                ),
            ),
        ]
    )
    classifier_parameters = {
        "estimator__learning_rate": [0.04, 0.07, 0.10, 0.14],
        "estimator__max_leaf_nodes": [15, 23, 31, 47],
        "estimator__max_iter": [120, 180, 240],
        "estimator__l2_regularization": [0.0, 0.5, 1.5, 3.0],
        "estimator__min_samples_leaf": [15, 25, 40],
    }
    classifier_search = RandomizedSearchCV(
        classifier,
        classifier_parameters,
        n_iter=int(model_cfg["search_iterations"]),
        scoring="roc_auc",
        cv=cv,
        random_state=cfg["seed"],
        n_jobs=int(model_cfg["n_jobs"]),
        refit=True,
        return_train_score=False,
    )
    if progress_callback:
        progress_callback(0.15, "Grouped cross-validation: delay classifier")
    classifier_search.fit(x_development, y_classification, groups=groups)

    regressor = Pipeline(
        [
            ("preprocess", _preprocessor()),
            (
                "estimator",
                HistGradientBoostingRegressor(
                    random_state=cfg["seed"],
                    early_stopping=True,
                    loss="squared_error",
                ),
            ),
        ]
    )
    regressor_parameters = {
        "estimator__learning_rate": [0.04, 0.07, 0.10, 0.14],
        "estimator__max_leaf_nodes": [15, 23, 31, 47],
        "estimator__max_iter": [120, 180, 240],
        "estimator__l2_regularization": [0.0, 0.5, 1.5, 3.0],
        "estimator__min_samples_leaf": [15, 25, 40],
    }
    regressor_search = RandomizedSearchCV(
        regressor,
        regressor_parameters,
        n_iter=int(model_cfg["search_iterations"]),
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=cfg["seed"] + 1,
        n_jobs=int(model_cfg["n_jobs"]),
        refit=True,
        return_train_score=False,
    )
    if progress_callback:
        progress_callback(0.48, "Grouped cross-validation: delay regressor")
    regressor_search.fit(x_development, y_regression, groups=groups)

    if progress_callback:
        progress_callback(0.78, "Freezing threshold and touching the holdout once")
    development_probabilities = classifier_search.best_estimator_.predict_proba(
        x_development
    )[:, 1]
    operating_threshold, pr_curve = _select_threshold(
        y_classification,
        development_probabilities,
        minimum_precision=float(model_cfg.get("minimum_precision", 0.45)),
        fallback=float(model_cfg["operating_threshold"]),
    )
    holdout_probabilities = classifier_search.best_estimator_.predict_proba(x_holdout)[
        :, 1
    ]
    holdout_delays = np.maximum(
        0.0,
        regressor_search.best_estimator_.predict(x_holdout),
    )
    classifier_metrics = _classification_metrics(
        y_holdout_classification,
        holdout_probabilities,
        operating_threshold,
    )
    regressor_metrics = {
        "mae": float(mean_absolute_error(y_holdout_regression, holdout_delays)),
        "rmse": float(mean_squared_error(y_holdout_regression, holdout_delays) ** 0.5),
    }

    baseline_class_predictions = x_holdout["is_critical"].astype(bool).to_numpy()
    baseline_class_probabilities = baseline_class_predictions.astype(float)
    baseline_classifier_metrics = _classification_metrics(
        y_holdout_classification,
        baseline_class_probabilities,
        0.5,
    )
    discipline_means = development.groupby("discipline")["delay_days"].mean()
    baseline_delays = (
        holdout["discipline"]
        .map(discipline_means)
        .fillna(development["delay_days"].mean())
        .to_numpy()
    )
    baseline_regressor_metrics = {
        "mae": float(mean_absolute_error(y_holdout_regression, baseline_delays)),
        "rmse": float(mean_squared_error(y_holdout_regression, baseline_delays) ** 0.5),
    }

    importance = permutation_importance(
        classifier_search.best_estimator_,
        x_holdout,
        y_holdout_classification,
        scoring="roc_auc",
        n_repeats=4,
        random_state=cfg["seed"],
        n_jobs=int(model_cfg["n_jobs"]),
    )
    feature_importance = (
        pd.DataFrame(
            {
                "feature": list(MODEL_FEATURES),
                "importance": importance.importances_mean,
                "spread": importance.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    residuals = y_holdout_regression.to_numpy() - holdout_delays
    metadata = {
        **traceability_stamp(history, cfg),
        "package_version": __version__,
        "seed": cfg["seed"],
        "holdout_project_ids": holdout_ids,
        "development_project_ids": sorted(development["project_id"].unique()),
        "feature_columns": list(MODEL_FEATURES),
        "delay_threshold_days": threshold_days,
        "operating_threshold": operating_threshold,
        "classifier_metrics": classifier_metrics,
        "regressor_metrics": regressor_metrics,
        "baseline_classifier_metrics": baseline_classifier_metrics,
        "baseline_regressor_metrics": baseline_regressor_metrics,
        "calibration": _calibration_data(
            y_holdout_classification,
            holdout_probabilities,
        ),
        "precision_recall_curve": pr_curve,
        "classifier_cv_score": float(classifier_search.best_score_),
        "regressor_cv_mae": float(-regressor_search.best_score_),
        "classifier_parameters": _jsonable_parameters(classifier_search.best_params_),
        "regressor_parameters": _jsonable_parameters(regressor_search.best_params_),
        "residual_std_days": float(np.std(residuals, ddof=1)),
        "model_card": {
            "intended_use": (
                "Prioritize planner review and quantify synthetic EPC schedule "
                "uncertainty; not an autonomous contractual forecast."
            ),
            "training_data": (
                "Twelve generated EPC projects; two projects are untouched holdout."
            ),
            "limitations": (
                "Synthetic relationships omit resources, calendars, and owner-specific "
                "progress behavior."
            ),
            "failure_modes": (
                "Novel contractors, corrupted relationship exports, or schedules "
                "outside the EPC activity scale may be poorly calibrated."
            ),
        },
    }
    if progress_callback:
        progress_callback(1.0, "Model bundle ready")
    return {
        "classifier": classifier_search.best_estimator_,
        "regressor": regressor_search.best_estimator_,
        "contractor_stats": contractor_stats,
        "feature_importance": feature_importance,
        "discipline_means": discipline_means.to_dict(),
        "metadata": metadata,
    }


def save_model_bundle(bundle: dict[str, Any], path: Path) -> Path:
    """Persist a model bundle atomically with an adjacent JSON model card.

    Args:
        bundle: Trained bundle.
        path: Destination ``.joblib`` path.

    Returns:
        Final path.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    temporary_path: str | None = None
    try:
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        os.close(descriptor)
        descriptor = None
        joblib.dump(bundle, temporary_path, compress=3)
        with open(temporary_path, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary_path and Path(temporary_path).exists():
            Path(temporary_path).unlink()
    metadata_path = path.with_suffix(".metadata.json")
    metadata_temporary = metadata_path.with_suffix(".json.tmp")
    metadata_temporary.write_text(
        json.dumps(bundle["metadata"], indent=2, default=str),
        encoding="utf-8",
    )
    with metadata_temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    metadata_temporary.replace(metadata_path)
    return path


def load_model_bundle(path: Path | None = None) -> dict[str, Any]:
    """Load a persisted model bundle.

    Args:
        path: Optional bundle path.

    Returns:
        Trained bundle.

    Raises:
        ModelNotTrainedError: If the bundled model is absent or unreadable.
    """

    bundle_path = path or project_root() / "models" / "model_bundle.joblib"
    if not bundle_path.exists():
        raise ModelNotTrainedError(
            "No trained model bundle was found. Use the bundled model or retrain "
            "from sample_history.csv."
        )
    try:
        return joblib.load(bundle_path)
    except (OSError, ValueError, EOFError) as exc:
        raise ModelNotTrainedError(
            "The saved model is unreadable. Retrain it from the synthetic history."
        ) from exc


def train_and_save(
    history: pd.DataFrame,
    *,
    path: Path | None = None,
    config: dict[str, Any] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Train and atomically persist the complete model bundle.

    Args:
        history: Completed synthetic training history.
        path: Optional output path.
        config: Optional application configuration.
        progress_callback: Optional UI progress callback.

    Returns:
        Saved bundle.
    """

    bundle = train_models(history, config, progress_callback)
    output = path or project_root() / "models" / "model_bundle.joblib"
    save_model_bundle(bundle, output)
    LOGGER.info("Saved model bundle to %s", output)
    return bundle
