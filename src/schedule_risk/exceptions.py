"""Custom exceptions with user-actionable messages."""

from __future__ import annotations


class ScheduleRiskError(Exception):
    """Base exception for expected application failures."""


class ScheduleSchemaError(ScheduleRiskError):
    """Raised when uploaded schedule columns or values are invalid."""


class NetworkLogicError(ScheduleRiskError):
    """Raised when schedule precedence logic cannot be evaluated safely."""


class ModelNotTrainedError(ScheduleRiskError):
    """Raised when scoring is requested without a trained model."""


class SimulationError(ScheduleRiskError):
    """Raised when Monte Carlo simulation cannot return a useful result."""


class MitigationError(ScheduleRiskError):
    """Raised when a mitigation action is incomplete or inconsistent."""
