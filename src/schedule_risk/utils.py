"""Shared configuration, hashing, and traceability utilities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from schedule_risk import __version__


def project_root() -> Path:
    """Return the repository root independent of operating system."""

    return Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load the central YAML configuration.

    Args:
        path: Optional alternate config path.

    Returns:
        Parsed configuration.
    """

    config_path = path or project_root() / "config.yaml"
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dataframe_hash(frame: pd.DataFrame) -> str:
    """Return a stable SHA-256 hash for a DataFrame.

    Args:
        frame: DataFrame to fingerprint.

    Returns:
        Hexadecimal hash.
    """

    row_hashes = pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    columns = "|".join(map(str, frame.columns)).encode()
    return hashlib.sha256(columns + row_hashes).hexdigest()


def mapping_hash(mapping: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 hash for JSON-compatible configuration."""

    payload = json.dumps(mapping, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def traceability_stamp(
    data: pd.DataFrame,
    config: Mapping[str, Any],
) -> dict[str, str]:
    """Build a common audit stamp for models and exports.

    Args:
        data: Input data being transformed.
        config: Active application configuration.

    Returns:
        Version, UTC timestamp, config hash, and input-data hash.
    """

    return {
        "version": __version__,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config_hash": mapping_hash(config),
        "input_data_hash": dataframe_hash(data),
    }
