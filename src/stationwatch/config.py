"""Configuration loading and validation for StationWatch."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    """Validated application and model settings."""

    seed: int = 2026
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_n_estimators: int = 100
    forest_max_depth: int | None = 10
    warning_threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an integer from 0 through 4294967295")
        if self.model_type not in {"logistic", "forest"}:
            raise ValueError("model_type must be 'logistic' or 'forest'")
        if (
            isinstance(self.logistic_c, bool)
            or not isinstance(self.logistic_c, (int, float))
            or not isfinite(self.logistic_c)
            or self.logistic_c <= 0
        ):
            raise ValueError("logistic_c must be a positive number")
        if type(self.forest_n_estimators) is not int or self.forest_n_estimators <= 0:
            raise ValueError("forest_n_estimators must be a positive integer")
        if self.forest_max_depth is not None and (
            type(self.forest_max_depth) is not int or self.forest_max_depth <= 0
        ):
            raise ValueError("forest_max_depth must be a positive integer or null")
        if (
            isinstance(self.warning_threshold, bool)
            or not isinstance(self.warning_threshold, (int, float))
            or not isfinite(self.warning_threshold)
            or not 0 <= self.warning_threshold <= 1
        ):
            raise ValueError("warning_threshold must be a number between 0 and 1")
        for name in ("runs_dir", "registry_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty directory path")


_CONFIG_FIELDS = {field.name for field in fields(Config)}
_ENV_FIELDS = {f"STATIONWATCH_{name.upper()}": name for name in _CONFIG_FIELDS}
_SERVING_ENV_FIELDS = {"STATIONWATCH_HOST", "STATIONWATCH_PORT"}


def _validate_keys(values: Mapping[str, Any], source: str) -> None:
    unknown = sorted(set(values) - _CONFIG_FIELDS)
    if unknown:
        raise ValueError(
            f"Unknown {source} setting(s): {', '.join(unknown)}. "
            f"Supported settings: {', '.join(sorted(_CONFIG_FIELDS))}."
        )


def _parse_environment(environ: Mapping[str, str]) -> dict[str, Any]:
    unknown = sorted(
        key
        for key in environ
        if key.startswith("STATIONWATCH_")
        and key not in _ENV_FIELDS
        and key not in _SERVING_ENV_FIELDS
    )
    if unknown:
        raise ValueError(
            f"Unknown environment variable(s): {', '.join(unknown)}. "
            f"Use one of: {', '.join(sorted(_ENV_FIELDS))}."
        )

    parsed: dict[str, Any] = {}
    converters = {
        "seed": int,
        "logistic_c": float,
        "forest_n_estimators": int,
        "forest_max_depth": int,
        "warning_threshold": float,
    }
    for variable, name in _ENV_FIELDS.items():
        if variable not in environ:
            continue
        raw = environ[variable]
        try:
            if name == "forest_max_depth" and raw.strip().lower() in {
                "none",
                "null",
            }:
                parsed[name] = None
            else:
                parsed[name] = converters.get(name, str)(raw)
        except ValueError as exc:
            expected = {
                "seed": "an integer",
                "logistic_c": "a number",
                "forest_n_estimators": "an integer",
                "forest_max_depth": "a positive integer or 'none'",
                "warning_threshold": "a number",
            }.get(name, "a valid value")
            raise ValueError(f"{variable} must be {expected}; got {raw!r}") from exc
    return parsed


def load_config(
    yaml_path: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load settings in default, YAML, environment, then override order.

    ``overrides`` is intended for explicit CLI values and accepts Config field
    names as keys. Pass ``environ`` to make environment-dependent use testable.
    """
    values: dict[str, Any] = {}
    if yaml_path is not None:
        path = Path(yaml_path)
        try:
            with path.open(encoding="utf-8") as stream:
                loaded = yaml.safe_load(stream)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Configuration file not found: {path}") from exc
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML configuration in {path}: {exc}") from exc
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration file {path} must contain a YAML mapping")
        _validate_keys(loaded, "YAML")
        values.update(loaded)

    values.update(_parse_environment(os.environ if environ is None else environ))
    explicit = {} if overrides is None else dict(overrides)
    _validate_keys(explicit, "override")
    values.update(explicit)
    try:
        return Config(**values)
    except TypeError as exc:
        raise ValueError(f"Invalid configuration value: {exc}") from exc
