"""Append-only JSONL experiment tracking for completed validation runs."""

from __future__ import annotations

import csv
import json
import subprocess
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from stationwatch.train import TrainingResult

LOG_NAME = "runs.jsonl"
_REQUIRED_FIELDS = {
    "run_id",
    "timestamp_utc",
    "sweep_id",
    "model_type",
    "configuration",
    "hyperparameters",
    "model_seed",
    "split_seed",
    "training_fingerprint",
    "git_commit",
    "git_dirty_status",
    "training_duration_seconds",
    "evaluation_duration_seconds",
    "validation_metrics",
    "library_versions",
}


def _log_path(runs_dir: str | Path) -> Path:
    return Path(runs_dir).expanduser() / LOG_NAME


def _git_metadata(project_root: str | Path) -> tuple[str, str]:
    root = Path(project_root)
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"
    return commit or "unknown", "dirty" if status.strip() else "clean"


def _library_versions() -> dict[str, str]:
    packages = ("stationwatch", "numpy", "pandas", "scikit-learn", "PyYAML")
    found: dict[str, str] = {}
    for package in packages:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = "unknown"
    return found


def _hyperparameters(result: TrainingResult) -> dict[str, Any]:
    if result.model_type == "baseline":
        return {"strategy": "most_frequent"}
    if result.model_type == "logistic":
        return {
            "C": result.config.logistic_c,
            "max_iter": 1000,
            "scaler": "StandardScaler",
        }
    if result.model_type == "forest":
        return {
            "n_estimators": result.config.forest_n_estimators,
            "max_depth": result.config.forest_max_depth,
            "n_jobs": 1,
        }
    raise ValueError(f"Unsupported model type: {result.model_type!r}")


def _metrics_dict(result: TrainingResult) -> dict[str, Any]:
    metrics = asdict(result.validation_metrics)
    rates = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "roc_auc",
    )
    for name in rates:
        value = metrics.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError(f"Invalid validation metric {name}: expected 0 to 1")
    matrix = metrics.get("confusion_matrix")
    if (
        not isinstance(matrix, (list, tuple))
        or len(matrix) != 2
        or any(not isinstance(row, (list, tuple)) or len(row) != 2 for row in matrix)
    ):
        raise ValueError("Invalid validation confusion matrix: expected a 2x2 matrix")
    if any(type(count) is not int or count < 0 for row in matrix for count in row):
        raise ValueError(
            "Invalid validation confusion matrix: counts must be non-negative integers"
        )
    metrics["confusion_matrix"] = [list(row) for row in matrix]
    return metrics


def record_run(
    result: TrainingResult,
    *,
    sweep_id: str,
    experiment_kind: str = "run",
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Append a completed result to ``Config.runs_dir/runs.jsonl`` and return it."""
    if not isinstance(sweep_id, str) or not sweep_id.strip():
        raise ValueError("sweep_id must be a non-empty string")
    if experiment_kind not in {"run", "candidate", "seed_sensitivity"}:
        raise ValueError(
            "experiment_kind must be 'run', 'candidate', or 'seed_sensitivity'"
        )
    metrics = _metrics_dict(result)
    durations = {
        "training_duration_seconds": result.training_duration_seconds,
        "evaluation_duration_seconds": result.evaluation_duration_seconds,
    }
    for name, duration in durations.items():
        if duration < 0:
            raise ValueError(f"{name} must be non-negative")

    repo = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    commit, dirty_status = _git_metadata(repo)
    effective_config = asdict(result.config)
    effective_config["model_type"] = result.model_type
    record: dict[str, Any] = {
        "run_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "sweep_id": sweep_id,
        "experiment_kind": experiment_kind,
        "model_type": result.model_type,
        "configuration": effective_config,
        "hyperparameters": _hyperparameters(result),
        "model_seed": result.model_seed,
        "split_seed": result.split_seed,
        "training_fingerprint": result.training_fingerprint,
        "git_commit": commit,
        "git_dirty_status": dirty_status,
        **durations,
        "validation_metrics": metrics,
        "confusion_matrix": metrics["confusion_matrix"],
        "library_versions": _library_versions(),
    }

    path = _log_path(result.config.runs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Validate existing history before appending, preserving it without masking
    # corruption or silently replacing prior experiment records.
    read_runs(result.config.runs_dir)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return record


def read_runs(
    runs_dir: str | Path = "runs",
    *,
    model_type: str | None = None,
    sweep_id: str | None = None,
) -> list[dict[str, Any]]:
    """Read and optionally filter records; missing and empty logs return []."""
    path = _log_path(runs_dir)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed run log at {path}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict) or not _REQUIRED_FIELDS.issubset(record):
                missing = sorted(
                    _REQUIRED_FIELDS - set(record)
                    if isinstance(record, dict)
                    else _REQUIRED_FIELDS
                )
                raise ValueError(
                    f"Malformed run record at {path}, line {line_number}; "
                    f"missing fields: {', '.join(missing)}"
                )
            _validate_record(record, path, line_number)
            record.setdefault("experiment_kind", "run")
            if model_type is not None and record["model_type"] != model_type:
                continue
            if sweep_id is not None and record["sweep_id"] != sweep_id:
                continue
            records.append(record)
    return records


def _validate_record(record: dict[str, Any], path: Path, line_number: int) -> None:
    metrics = record.get("validation_metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"Invalid validation metrics at {path}, line {line_number}")
    try:
        for name in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "average_precision",
            "roc_auc",
        ):
            value = metrics[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
            ):
                raise ValueError(name)
        matrix = metrics["confusion_matrix"]
        if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
            raise ValueError("confusion_matrix")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid validation metrics at {path}, line {line_number}: {exc}"
        ) from exc


def get_run(run_id: str, runs_dir: str | Path = "runs") -> dict[str, Any]:
    """Retrieve a single run by ID, or raise a clear KeyError."""
    matches = [record for record in read_runs(runs_dir) if record["run_id"] == run_id]
    if not matches:
        raise KeyError(f"No experiment run found with ID {run_id!r}")
    if len(matches) > 1:
        raise ValueError(f"Duplicate experiment run ID found: {run_id!r}")
    return matches[0]


def filter_runs(
    runs_dir: str | Path = "runs",
    *,
    model_type: str | None = None,
    sweep_id: str | None = None,
) -> list[dict[str, Any]]:
    """Filter records by model type and/or experiment sweep identifier."""
    return read_runs(runs_dir, model_type=model_type, sweep_id=sweep_id)


def find_best_run(
    runs_dir: str | Path = "runs", *, sweep_id: str | None = None
) -> dict[str, Any] | None:
    """Return highest validation F1; ties use timestamp then run ID."""
    records = read_runs(runs_dir, sweep_id=sweep_id)
    if not records:
        return None
    return min(
        records,
        key=lambda record: (
            -record["validation_metrics"]["f1"],
            record["timestamp_utc"],
            record["run_id"],
        ),
    )


def export_runs_csv(
    output_path: str | Path,
    runs_dir: str | Path = "runs",
    *,
    sweep_id: str | None = None,
    sweep_ids: set[str] | None = None,
) -> Path:
    """Export flattened configuration, provenance, and validation metrics to CSV."""
    records = read_runs(runs_dir, sweep_id=sweep_id)
    if sweep_ids is not None:
        records = [record for record in records if record["sweep_id"] in sweep_ids]
    columns = [
        "run_id",
        "timestamp_utc",
        "sweep_id",
        "experiment_kind",
        "model_type",
        "configuration",
        "hyperparameters",
        "model_seed",
        "split_seed",
        "training_fingerprint",
        "git_commit",
        "git_dirty_status",
        "training_duration_seconds",
        "evaluation_duration_seconds",
        "library_versions",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "roc_auc",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
        "confusion_matrix",
    ]
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for record in records:
            metrics = record["validation_metrics"]
            row = {key: record[key] for key in columns if key in record}
            row.update({key: metrics[key] for key in columns if key in metrics})
            row["configuration"] = json.dumps(record["configuration"], sort_keys=True)
            row["hyperparameters"] = json.dumps(
                record["hyperparameters"], sort_keys=True
            )
            row["library_versions"] = json.dumps(
                record["library_versions"], sort_keys=True
            )
            row["confusion_matrix"] = json.dumps(record["confusion_matrix"])
            writer.writerow(row)
    return destination
