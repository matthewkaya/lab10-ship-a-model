"""Tests for append-only experiment tracking."""

import csv
import json
from dataclasses import replace

import pytest

from stationwatch.config import Config
from stationwatch.data import create_data_split
from stationwatch.tracking import (
    export_runs_csv,
    filter_runs,
    find_best_run,
    get_run,
    read_runs,
    record_run,
)
from stationwatch.train import train_model


@pytest.fixture(scope="module")
def completed_result():
    config = Config(model_type="logistic")
    return train_model(create_data_split(config), config, model_seed=23)


def _record(result, runs_dir, sweep_id="sweep-a"):
    return record_run(
        replace(result, config=replace(result.config, runs_dir=str(runs_dir))),
        sweep_id=sweep_id,
    )


def test_recording_and_reading_a_run(tmp_path, completed_result) -> None:
    recorded = _record(completed_result, tmp_path / "runs")
    records = read_runs(tmp_path / "runs")
    assert records == [recorded]
    assert get_run(recorded["run_id"], tmp_path / "runs") == recorded


def test_multiple_runs_are_appended(tmp_path, completed_result) -> None:
    runs_dir = tmp_path / "runs"
    _record(completed_result, runs_dir)
    _record(completed_result, runs_dir)
    assert len(read_runs(runs_dir)) == 2


def test_run_identifiers_are_unique(tmp_path, completed_result) -> None:
    runs_dir = tmp_path / "runs"
    first = _record(completed_result, runs_dir)
    second = _record(completed_result, runs_dir)
    assert first["run_id"] != second["run_id"]


def test_configuration_and_fingerprint_are_preserved(
    tmp_path, completed_result
) -> None:
    recorded = _record(completed_result, tmp_path / "runs")
    assert recorded["configuration"]["model_type"] == "logistic"
    assert recorded["configuration"]["logistic_c"] == 1.0
    assert recorded["training_fingerprint"] == completed_result.training_fingerprint
    assert recorded["model_seed"] == 23
    assert recorded["split_seed"] == completed_result.split_seed


def test_git_commit_metadata_is_recorded(tmp_path, completed_result) -> None:
    recorded = _record(completed_result, tmp_path / "runs")
    assert recorded["git_commit"] != "unknown"
    assert len(recorded["git_commit"]) >= 40
    assert recorded["git_dirty_status"] in {"clean", "dirty"}


def test_filtering_by_model_type(tmp_path, completed_result) -> None:
    _record(completed_result, tmp_path / "runs")
    assert len(filter_runs(tmp_path / "runs", model_type="logistic")) == 1
    assert filter_runs(tmp_path / "runs", model_type="forest") == []


def test_filtering_by_sweep_identifier(tmp_path, completed_result) -> None:
    runs_dir = tmp_path / "runs"
    _record(completed_result, runs_dir, "sweep-a")
    _record(completed_result, runs_dir, "sweep-b")
    assert len(filter_runs(runs_dir, sweep_id="sweep-a")) == 1
    assert len(filter_runs(runs_dir, sweep_id="sweep-b")) == 1


def test_best_run_selection_by_f1(tmp_path, completed_result) -> None:
    runs_dir = tmp_path / "runs"
    low = replace(
        completed_result,
        validation_metrics=replace(completed_result.validation_metrics, f1=0.2),
    )
    high = replace(
        completed_result,
        validation_metrics=replace(completed_result.validation_metrics, f1=0.8),
    )
    _record(low, runs_dir)
    high_record = _record(high, runs_dir)
    assert find_best_run(runs_dir)["run_id"] == high_record["run_id"]


def test_best_run_ties_are_deterministic(tmp_path, completed_result) -> None:
    runs_dir = tmp_path / "runs"
    first = _record(completed_result, runs_dir)
    second = _record(completed_result, runs_dir)
    records = read_runs(runs_dir)
    tied = []
    for record in records:
        duplicate = record.copy()
        duplicate["validation_metrics"] = {
            **record["validation_metrics"],
            "f1": 0.7,
        }
        tied.append(duplicate)
    path = runs_dir / "runs.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in tied))
    expected = min(
        (first, second), key=lambda record: (record["timestamp_utc"], record["run_id"])
    )
    assert find_best_run(runs_dir)["run_id"] == expected["run_id"]


def test_csv_export_contains_configuration_and_metrics(
    tmp_path, completed_result
) -> None:
    runs_dir = tmp_path / "runs"
    _record(completed_result, runs_dir)
    destination = export_runs_csv(tmp_path / "reports" / "runs.csv", runs_dir)
    with destination.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["model_seed"] == "23"
    assert row["split_seed"] == str(completed_result.split_seed)
    assert row["training_fingerprint"] == completed_result.training_fingerprint
    assert json.loads(row["configuration"])["logistic_c"] == 1.0
    assert float(row["f1"]) == completed_result.validation_metrics.f1


def test_missing_and_empty_logs(tmp_path) -> None:
    assert read_runs(tmp_path / "missing") == []
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / "runs.jsonl").write_text("")
    assert read_runs(empty_dir) == []
    assert find_best_run(empty_dir) is None


def test_malformed_log_has_actionable_error(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "runs.jsonl").write_text('{"run_id":\n')
    with pytest.raises(ValueError, match="line 1"):
        read_runs(runs_dir)


def test_invalid_metrics_are_rejected(tmp_path, completed_result) -> None:
    invalid_metrics = replace(completed_result.validation_metrics, f1=1.5)
    invalid_result = replace(completed_result, validation_metrics=invalid_metrics)
    with pytest.raises(ValueError, match="f1"):
        _record(invalid_result, tmp_path / "runs")


def test_existing_records_are_preserved(tmp_path, completed_result) -> None:
    runs_dir = tmp_path / "runs"
    first = _record(completed_result, runs_dir)
    first_line = (runs_dir / "runs.jsonl").read_text()
    _record(completed_result, runs_dir)
    assert (runs_dir / "runs.jsonl").read_text().startswith(first_line)
    assert get_run(first["run_id"], runs_dir) == first


def test_tracking_records_training_and_evaluation_durations(
    tmp_path, completed_result
) -> None:
    record = _record(completed_result, tmp_path / "runs")
    assert record["training_duration_seconds"] >= 0
    assert record["evaluation_duration_seconds"] >= 0


def test_run_record_contains_versions_and_validation_only_metrics(
    tmp_path, completed_result
) -> None:
    record = _record(completed_result, tmp_path / "runs")
    assert {"numpy", "pandas", "scikit-learn"} <= set(record["library_versions"])
    assert "test_metrics" not in record
    assert (
        record["confusion_matrix"] == record["validation_metrics"]["confusion_matrix"]
    )
