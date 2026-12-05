"""Tests for the experiment sweep CLI and reports."""

import csv
import json

import pytest

from stationwatch import cli
from stationwatch.config import Config
from stationwatch.tracking import read_runs


def test_cli_configuration_precedence(tmp_path, monkeypatch) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("seed: 31\nlogistic_c: 0.4\nwarning_threshold: 0.6\n")
    monkeypatch.setenv("STATIONWATCH_SEED", "32")
    args = cli.build_parser().parse_args(
        ["sweep", "--config", str(config_file), "--seed", "33", "--logistic-c", "0.8"]
    )
    config = cli.config_from_args(args)
    assert config.seed == 33
    assert config.logistic_c == 0.8
    assert config.warning_threshold == 0.6


@pytest.fixture
def sweep_result(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    config = Config(seed=2026, runs_dir=str(runs_dir), warning_threshold=0.5)
    return cli.run_sweep(config, tmp_path / "reports")


def test_sweep_runs_expected_candidates_and_shared_fingerprint(sweep_result) -> None:
    summary = sweep_result
    assert len(summary["candidates"]) == 7
    assert summary["shared_training_fingerprint_verified"] is True
    assert all(
        item["training_fingerprint"] == summary["training_fingerprint"]
        for item in summary["candidates"]
    )
    assert [item["model_type"] for item in summary["candidates"]] == [
        "baseline",
        "logistic",
        "logistic",
        "logistic",
        "forest",
        "forest",
        "forest",
    ]
    assert summary["candidates"][0]["configuration"]["model_type"] == "baseline"
    assert summary["candidates"][0]["label"] == "Majority baseline"
    assert summary["candidates"][0]["hyperparameters"] == {"strategy": "most_frequent"}
    assert [
        item["configuration"]["logistic_c"] for item in summary["candidates"][1:4]
    ] == [0.1, 1.0, 10.0]
    assert [
        item["configuration"]["forest_max_depth"] for item in summary["candidates"][4:]
    ] == [5, 10, None]
    assert all(
        item["configuration"]["forest_n_estimators"] == 100
        for item in summary["candidates"][4:]
    )


def test_each_experiment_is_logged_immediately(tmp_path, monkeypatch) -> None:
    runs_dir = tmp_path / "runs"
    reports_dir = tmp_path / "reports"
    original_train = cli.train_model
    observations = []

    def observed_train(*args, **kwargs):
        observations.append(len(read_runs(runs_dir)))
        return original_train(*args, **kwargs)

    monkeypatch.setattr(cli, "train_model", observed_train)
    cli.run_sweep(Config(runs_dir=str(runs_dir)), reports_dir)
    assert observations[0] == 0
    assert observations[1:7] == list(range(1, 7))
    assert observations[7:] == [7, 8, 9]


def test_candidate_logging_and_seed_sensitivity_are_separate(
    tmp_path, sweep_result
) -> None:
    records = read_runs(tmp_path / "runs")
    candidate_id = sweep_result["candidate_sweep_id"]
    sensitivity_id = sweep_result["seed_sensitivity_sweep_id"]
    candidates = [record for record in records if record["sweep_id"] == candidate_id]
    sensitivity = [record for record in records if record["sweep_id"] == sensitivity_id]
    assert len(candidates) == 7
    assert len(sensitivity) == 3
    assert all(record["experiment_kind"] == "candidate" for record in candidates)
    assert all(
        record["experiment_kind"] == "seed_sensitivity" for record in sensitivity
    )
    assert [record["model_seed"] for record in sensitivity] == [2026, 2027, 2028]
    assert len({record["split_seed"] for record in records}) == 1
    assert len({record["training_fingerprint"] for record in records}) == 1


def test_best_candidate_and_effective_ties_are_reported(sweep_result) -> None:
    summary = sweep_result
    candidates = summary["candidates"]
    expected = max(candidates, key=lambda item: item["validation_metrics"]["f1"])
    assert summary["selected_candidate"] == expected
    assert summary["effectively_tied_candidates"]
    assert all(
        expected["validation_metrics"]["f1"] - candidate["validation_metrics"]["f1"]
        <= 0.01
        for candidate in summary["effectively_tied_candidates"]
    )


def test_seed_sensitivity_summaries(sweep_result) -> None:
    sensitivity = sweep_result["seed_sensitivity"]
    assert sensitivity["model_seeds"] == [2026, 2027, 2028]
    assert set(sensitivity["metric_summary"]) >= {
        "accuracy",
        "precision",
        "recall",
        "f1",
    }
    for values in sensitivity["metric_summary"].values():
        assert values["minimum"] <= values["mean"] <= values["maximum"]
        assert values["range"] == pytest.approx(values["maximum"] - values["minimum"])
    if sensitivity["identical_validation_results"]:
        assert sensitivity["identical_results_explanation"]


def test_csv_and_selection_json_are_generated(tmp_path, sweep_result) -> None:
    reports_dir = tmp_path / "reports"
    csv_path = reports_dir / "results.csv"
    selection_path = reports_dir / "selection.json"
    assert csv_path.exists()
    assert selection_path.exists()
    saved_summary = json.loads(selection_path.read_text())
    assert saved_summary["candidate_sweep_id"] == sweep_result["candidate_sweep_id"]
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    assert {row["experiment_kind"] for row in rows} == {
        "candidate",
        "seed_sensitivity",
    }


def test_sweep_reproducibility(tmp_path) -> None:
    results = []
    for index in range(2):
        runs = tmp_path / f"runs-{index}"
        reports = tmp_path / f"reports-{index}"
        summary = cli.run_sweep(Config(runs_dir=str(runs)), reports)
        results.append(summary)
    assert results[0]["training_fingerprint"] == results[1]["training_fingerprint"]
    assert [item["validation_metrics"] for item in results[0]["candidates"]] == [
        item["validation_metrics"] for item in results[1]["candidates"]
    ]
    assert [
        item["validation_metrics"] for item in results[0]["seed_sensitivity"]["runs"]
    ] == [item["validation_metrics"] for item in results[1]["seed_sensitivity"]["runs"]]
