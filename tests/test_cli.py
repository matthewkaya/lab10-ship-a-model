"""Tests for the experiment sweep CLI and reports."""

import csv
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stationwatch import cli
from stationwatch.config import Config
from stationwatch.data import DataSplit
from stationwatch.registry import list_versions, load_model, read_metadata
from stationwatch.tracking import read_runs
from stationwatch.train import train_model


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


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], 10),
        (["--forest-max-depth", "none"], None),
        (["--forest-max-depth", "7"], 7),
    ],
)
def test_nullable_forest_depth_cli_override(arguments, expected) -> None:
    parsed = cli.build_parser().parse_args(["sweep", *arguments])
    assert cli.config_from_args(parsed).forest_max_depth == expected


def test_nullable_forest_depth_respects_yaml_environment_and_cli(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "forest.yaml"
    config_path.write_text("forest_max_depth: 4\n")
    monkeypatch.setenv("STATIONWATCH_FOREST_MAX_DEPTH", "6")

    yaml_only = cli.build_parser().parse_args(["sweep", "--config", str(config_path)])
    environment = cli.build_parser().parse_args(
        ["sweep", "--config", str(config_path), "--forest-max-depth", "none"]
    )
    cli_value = cli.build_parser().parse_args(
        ["sweep", "--config", str(config_path), "--forest-max-depth", "8"]
    )

    monkeypatch.delenv("STATIONWATCH_FOREST_MAX_DEPTH")
    assert cli.config_from_args(yaml_only).forest_max_depth == 4
    monkeypatch.setenv("STATIONWATCH_FOREST_MAX_DEPTH", "6")
    omitted = cli.build_parser().parse_args(["sweep", "--config", str(config_path)])
    assert cli.config_from_args(omitted).forest_max_depth == 6
    assert cli.config_from_args(environment).forest_max_depth is None
    assert cli.config_from_args(cli_value).forest_max_depth == 8


def test_cli_reports_configuration_errors_without_traceback(
    monkeypatch, capsys
) -> None:
    monkeypatch.setenv("STATIONWATCH_SEEDZ", "4")
    exit_code = cli.main(["sweep"])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Configuration error:" in captured.err
    assert "STATIONWATCH_SEEDZ" in captured.err
    assert "Traceback" not in captured.err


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


def test_final_evaluation_and_registry_are_protected(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(19)

    def features(count):
        values = rng.normal(size=(count, len(cli.FEATURES)))
        return pd.DataFrame(values, columns=cli.FEATURES)

    X_train = features(80)
    y_train = pd.Series((X_train["hour"] > 0).astype(int), index=X_train.index)
    X_validation = features(20)
    y_validation = pd.Series(
        (X_validation["hour"] > 0).astype(int), index=X_validation.index
    )
    X_test = features(20)
    y_test = pd.Series((X_test["hour"] > 0).astype(int), index=X_test.index)
    split = DataSplit(
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        X_test=X_test,
        y_test=y_test,
        split_seed=2026,
        training_fingerprint="synthetic-training-fingerprint",
    )
    config = Config(
        seed=2026,
        model_type="logistic",
        logistic_c=1.0,
        warning_threshold=0.5,
        runs_dir=str(tmp_path / "runs"),
        registry_dir=str(tmp_path / "registry"),
    )
    logistic_result = train_model(split, config, model_type="logistic", model_seed=2026)
    forest_config = replace(
        config,
        model_type="forest",
        forest_n_estimators=100,
        forest_max_depth=10,
    )
    forest_result = train_model(
        split, forest_config, model_type="forest", model_seed=2026
    )
    baseline_result = train_model(split, config, model_type="baseline", model_seed=2026)
    selected = cli._candidate_summary("Logistic Regression C=1", logistic_result)
    forest = cli._candidate_summary("Random Forest depth 10", forest_result)
    baseline = cli._candidate_summary("Majority baseline", baseline_result)

    def source_record(candidate, run_id):
        return {
            "experiment_kind": "candidate",
            "sweep_id": "synthetic-sweep",
            "model_type": candidate["model_type"],
            "configuration": candidate["configuration"],
            "model_seed": candidate["model_seed"],
            "split_seed": candidate["split_seed"],
            "training_fingerprint": candidate["training_fingerprint"],
            "validation_metrics": json.loads(
                json.dumps(candidate["validation_metrics"])
            ),
            "run_id": run_id,
        }

    source_records = [
        source_record(selected, "logistic-source"),
        source_record(forest, "forest-source"),
        source_record(baseline, "baseline-source"),
    ]
    selection = {
        "candidate_sweep_id": "synthetic-sweep",
        "split_seed": 2026,
        "training_fingerprint": split.training_fingerprint,
        "selected_candidate": selected,
        "candidates": [baseline, selected, forest],
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    final_path = tmp_path / "reports" / "final.json"
    monkeypatch.setattr(cli, "create_data_split", lambda config: split)
    monkeypatch.setattr(cli, "read_runs", lambda *args, **kwargs: source_records)
    evaluation_count = 0
    original_test_metrics = cli.calculate_test_metrics

    def count_test_evaluation(*args, **kwargs):
        nonlocal evaluation_count
        evaluation_count += 1
        return original_test_metrics(*args, **kwargs)

    monkeypatch.setattr(cli, "calculate_test_metrics", count_test_evaluation)
    report = cli.finalize_selection(selection_path, final_path, project_root=tmp_path)
    assert evaluation_count == 1
    assert report["selected_run_id"] == "logistic-source"
    assert report["test_metrics"]["accuracy"] >= 0
    assert list_versions(config.registry_dir) == ["v0001", "v0002"]
    forest_metadata = read_metadata("v0001", config.registry_dir)
    logistic_metadata = read_metadata("v0002", config.registry_dir)
    assert "test_metrics" not in forest_metadata
    assert logistic_metadata["test_metrics"] == report["test_metrics"]
    assert logistic_metadata["shipped_model"] is True
    loaded = load_model("v0002", config.registry_dir)
    np.testing.assert_array_equal(
        loaded.predict(X_test), logistic_result.estimator.predict(X_test)
    )
    with pytest.raises(FileExistsError, match="refusing repeated"):
        cli.finalize_selection(selection_path, final_path, project_root=tmp_path)
    assert evaluation_count == 1
