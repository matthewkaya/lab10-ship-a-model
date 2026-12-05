"""Tests for configuration precedence and validation."""

from dataclasses import FrozenInstanceError

import pytest

from stationwatch.config import Config, load_config


def test_defaults() -> None:
    assert Config() == Config(
        seed=2026,
        model_type="logistic",
        logistic_c=1.0,
        forest_n_estimators=100,
        forest_max_depth=10,
        warning_threshold=0.5,
        runs_dir="runs",
        registry_dir="registry",
    )


def test_yaml_loading(tmp_path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model_type: forest\nforest_max_depth: null\n")
    config = load_config(config_file, environ={})
    assert config.model_type == "forest"
    assert config.forest_max_depth is None


def test_environment_override(tmp_path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("seed: 12\n")
    config = load_config(config_file, environ={"STATIONWATCH_SEED": "34"})
    assert config.seed == 34


def test_explicit_override() -> None:
    config = load_config(environ={"STATIONWATCH_SEED": "34"}, overrides={"seed": 56})
    assert config.seed == 56


@pytest.mark.parametrize(
    ("yaml_value", "environment", "overrides", "expected"),
    [
        ("seed: 1\n", {"STATIONWATCH_SEED": "2"}, {"seed": 3}, 3),
        ("seed: 1\n", {"STATIONWATCH_SEED": "2"}, {}, 2),
        ("seed: 1\n", {}, {}, 1),
        ("", {}, {}, 2026),
    ],
)
def test_full_precedence(
    tmp_path, yaml_value, environment, overrides, expected
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml_value)
    assert (
        load_config(config_file, environ=environment, overrides=overrides).seed
        == expected
    )


def test_config_is_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        Config().seed = 1


@pytest.mark.parametrize(
    "values",
    [
        {"seed": -1},
        {"seed": True},
        {"model_type": "random_forest"},
        {"logistic_c": 0},
        {"logistic_c": -1},
        {"logistic_c": float("inf")},
        {"forest_n_estimators": 0},
        {"forest_n_estimators": 1.5},
        {"forest_max_depth": 0},
        {"forest_max_depth": -2},
        {"warning_threshold": -0.1},
        {"warning_threshold": 1.1},
        {"warning_threshold": float("nan")},
        {"runs_dir": "  "},
        {"registry_dir": ""},
    ],
)
def test_invalid_values(values) -> None:
    with pytest.raises(ValueError):
        Config(**values)


def test_unknown_yaml_key(tmp_path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("modle_type: forest\n")
    with pytest.raises(ValueError, match="modle_type"):
        load_config(config_file, environ={})


def test_unknown_environment_variable() -> None:
    with pytest.raises(ValueError, match="STATIONWATCH_SEEDZ"):
        load_config(environ={"STATIONWATCH_SEEDZ": "1"})


def test_serving_environment_variables_are_separate_from_model_config() -> None:
    config = load_config(
        environ={"STATIONWATCH_HOST": "0.0.0.0", "STATIONWATCH_PORT": "7860"}
    )
    assert config == Config()


def test_misspelled_serving_environment_variable_is_rejected() -> None:
    with pytest.raises(ValueError, match="STATIONWATCH_HOTS"):
        load_config(environ={"STATIONWATCH_HOTS": "0.0.0.0"})


def test_nullable_depth_from_environment() -> None:
    config = load_config(environ={"STATIONWATCH_FOREST_MAX_DEPTH": "null"})
    assert config.forest_max_depth is None


def test_missing_yaml_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_config(tmp_path / "missing.yaml", environ={})


def test_malformed_yaml_file(tmp_path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model_type: [\n")
    with pytest.raises(ValueError, match="Malformed YAML"):
        load_config(config_file, environ={})
