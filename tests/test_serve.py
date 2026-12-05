"""Tests for serving inputs against saved, fitted registry models."""

import gradio as gr
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.data import FEATURES
from stationwatch.registry import save_model
from stationwatch.serve import (
    INTEGER_FEATURES,
    PredictionService,
    build_app,
    load_prediction_service,
    main,
)


@pytest.fixture
def saved_registry(tmp_path):
    root = tmp_path / "registry"
    values = np.array(
        [
            [6, 0, 10, 0, 15, 3, 0, 100],
            [8, 1, 15, 0, 23, 8, 0, 200],
            [17, 2, 18, 0.2, 27, 4, 1, 500],
            [21, 6, 5, 1.0, 35, 2, 0, 700],
        ],
        dtype=float,
    )
    frame = pd.DataFrame(values, columns=FEATURES)
    labels = np.array([0, 0, 1, 1])
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=4))
    model.fit(frame, labels)
    metadata = {
        "model_type": "logistic",
        "model_configuration": {"model_type": "logistic", "logistic_c": 1.0},
        "source_experiment_run_id": "test-run",
        "training_fingerprint": "synthetic-fingerprint",
        "split_seed": 2026,
        "model_seed": 4,
        "warning_threshold": 0.5,
        "validation_metrics": {"f1": 0.5},
        "baseline_validation_metrics": {"f1": 0.0},
        "feature_names": list(FEATURES),
        "git_commit": "test-commit",
        "python_version": "3.12",
        "library_versions": {"scikit-learn": "test"},
    }
    save_model(model, metadata, root)
    return root, model


@pytest.fixture
def service(saved_registry):
    root, _ = saved_registry
    return load_prediction_service(root, "v0001")


def valid_values():
    return (8, 2, 15.0, 0.0, 23, 10, 0, 100)


def test_successful_prediction_shape_and_threshold(service) -> None:
    result = service.predict_values(*valid_values())
    assert result["status"] == "ok"
    assert result["model_version"] == "v0001"
    assert 0 <= result["probability_runs_empty"] <= 1
    assert result["prediction"] in {0, 1}
    assert result["warning"] == (result["prediction"] == 1)


def test_human_readable_prediction_display(service) -> None:
    risk, probability, threshold, version = service.predict_display(*valid_values())
    assert risk.startswith(("HIGH RISK", "LOW RISK"))
    assert probability.endswith("%")
    assert threshold == "50.0%"
    assert version == "v0001"


def test_human_readable_display_shows_input_error(service) -> None:
    values = list(valid_values())
    values[0] = 23
    risk, probability, threshold, version = service.predict_display(*values)
    assert risk == "Input error: hour must be between 5 and 22"
    assert (probability, threshold, version) == ("—", "—", "v0001")


def test_integer_features_reject_fractional_values_without_gradio_rounding(
    saved_registry,
) -> None:
    root, _ = saved_registry
    app = build_app(root, "v0001")
    number_components = [
        component
        for component in app.get_config_file()["components"]
        if component["type"] == "number"
    ]
    precision_by_name = {
        component["props"]["label"]: component["props"].get("precision")
        for component in number_components
    }
    assert len(precision_by_name) == len(FEATURES)
    assert all(precision_by_name[name] is None for name in INTEGER_FEATURES)
    assert precision_by_name["temp_c"] == 2
    assert precision_by_name["rain_mm"] == 2

    service = load_prediction_service(root, "v0001")
    values = list(valid_values())
    values[0] = 8.5
    assert service.predict_values(*values) == {
        "status": "error",
        "error": "hour must be a whole number",
    }


def test_missing_inputs_are_reported(service) -> None:
    values = list(valid_values())
    values[2] = None
    result = service.predict_values(*values)
    assert result == {
        "status": "error",
        "error": "Missing required input(s): temp_c",
    }


@pytest.mark.parametrize(
    ("index", "value", "message"),
    [
        (0, 23, "hour must be between 5 and 22"),
        (1, 7, "weekday must be between 0 and 6"),
        (2, 60, "temp_c must be between -16.7 and 49.5"),
        (3, -0.1, "rain_mm must be between 0 and 5"),
        (4, 20, "capacity must be one of"),
        (5, 24, "bikes_now cannot exceed capacity"),
        (6, 2, "event_nearby must be between 0 and 1"),
        (7, 720, "minutes_since_restock must be between 0 and 719"),
    ],
)
def test_out_of_range_and_invalid_domain_values(service, index, value, message) -> None:
    values = list(valid_values())
    values[index] = value
    assert message in service.predict_values(*values)["error"]


def test_wrong_input_count_is_reported(service) -> None:
    result = service.predict_values(*valid_values()[:-1])
    assert result["status"] == "error"
    assert "Expected 8 inputs" in result["error"]


def test_missing_model_version_includes_available_versions(saved_registry) -> None:
    root, _ = saved_registry
    with pytest.raises(FileNotFoundError, match="v9999.*v0001"):
        load_prediction_service(root, "v9999")


def test_model_version_environment_is_used(saved_registry, monkeypatch) -> None:
    root, _ = saved_registry
    monkeypatch.setenv("MODEL_ROOT", str(root))
    monkeypatch.setenv("MODEL_VERSION", "v9999")
    with pytest.raises(FileNotFoundError, match="v9999"):
        build_app()


def test_serve_startup_uses_serving_environment_and_propagates_port(
    saved_registry, monkeypatch
) -> None:
    root, _ = saved_registry
    monkeypatch.setenv("MODEL_ROOT", str(root))
    monkeypatch.setenv("MODEL_VERSION", "v0001")
    monkeypatch.setenv("STATIONWATCH_HOST", "127.0.0.1")
    monkeypatch.setenv("STATIONWATCH_PORT", "8123")
    captured = {}

    class FakeApp:
        def launch(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("stationwatch.serve.build_app", lambda *args: FakeApp())
    assert main([]) == 0
    assert captured["server_name"] == "127.0.0.1"
    assert captured["server_port"] == 8123


def test_serve_missing_version_has_concise_error_and_nonzero_exit(
    saved_registry, monkeypatch, capsys
) -> None:
    root, _ = saved_registry
    monkeypatch.setenv("MODEL_ROOT", str(root))
    monkeypatch.setenv("MODEL_VERSION", "v9999")
    assert main([]) == 1
    captured = capsys.readouterr()
    assert "StationWatch startup error:" in captured.err
    assert "v9999" in captured.err
    assert "v0001" in captured.err
    assert "Traceback" not in captured.err


def test_serve_catches_integrity_errors_without_hiding_unexpected_errors(
    saved_registry, monkeypatch, capsys
) -> None:
    from stationwatch.registry import RegistryIntegrityError

    monkeypatch.setattr(
        "stationwatch.serve.build_app",
        lambda *args: (_ for _ in ()).throw(RegistryIntegrityError("bad digest")),
    )
    assert main([]) == 1
    assert "bad digest" in capsys.readouterr().err

    monkeypatch.setattr(
        "stationwatch.serve.build_app",
        lambda *args: (_ for _ in ()).throw(RuntimeError("programming bug")),
    )
    with pytest.raises(RuntimeError, match="programming bug"):
        main([])


def test_gradio_application_is_created_from_loaded_model(saved_registry) -> None:
    root, _ = saved_registry
    app = build_app(root, "v0001")
    assert isinstance(app, gr.Blocks)
    config = app.get_config_file()
    buttons = [
        component["props"].get("value")
        for component in config["components"]
        if component["type"] == "button"
    ]
    assert "Predict" in buttons
    assert "Clear" in buttons
    markdown = " ".join(
        component["props"].get("value", "")
        for component in config["components"]
        if component["type"] == "markdown"
    )
    assert "synthetic data" in markdown


def test_loaded_predictions_match_saved_model(saved_registry) -> None:
    root, saved_model = saved_registry
    loaded = load_prediction_service(root, "latest")
    frame = pd.DataFrame([valid_values()], columns=FEATURES)
    expected = saved_model.predict_proba(frame)[0, 1]
    result = loaded.predict_values(*valid_values())
    assert result["probability_runs_empty"] == pytest.approx(expected)


def test_prediction_service_is_independent_of_gradio() -> None:
    assert callable(PredictionService.predict_values)
