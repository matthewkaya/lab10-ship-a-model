"""Tests for local versioned model storage and integrity checks."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.registry import (
    RegistryIntegrityError,
    list_versions,
    load_latest_model,
    load_model,
    read_metadata,
    save_model,
    verify_artifact,
)


@pytest.fixture
def fitted_model():
    features = pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0], "z": [0.0, 1.0, 1.0, 0.0]})
    labels = np.array([0, 0, 1, 1])
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=7))
    model.fit(features, labels)
    return model, features


def _metadata(run_id="run-a"):
    return {
        "model_type": "logistic",
        "model_configuration": {"logistic_c": 1.0},
        "source_experiment_run_id": run_id,
        "training_fingerprint": "abc123",
        "split_seed": 2026,
        "model_seed": 7,
        "warning_threshold": 0.5,
        "validation_metrics": {"f1": 0.8},
        "baseline_validation_metrics": {"f1": 0.2},
        "feature_names": ["x", "z"],
        "git_commit": "deadbeef",
        "library_versions": {"scikit-learn": "test"},
    }


def test_sequential_version_allocation(tmp_path, fitted_model) -> None:
    model, _ = fitted_model
    assert save_model(model, _metadata(), tmp_path) == "v0001"
    assert save_model(model, _metadata("run-b"), tmp_path) == "v0002"
    assert list_versions(tmp_path) == ["v0001", "v0002"]


def test_saving_two_distinct_versions(tmp_path, fitted_model) -> None:
    model, _ = fitted_model
    first = save_model(model, _metadata("one"), tmp_path)
    second = save_model(model, _metadata("two"), tmp_path)
    assert first != second
    assert read_metadata(first, tmp_path)["source_experiment_run_id"] == "one"
    assert read_metadata(second, tmp_path)["source_experiment_run_id"] == "two"


def test_existing_version_is_never_overwritten(tmp_path, fitted_model) -> None:
    model, _ = fitted_model
    save_model(model, _metadata(), tmp_path, version="v0001")
    before = read_metadata("v0001", tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        save_model(model, _metadata("replace"), tmp_path, version="v0001")
    assert read_metadata("v0001", tmp_path) == before


def test_load_by_version_and_latest(tmp_path, fitted_model) -> None:
    model, features = fitted_model
    first = save_model(model, _metadata(), tmp_path)
    second = save_model(model, _metadata("newer"), tmp_path)
    assert isinstance(load_model(first, tmp_path), type(model))
    assert isinstance(load_latest_model(tmp_path), type(model))
    assert read_metadata(second, tmp_path)["registry_version"] == second
    assert list_versions(tmp_path) == ["v0001", "v0002"]
    np.testing.assert_array_equal(
        load_latest_model(tmp_path).predict(features), model.predict(features)
    )


def test_metadata_completeness_and_checksum(tmp_path, fitted_model) -> None:
    model, _ = fitted_model
    version = save_model(model, _metadata(), tmp_path)
    metadata = read_metadata(version, tmp_path)
    assert {
        "registry_version",
        "model_type",
        "model_configuration",
        "source_experiment_run_id",
        "created_at_utc",
        "training_fingerprint",
        "split_seed",
        "model_seed",
        "warning_threshold",
        "validation_metrics",
        "baseline_validation_metrics",
        "feature_names",
        "git_commit",
        "library_versions",
        "artifact_sha256",
    } <= set(metadata)
    assert verify_artifact(version, tmp_path)


def test_corrupted_artifact_is_rejected_before_deserialization(
    tmp_path, fitted_model, monkeypatch
) -> None:
    model, _ = fitted_model
    version = save_model(model, _metadata(), tmp_path)
    artifact = tmp_path / version / "model.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    called = False

    def forbidden_load(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("joblib.load must not run for a bad checksum")

    monkeypatch.setattr("stationwatch.registry.joblib.load", forbidden_load)
    with pytest.raises(RegistryIntegrityError, match="checksum mismatch"):
        load_model(version, tmp_path)
    assert called is False


def test_missing_version_error_lists_available_versions(tmp_path, fitted_model) -> None:
    model, _ = fitted_model
    save_model(model, _metadata(), tmp_path)
    with pytest.raises(FileNotFoundError, match="v0001"):
        read_metadata("v0002", tmp_path)
    with pytest.raises(FileNotFoundError, match="v0001"):
        load_model("v0002", tmp_path)


@pytest.mark.parametrize("version", ["../v0001", "v0001/..", "v1", "registry"])
def test_invalid_version_names_are_rejected(tmp_path, version) -> None:
    with pytest.raises(ValueError, match="look like"):
        read_metadata(version, tmp_path)


def test_prediction_consistency_after_loading(tmp_path, fitted_model) -> None:
    model, features = fitted_model
    version = save_model(model, _metadata(), tmp_path)
    loaded = load_model(version, tmp_path)
    np.testing.assert_array_equal(model.predict(features), loaded.predict(features))
    np.testing.assert_allclose(
        model.predict_proba(features), loaded.predict_proba(features)
    )


def test_missing_latest_version_has_clear_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="No model versions"):
        load_latest_model(tmp_path)
