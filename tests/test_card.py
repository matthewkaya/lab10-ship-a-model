"""Tests for deterministic registry-metadata model cards."""

import json

import pytest

from stationwatch.card import generate_model_card, generate_model_cards
from stationwatch.cli import main


@pytest.fixture
def registry(tmp_path):
    root = tmp_path / "registry"
    root.mkdir()
    baseline = {
        "accuracy": 0.7483,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "average_precision": 0.2517,
        "roc_auc": 0.5,
        "true_negatives": 898,
        "false_positives": 0,
        "false_negatives": 302,
        "true_positives": 0,
        "confusion_matrix": [[898, 0], [302, 0]],
    }
    validation = {
        "accuracy": 0.8375,
        "precision": 0.7238493723849372,
        "recall": 0.5728476821192053,
        "f1": 0.6395563770794824,
        "average_precision": 0.732633533518986,
        "roc_auc": 0.8835491673918495,
        "true_negatives": 832,
        "false_positives": 66,
        "false_negatives": 129,
        "true_positives": 173,
        "confusion_matrix": [[832, 66], [129, 173]],
    }
    common = {
        "created_at_utc": "2026-12-05T00:00:00+00:00",
        "training_fingerprint": "fingerprint-test-abc",
        "split_seed": 2026,
        "model_seed": 2026,
        "warning_threshold": 0.5,
        "baseline_validation_metrics": baseline,
        "validation_metrics": validation,
        "feature_names": [
            "hour",
            "weekday",
            "temp_c",
            "rain_mm",
            "capacity",
            "bikes_now",
            "event_nearby",
            "minutes_since_restock",
        ],
        "git_commit": "0123456789abcdef",
        "python_version": "3.12.16",
        "library_versions": {"scikit-learn": "1.9.1", "numpy": "2.5.5"},
        "artifact_sha256": "abc123",
    }
    records = {
        "v0001": {
            **common,
            "registry_version": "v0001",
            "model_type": "forest",
            "model_configuration": {
                "model_type": "forest",
                "forest_n_estimators": 100,
                "forest_max_depth": 10,
            },
            "source_experiment_run_id": "forest-run-id",
            "shipped_model": False,
        },
        "v0002": {
            **common,
            "registry_version": "v0002",
            "model_type": "logistic",
            "model_configuration": {
                "model_type": "logistic",
                "logistic_c": 1.0,
            },
            "source_experiment_run_id": "logistic-run-id",
            "test_metrics": {
                **validation,
                "accuracy": 0.8392,
                "precision": 0.7072,
                "recall": 0.6159,
                "f1": 0.6584,
                "average_precision": 0.7497,
                "roc_auc": 0.9035,
                "true_negatives": 821,
                "false_positives": 77,
                "false_negatives": 116,
                "true_positives": 186,
                "confusion_matrix": [[821, 77], [116, 186]],
            },
            "shipped_model": True,
        },
    }
    for version, metadata in records.items():
        version_dir = root / version
        version_dir.mkdir()
        (version_dir / "metadata.json").write_text(json.dumps(metadata))
        (version_dir / "model.joblib").write_bytes(b"placeholder")
    return root, records


@pytest.mark.parametrize("version", ["v0001", "v0002"])
def test_required_headings(registry, version) -> None:
    root, _ = registry
    content = generate_model_card(version, root).read_text()
    for heading in (
        "## Intended use",
        "## Model",
        "## Data",
        "## Results",
        "## Limits",
    ):
        assert heading in content


def test_card_content_comes_from_registry_metadata(registry) -> None:
    root, metadata = registry
    content = generate_model_card("v0001", root).read_text()
    assert "forest-run-id" in content
    assert "fingerprint-test-abc" in content
    assert "0123456789abcdef" in content
    assert "100" in content and "10" in content
    assert metadata["v0001"]["artifact_sha256"] in content


def test_baseline_comparison_and_actual_metrics(registry) -> None:
    root, _ = registry
    content = generate_model_card("v0001", root).read_text()
    assert "Majority baseline (validation)" in content
    assert "0.7483" in content
    assert "0.0000" in content
    assert "0.6396" in content
    assert "0.8835" in content


def test_validation_only_candidate_card(registry) -> None:
    root, _ = registry
    content = generate_model_card("v0001", root).read_text()
    assert "evaluated on validation data only" in content
    assert "not evaluated on held-out test rows" in content
    assert "Model (held-out test)" not in content


def test_shipped_card_includes_final_test_metrics(registry) -> None:
    root, _ = registry
    content = generate_model_card("v0002", root).read_text()
    assert "Shipped demonstration model" in content
    assert "Model (held-out test)" in content
    assert "evaluated on held-out test rows once" in content
    assert "0.6584" in content
    assert "0.7497" in content


def test_false_positive_and_false_negative_explanations(registry) -> None:
    root, _ = registry
    content = generate_model_card("v0002", root).read_text()
    assert "False positives are unnecessary stockout warnings" in content
    assert "False negatives are missed stockout risks" in content
    assert (
        "On validation, this model produced 129 false negatives and 66 false positives"
        in content
    )
    assert (
        "On held-out test data, it produced 116 false negatives and 77 false positives"
        in content
    )
    assert (
        "largest single observed error count was 129 missed stockout risks" in content
    )
    assert "Accuracy alone is misleading" in content


def test_validation_only_card_reports_its_actual_operational_error_counts(
    registry,
) -> None:
    root, _ = registry
    content = generate_model_card("v0001", root).read_text()
    assert (
        "On validation, this model produced 129 false negatives and 66 false positives"
        in content
    )
    assert "129 missed stockout risks" in content
    assert "held-out test data" not in content


def test_baseline_accuracy_explanation_uses_metadata(registry) -> None:
    root, records = registry
    metadata = records["v0001"]
    metadata["baseline_validation_metrics"]["accuracy"] = 0.5
    (root / "v0001" / "metadata.json").write_text(json.dumps(metadata))
    content = generate_model_card("v0001", root).read_text()
    assert "majority baseline reaches 0.5000 accuracy" in content


def test_synthetic_data_and_real_world_limits(registry) -> None:
    root, _ = registry
    content = generate_model_card("v0002", root).read_text()
    for phrase in (
        "6,000 synthetic station-hour records",
        "runs_empty",
        "stratification",
        "synthetic and does not establish real-world production performance",
        "unseen station conditions",
        "unusual events",
        "extreme weather",
        "distribution drift",
        "real-world validation",
        "not been independently calibrated",
        "not production-ready",
    ):
        assert phrase in content


def test_generation_is_deterministic_and_covers_all_versions(registry) -> None:
    root, _ = registry
    paths = generate_model_cards(root)
    first = {path.relative_to(root).as_posix(): path.read_bytes() for path in paths}
    generate_model_cards(root)
    assert first == {
        path.relative_to(root).as_posix(): path.read_bytes() for path in paths
    }
    assert set(first) == {"v0001/MODEL_CARD.md", "v0002/MODEL_CARD.md"}
    assert {path.parent.name for path in paths} == {"v0001", "v0002"}


def test_missing_and_invalid_metadata_errors(tmp_path, registry) -> None:
    root, _ = registry
    with pytest.raises(FileNotFoundError, match="unavailable"):
        generate_model_card("v0099", root)

    (root / "v0001" / "metadata.json").write_text("{bad json")
    with pytest.raises(ValueError, match="Invalid registry metadata"):
        generate_model_card("v0001", root)


def test_missing_metadata_fields_and_version_mismatch(registry) -> None:
    root, records = registry
    (root / "v0001" / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="missing fields"):
        generate_model_card("v0001", root)
    (root / "v0001" / "metadata.json").write_text(
        json.dumps({**records["v0001"], "registry_version": "v0002"})
    )
    with pytest.raises(ValueError, match="does not match"):
        generate_model_card("v0001", root)


def test_cards_cli_uses_metadata_only(registry, monkeypatch, capsys) -> None:
    root, _ = registry

    def no_model_work(*args, **kwargs):
        raise AssertionError("card generation must not train or evaluate a model")

    monkeypatch.setattr("stationwatch.cli.train_model", no_model_work)
    monkeypatch.setattr("stationwatch.cli.calculate_test_metrics", no_model_work)
    assert main(["cards", "--registry-dir", str(root)]) == 0
    output = capsys.readouterr().out
    assert "v0001/MODEL_CARD.md" in output
    assert "v0002/MODEL_CARD.md" in output
