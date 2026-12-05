"""Deterministic Markdown model cards rendered from registry metadata."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from stationwatch.registry import list_versions, read_metadata

_REQUIRED = {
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
    "python_version",
    "library_versions",
    "artifact_sha256",
}
_METRIC_COLUMNS = (
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "Positive-class F1"),
    ("average_precision", "Average precision"),
    ("roc_auc", "ROC-AUC"),
)


def _number(metrics: dict[str, Any], name: str) -> str:
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Model metadata is missing numeric metric {name!r}")
    return f"{value:.4f}"


def _metrics_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    headers = [label for _, label in _METRIC_COLUMNS] + ["TN", "FP", "FN", "TP"]
    lines = ["| Run | " + " | ".join(headers) + " |", "|---|" + "---:|" * len(headers)]
    for label, metrics in rows:
        values = [_number(metrics, name) for name, _ in _METRIC_COLUMNS]
        for key in (
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
        ):
            value = metrics.get(key)
            if type(value) is not int or value < 0:
                raise ValueError(f"Model metadata is missing valid count {key!r}")
            values.append(str(value))
        lines.append("| " + " | ".join([label, *values]) + " |")
    return "\n".join(lines)


def _validate_metadata(metadata: dict[str, Any], expected_version: str) -> None:
    missing = sorted(_REQUIRED - set(metadata))
    if missing:
        raise ValueError(f"Registry metadata is missing fields: {', '.join(missing)}")
    if metadata["registry_version"] != expected_version:
        raise ValueError(
            f"Registry metadata version {metadata['registry_version']!r} "
            f"does not match requested {expected_version!r}"
        )
    if not isinstance(metadata["model_configuration"], dict):
        raise ValueError("Registry model_configuration must be a JSON object")
    if not isinstance(metadata["feature_names"], list) or not metadata["feature_names"]:
        raise ValueError("Registry feature_names must be a non-empty ordered list")
    if not isinstance(metadata["validation_metrics"], dict):
        raise ValueError("Registry validation_metrics must be a JSON object")
    if not isinstance(metadata["baseline_validation_metrics"], dict):
        raise ValueError("Registry baseline_validation_metrics must be a JSON object")
    test_metrics = metadata.get("test_metrics")
    if test_metrics is not None and not isinstance(test_metrics, dict):
        raise ValueError("Registry test_metrics must be a JSON object when present")
    if metadata.get("shipped_model") is True and test_metrics is None:
        raise ValueError("A shipped model requires final test_metrics in metadata")


def render_model_card(metadata: dict[str, Any]) -> str:
    """Render a concise card from one validated registry metadata object."""
    version = metadata.get("registry_version")
    if not isinstance(version, str):
        raise ValueError("Registry metadata requires a registry_version")
    _validate_metadata(metadata, version)
    configuration = metadata["model_configuration"]
    model_type = metadata["model_type"]
    if model_type == "logistic":
        hyperparameters = {
            "C": configuration.get("logistic_c"),
            "max_iter": 1000,
            "estimator": "LogisticRegression",
        }
        preprocessing = (
            "StandardScaler followed by LogisticRegression in a fitted pipeline."
        )
    elif model_type == "forest":
        hyperparameters = {
            "n_estimators": configuration.get("forest_n_estimators"),
            "max_depth": configuration.get("forest_max_depth"),
            "n_jobs": 1,
        }
        preprocessing = (
            "No preprocessing; the fitted RandomForestClassifier uses input "
            "features directly."
        )
    else:
        raise ValueError(f"Unsupported registry model type: {model_type!r}")
    if any(
        value is None for key, value in hyperparameters.items() if key != "max_depth"
    ):
        raise ValueError("Registry model configuration is missing hyperparameters")

    baseline = metadata["baseline_validation_metrics"]
    validation = metadata["validation_metrics"]
    result_rows = [
        ("Majority baseline (validation)", baseline),
        ("Model (validation)", validation),
    ]
    test_metrics = metadata.get("test_metrics")
    if test_metrics is None:
        evaluation_note = (
            "**Evaluation scope:** This candidate was evaluated on validation "
            "data only; it was not evaluated on held-out test rows."
        )
    else:
        result_rows.append(("Model (held-out test)", test_metrics))
        evaluation_note = (
            "**Evaluation scope:** The selected model was evaluated on held-out "
            "test rows once."
        )
    shipped = metadata.get("shipped_model") is True
    title = f"# StationWatch Model Card — {version}"
    shipped_note = "\n\n**Shipped demonstration model.**" if shipped else ""
    features = ", ".join(f"`{name}`" for name in metadata["feature_names"])
    versions = ", ".join(
        f"{name} {value}"
        for name, value in sorted(metadata["library_versions"].items())
    )
    configuration_json = json.dumps(hyperparameters, sort_keys=True)
    results_table = _metrics_table(result_rows)
    intended_use = (
        "In the Lakeshore Bike Share scenario, this model estimates whether a "
        "station may run out of bikes within the next hour. It can support staff "
        "decisions about operational restocking. It is decision support, not an "
        "autonomous dispatch system."
    )
    data_description = (
        "The dataset contains 6,000 synthetic station-hour records generated by "
        "`bike_data.py`. Inputs, in model order: "
        f"{features}. The target is `runs_empty` (whether the station runs empty "
        "in the following hour). Labels are imbalanced: 4,491 negative records "
        "(74.85%) and 1,509 positive records (25.15%). Data was split with "
        "stratification into 3,600 training, 1,200 validation, and 1,200 test "
        "rows; only training rows were used to fit the model."
    )
    error_counts = [("validation", validation)]
    if test_metrics is not None:
        error_counts.append(("test", test_metrics))
    operational_counts = [
        (dataset, name, metrics[name])
        for dataset, metrics in error_counts
        for name in ("false_negatives", "false_positives")
    ]
    most_significant_dataset, most_significant_error, most_significant_count = max(
        operational_counts, key=lambda entry: entry[2]
    )
    validation_fp = validation["false_positives"]
    validation_fn = validation["false_negatives"]
    count_explanations = (
        f"On validation, this model produced {validation_fn} false negatives and "
        f"{validation_fp} false positives."
    )
    if test_metrics is not None:
        count_explanations += (
            f" On held-out test data, it produced "
            f"{test_metrics['false_negatives']} false negatives and "
            f"{test_metrics['false_positives']} false positives."
        )
    error_label = (
        "missed stockout risks (false negatives)"
        if most_significant_error == "false_negatives"
        else "unnecessary warnings (false positives)"
    )
    baseline_accuracy = _number(baseline, "accuracy")
    baseline_f1 = _number(baseline, "f1")
    error_explanation = (
        "False positives are unnecessary stockout warnings that may prompt "
        "avoidable restocking work. False negatives are missed stockout risks "
        "that may leave a station without bikes. "
        f"{count_explanations} The largest single observed error count was "
        f"{most_significant_count} {error_label} on {most_significant_dataset}. "
        f"Accuracy alone is misleading here: the majority baseline reaches "
        f"{baseline_accuracy} accuracy by predicting the negative class every "
        f"time, while its positive-class F1 is {baseline_f1}."
    )
    limits = (
        "The data is synthetic and does not establish real-world production "
        "performance. The model may perform poorly under unseen station "
        "conditions, unusual events, extreme weather, or distribution drift; it "
        "has not had real-world validation. Predicted probabilities have not "
        "been independently calibrated. False positives can waste staff time "
        "and trips, while false negatives can leave riders without bikes. This "
        "demonstration is not production-ready."
    )
    return f"""{title}{shipped_note}

## Intended use

{intended_use}

## Model

- Registry version: `{version}`
- Model type: `{model_type}`
- Hyperparameters: `{configuration_json}`
- Preprocessing: {preprocessing}
- Warning threshold: `{metadata["warning_threshold"]}`
- Split seed / model seed: `{metadata["split_seed"]}` / `{metadata["model_seed"]}`
- Training fingerprint: `{metadata["training_fingerprint"]}`
- Source experiment run: `{metadata["source_experiment_run_id"]}`
- Git commit: `{metadata["git_commit"]}`
- Libraries: {versions}
- Artifact SHA-256: `{metadata["artifact_sha256"]}`

## Data

{data_description}

## Results

{evaluation_note}

{results_table}

{error_explanation}

## Limits

{limits}
"""


def generate_model_card(version: str, registry_dir: str | Path = "registry") -> Path:
    """Generate or deterministically regenerate one card from saved metadata."""
    metadata = read_metadata(version, registry_dir)
    _validate_metadata(metadata, version)
    content = render_model_card(metadata)
    destination = Path(registry_dir).expanduser() / version / "MODEL_CARD.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=".MODEL_CARD.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temp_path = Path(temporary.name)
        temporary.write(content)
    try:
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)
    return destination


def generate_model_cards(registry_dir: str | Path = "registry") -> list[Path]:
    """Regenerate cards for all complete registry versions without model loading."""
    versions = list_versions(registry_dir)
    if not versions:
        raise FileNotFoundError(f"No complete model versions found in {registry_dir}")
    return [generate_model_card(version, registry_dir) for version in versions]
