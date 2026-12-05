"""Baseline and model training with validation-only evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.config import Config
from stationwatch.data import DataSplit

ModelType = Literal["baseline", "logistic", "forest"]
PRIMARY_SELECTION_METRIC = "f1"


@dataclass(frozen=True)
class ValidationMetrics:
    """Validation metrics at the configured positive-class threshold."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    average_precision: float
    roc_auc: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True)
class TrainingResult:
    """Fitted estimator with its configuration and validation provenance."""

    estimator: Any
    config: Config
    model_type: ModelType
    model_seed: int
    split_seed: int
    training_fingerprint: str
    training_duration_seconds: float
    evaluation_duration_seconds: float
    validation_metrics: ValidationMetrics


def threshold_predictions(
    probabilities: np.ndarray | list[float], threshold: float
) -> np.ndarray:
    """Convert positive-class probabilities to labels using an inclusive cutoff."""
    return (np.asarray(probabilities) >= threshold).astype(int)


def positive_class_probabilities(estimator: Any, features: pd.DataFrame) -> np.ndarray:
    """Return probabilities for label 1, independent of estimator class ordering."""
    probabilities = estimator.predict_proba(features)
    class_indices = np.flatnonzero(estimator.classes_ == 1)
    if len(class_indices) != 1:
        raise ValueError("Estimator must be fitted with positive class label 1")
    return probabilities[:, class_indices[0]]


def calculate_validation_metrics(
    labels: pd.Series, probabilities: np.ndarray, threshold: float
) -> ValidationMetrics:
    """Calculate classification and ranking metrics on validation rows only."""
    predictions = threshold_predictions(probabilities, threshold)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negatives, false_positives, false_negatives, true_positives = (
        int(value) for value in matrix.ravel()
    )
    return ValidationMetrics(
        accuracy=float(accuracy_score(labels, predictions)),
        precision=float(precision_score(labels, predictions, zero_division=0)),
        recall=float(recall_score(labels, predictions, zero_division=0)),
        f1=float(f1_score(labels, predictions, zero_division=0)),
        average_precision=float(average_precision_score(labels, probabilities)),
        roc_auc=float(roc_auc_score(labels, probabilities)),
        confusion_matrix=(
            (true_negatives, false_positives),
            (false_negatives, true_positives),
        ),
        true_positives=true_positives,
        true_negatives=true_negatives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )


def calculate_test_metrics(
    estimator: Any, split: DataSplit, threshold: float
) -> ValidationMetrics:
    """Evaluate held-out test rows once during explicit finalization only."""
    probabilities = positive_class_probabilities(estimator, split.X_test)
    return calculate_validation_metrics(split.y_test, probabilities, threshold)


def _make_estimator(model_type: ModelType, config: Config, model_seed: int) -> Any:
    if model_type == "baseline":
        return DummyClassifier(strategy="most_frequent")
    if model_type == "logistic":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=config.logistic_c, random_state=model_seed, max_iter=1000
                    ),
                ),
            ]
        )
    if model_type == "forest":
        return RandomForestClassifier(
            n_estimators=config.forest_n_estimators,
            max_depth=config.forest_max_depth,
            random_state=model_seed,
            n_jobs=1,
        )
    raise ValueError("model_type must be 'baseline', 'logistic', or 'forest'")


def train_model(
    split: DataSplit,
    config: Config,
    *,
    model_type: ModelType | None = None,
    model_seed: int | None = None,
) -> TrainingResult:
    """Fit one model on training rows and evaluate it on validation rows.

    Reuse the same ``split`` instance across models and model seeds. Its split
    seed stays fixed while ``model_seed`` controls estimator randomness.
    """
    selected_type = config.model_type if model_type is None else model_type
    selected_seed = config.seed if model_seed is None else model_seed
    if type(selected_seed) is not int or not 0 <= selected_seed <= 2**32 - 1:
        raise ValueError("model_seed must be an integer from 0 through 4294967295")
    estimator = _make_estimator(selected_type, config, selected_seed)
    training_started = perf_counter()
    estimator.fit(split.X_train, split.y_train)
    training_duration = perf_counter() - training_started
    evaluation_started = perf_counter()
    probabilities = positive_class_probabilities(estimator, split.X_validation)
    metrics = calculate_validation_metrics(
        split.y_validation, probabilities, config.warning_threshold
    )
    evaluation_duration = perf_counter() - evaluation_started
    return TrainingResult(
        estimator=estimator,
        config=config,
        model_type=selected_type,
        model_seed=selected_seed,
        split_seed=split.split_seed,
        training_fingerprint=split.training_fingerprint,
        training_duration_seconds=training_duration,
        evaluation_duration_seconds=evaluation_duration,
        validation_metrics=metrics,
    )
