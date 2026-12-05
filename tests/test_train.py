"""Tests for baseline, estimator training, and validation metrics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from stationwatch.config import Config
from stationwatch.data import create_data_split
from stationwatch.train import (
    calculate_validation_metrics,
    positive_class_probabilities,
    threshold_predictions,
    train_model,
)


@pytest.fixture(scope="module")
def split():
    return create_data_split(Config())


def test_baseline_behavior(split) -> None:
    result = train_model(split, Config(), model_type="baseline")
    assert isinstance(result.estimator, DummyClassifier)
    assert result.estimator.class_prior_.argmax() == 0
    assert result.validation_metrics.f1 == 0


def test_logistic_regression_training(split) -> None:
    result = train_model(split, Config(model_type="logistic"))
    assert isinstance(result.estimator, Pipeline)
    assert isinstance(result.estimator.named_steps["classifier"], LogisticRegression)
    assert result.estimator.named_steps["classifier"].max_iter == 1000


def test_random_forest_training(split) -> None:
    result = train_model(split, Config(model_type="forest"))
    assert isinstance(result.estimator, RandomForestClassifier)
    assert result.estimator.n_estimators == 100
    assert result.estimator.max_depth == 10
    assert result.estimator.n_jobs == 1


@pytest.mark.parametrize("model_type", ["baseline", "logistic", "forest"])
def test_probability_outputs_are_valid(split, model_type) -> None:
    result = train_model(split, Config(), model_type=model_type)
    probabilities = positive_class_probabilities(result.estimator, split.X_validation)
    assert probabilities.shape == (1200,)
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_threshold_behavior() -> None:
    assert threshold_predictions([0.49, 0.5, 0.51], 0.5).tolist() == [0, 1, 1]


def test_metrics_and_confusion_matrix_consistency() -> None:
    labels = pd.Series([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.4, 0.9])
    metrics = calculate_validation_metrics(labels, probabilities, 0.5)
    assert metrics.confusion_matrix == ((1, 1), (1, 1))
    assert metrics.true_negatives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.true_positives == 1
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5
    assert metrics.average_precision == pytest.approx(5 / 6)
    assert metrics.roc_auc == 0.75


def test_models_outperform_baseline_on_f1(split) -> None:
    baseline = train_model(split, Config(), model_type="baseline")
    logistic = train_model(split, Config(), model_type="logistic")
    forest = train_model(split, Config(), model_type="forest")
    assert logistic.validation_metrics.f1 > baseline.validation_metrics.f1
    assert forest.validation_metrics.f1 > baseline.validation_metrics.f1


def test_repeated_configuration_has_identical_metrics(split) -> None:
    config = Config(model_type="forest")
    first = train_model(split, config, model_seed=17)
    second = train_model(split, config, model_seed=17)
    assert first.validation_metrics == second.validation_metrics


def test_fixed_split_provenance_is_reused_for_model_seeds(split) -> None:
    first = train_model(split, Config(), model_type="logistic", model_seed=1)
    second = train_model(split, Config(), model_type="logistic", model_seed=99)
    assert first.model_seed == 1
    assert second.model_seed == 99
    assert first.split_seed == second.split_seed == split.split_seed
    assert first.training_fingerprint == second.training_fingerprint


def test_configured_warning_threshold_is_used(split) -> None:
    result = train_model(split, Config(warning_threshold=0.25), model_type="logistic")
    assert result.validation_metrics.recall > 0
