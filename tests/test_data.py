"""Tests for dataset preparation and split reproducibility."""

import pandas as pd
import pytest

from stationwatch.config import Config
from stationwatch.data import (
    FEATURES,
    TARGET,
    create_data_split,
    fingerprint_training_rows,
)


@pytest.fixture(scope="module")
def split():
    return create_data_split(Config())


def test_dataset_shape_and_columns(split) -> None:
    assert len(split.X_train) + len(split.X_validation) + len(split.X_test) == 6000
    assert list(split.X_train.columns) == list(FEATURES)
    assert split.y_train.name == TARGET


def test_partition_sizes(split) -> None:
    assert (len(split.X_train), len(split.X_validation), len(split.X_test)) == (
        3600,
        1200,
        1200,
    )


def test_no_overlapping_indices(split) -> None:
    train = set(split.X_train.index)
    validation = set(split.X_validation.index)
    test = set(split.X_test.index)
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_complete_row_coverage(split) -> None:
    indices = (
        set(split.X_train.index)
        | set(split.X_validation.index)
        | set(split.X_test.index)
    )
    assert indices == set(range(6000))


def test_stratified_class_distributions(split) -> None:
    overall = pd.concat([split.y_train, split.y_validation, split.y_test])
    overall_rate = overall.mean()
    for labels in (split.y_train, split.y_validation, split.y_test):
        assert abs(labels.mean() - overall_rate) < 0.01


def test_target_excluded_from_features(split) -> None:
    for features in (split.X_train, split.X_validation, split.X_test):
        assert TARGET not in features.columns


def test_same_seed_produces_identical_partitions_and_fingerprint(split) -> None:
    repeated = create_data_split(Config(seed=2026))
    pd.testing.assert_frame_equal(split.X_train, repeated.X_train)
    pd.testing.assert_series_equal(split.y_train, repeated.y_train)
    pd.testing.assert_frame_equal(split.X_validation, repeated.X_validation)
    pd.testing.assert_series_equal(split.y_validation, repeated.y_validation)
    pd.testing.assert_frame_equal(split.X_test, repeated.X_test)
    pd.testing.assert_series_equal(split.y_test, repeated.y_test)
    assert split.training_fingerprint == repeated.training_fingerprint
    assert split.split_seed == repeated.split_seed == 2026


def test_different_seed_changes_training_fingerprint(split) -> None:
    other = create_data_split(Config(seed=7))
    assert split.training_fingerprint != other.training_fingerprint


def test_fingerprint_changes_when_training_data_changes(split) -> None:
    training_rows = pd.concat([split.X_train, split.y_train.rename(TARGET)], axis=1)
    modified = training_rows.copy()
    modified.iloc[0, 0] += 1
    assert fingerprint_training_rows(training_rows) != fingerprint_training_rows(
        modified
    )
