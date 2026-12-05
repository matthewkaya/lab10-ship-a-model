"""Dataset preparation, reproducible splits, and training fingerprints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import make_station_hours
from stationwatch.config import Config

FEATURES = (
    "hour",
    "weekday",
    "temp_c",
    "rain_mm",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
)
TARGET = "runs_empty"


@dataclass(frozen=True)
class DataSplit:
    """One fixed data split reusable by every model in an experiment sweep."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_validation: pd.DataFrame
    y_validation: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    split_seed: int
    training_fingerprint: str


def fingerprint_training_rows(training_rows: pd.DataFrame) -> str:
    """Hash ordered training data, including its index, columns, labels, and dtypes."""
    metadata = {
        "columns": list(training_rows.columns),
        "dtypes": [str(dtype) for dtype in training_rows.dtypes],
        "index": [int(index) for index in training_rows.index],
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(metadata, separators=(",", ":")).encode("utf-8"))
    digest.update(
        pd.util.hash_pandas_object(training_rows, index=True).values.tobytes()
    )
    return digest.hexdigest()


def create_data_split(config: Config) -> DataSplit:
    """Create the default dataset and a stratified 60/20/20 split once.

    ``config.seed`` is the fixed split seed. Later model-seed comparisons should
    reuse this returned object and record their model seed separately.
    """
    data = make_station_hours()
    expected_columns = [*FEATURES, TARGET]
    if list(data.columns) != expected_columns:
        raise ValueError(f"Dataset columns must be {expected_columns}")

    indices = data.index.to_numpy()
    train_indices, remainder_indices = train_test_split(
        indices,
        test_size=0.4,
        random_state=config.seed,
        stratify=data[TARGET],
    )
    validation_indices, test_indices = train_test_split(
        remainder_indices,
        test_size=0.5,
        random_state=config.seed,
        stratify=data.loc[remainder_indices, TARGET],
    )

    def partition(rows: pd.Index | list[int]) -> tuple[pd.DataFrame, pd.Series]:
        subset = data.loc[rows]
        return subset.loc[:, list(FEATURES)].copy(), subset[TARGET].copy()

    X_train, y_train = partition(train_indices)
    X_validation, y_validation = partition(validation_indices)
    X_test, y_test = partition(test_indices)
    training_rows = pd.concat([X_train, y_train.rename(TARGET)], axis=1)
    return DataSplit(
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        X_test=X_test,
        y_test=y_test,
        split_seed=config.seed,
        training_fingerprint=fingerprint_training_rows(training_rows),
    )
