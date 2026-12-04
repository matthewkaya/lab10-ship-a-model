"""Invented station-hour records for Lakeshore Bike Share, for Lab 10.

Each row is one station in one hour. The label ``runs_empty`` is 1 if the
station ran out of bikes during the following hour.
"""

import numpy as np
import pandas as pd

FEATURES = [
    "hour",
    "weekday",
    "temp_c",
    "rain_mm",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
]
TARGET = "runs_empty"


def make_station_hours(n=6000, seed=0):
    """Return a DataFrame of n invented station-hours with a binary label."""
    rng = np.random.default_rng(seed)
    hour = rng.integers(5, 23, n)
    weekday = rng.integers(0, 7, n)
    temp_c = np.round(rng.normal(14, 9, n), 1)
    rain_mm = np.round(rng.exponential(0.6, n) * (rng.random(n) < 0.3), 1)
    capacity = rng.choice([15, 19, 23, 27, 35], n)
    fullness = np.clip(rng.beta(2.0, 2.2, n), 0.02, 1.0)
    bikes_now = np.maximum((capacity * fullness).round().astype(int), 0)
    event_nearby = (rng.random(n) < 0.08).astype(int)
    minutes_since_restock = rng.integers(0, 720, n)

    rush = np.isin(hour, [7, 8, 9, 16, 17, 18]) & (weekday < 5)
    score = (
        +2.3
        + 1.1 * rush
        + 1.6 * event_nearby
        - 0.7 * rain_mm.clip(0, 4) / 2
        + 0.03 * (temp_c - 14)
        + 0.004 * (minutes_since_restock - 360)
        - 0.55 * bikes_now
        + 0.03 * capacity
        + rng.normal(0, 0.9, n)
    )
    runs_empty = (1 / (1 + np.exp(-score)) > rng.random(n)).astype(int)

    return pd.DataFrame(
        {
            "hour": hour,
            "weekday": weekday,
            "temp_c": temp_c,
            "rain_mm": rain_mm,
            "capacity": capacity,
            "bikes_now": bikes_now,
            "event_nearby": event_nearby,
            "minutes_since_restock": minutes_since_restock,
            TARGET: runs_empty,
        }
    )
