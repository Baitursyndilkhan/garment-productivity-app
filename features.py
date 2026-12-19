"""Cleaning and feature engineering from the Week 3 notebook.

Kept in its own module so the saved models (which call `prepare`) can be
loaded by app.py as well as by train_and_save.py.
"""
import numpy as np
import pandas as pd

NUM_COLS = [
    "targeted_productivity", "smv", "wip", "over_time", "incentive", "idle_time",
    "idle_men", "no_of_style_change", "no_of_workers", "month", "incentive_per_worker",
]
CAT_COLS = ["department", "day", "quarter", "team"]
SKEWED = ["incentive", "incentive_per_worker", "wip", "idle_time"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw input rows -> the columns the models were trained on."""
    df = df.copy()
    df["department"] = df["department"].str.strip().replace({"sweing": "sewing"})
    df["wip"] = df["wip"].fillna(0)  # structurally missing in finishing -> 0
    df["incentive_per_worker"] = df["incentive"] / df["no_of_workers"]
    for col in SKEWED:
        df[col] = np.log1p(df[col])
    return df[NUM_COLS + CAT_COLS]
