"""Feature engineering shared by training, validation and inference."""

import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def create_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")

    result["day_of_week"] = result["date"].dt.dayofweek
    result["day_of_month"] = result["date"].dt.day
    result["month"] = result["date"].dt.month
    result["week_of_year"] = result["date"].dt.isocalendar().week.astype(float)
    result["day_of_year"] = result["date"].dt.dayofyear
    result["is_weekend"] = result["day_of_week"].isin([5, 6]).astype(int)

    result["day_sin"] = np.sin(2 * np.pi * result["day_of_week"] / 7)
    result["day_cos"] = np.cos(2 * np.pi * result["day_of_week"] / 7)
    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)

    result["unit_margin"] = result["price_sgd"] - result["unit_cost_sgd"]
    result["margin_ratio"] = (
        result["unit_margin"] / result["price_sgd"].replace(0, np.nan)
    )

    for column in ["public_holiday", "school_holiday", "promo"]:
        if column not in result.columns:
            result[column] = 0
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0)

    for column in NUMERIC_FEATURES:
        if column not in result.columns:
            result[column] = np.nan

    for column in CATEGORICAL_FEATURES:
        if column not in result.columns:
            result[column] = "UNKNOWN"
        result[column] = result[column].fillna("UNKNOWN").astype(str)

    return result


def model_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    engineered = create_features(frame)
    return engineered[FEATURE_COLUMNS]
