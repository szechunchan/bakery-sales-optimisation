"""Schema handling and deterministic historical-data cleaning."""

import numpy as np
import pandas as pd

from .config import (
    HISTORICAL_REQUIRED_COLUMNS,
    HOLDOUT_REQUIRED_COLUMNS,
    KEY_COLUMNS,
    NUMERIC_INPUT_COLUMNS,
)


def _validate_columns(frame: pd.DataFrame, required: list[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _coerce_common_types(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    for column in NUMERIC_INPUT_COLUMNS:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    for column in ["outlet_name", "item_name", "location_type"]:
        if column in result.columns:
            result[column] = result[column].astype("string").str.strip()

    for column in ["outlet_id", "item_id"]:
        if column in result.columns:
            result[column] = result[column].astype("string").str.strip()

    return result


def clean_historical_data(
    raw: pd.DataFrame,
    units_per_tray: int = 12,
) -> pd.DataFrame:
    """Clean history and exclude closed outlet-days and impossible inventory rows.

    An outlet-day is treated as closed when the sum of trays received across
    all items is zero. A row is impossible when recorded sales exceed that
    row's delivered inventory. These are the two business-rule exclusions
    used in the source analysis.
    """
    _validate_columns(raw, HISTORICAL_REQUIRED_COLUMNS, "sales")
    data = _coerce_common_types(raw)

    data = data.dropna(
        subset=["date", "outlet_id", "item_id", "trays_received", "units_sold"]
    ).copy()

    data = data.loc[
        (data["trays_received"] >= 0)
        & (data["units_sold"] >= 0)
    ].copy()

    data["units_available"] = data["trays_received"] * units_per_tray

    # A closure is an outlet-date where no item received any stock.
    outlet_day_stock = (
        data.groupby(["date", "outlet_id"], as_index=False)["trays_received"]
        .sum()
        .rename(columns={"trays_received": "outlet_day_total_trays"})
    )
    data = data.merge(
        outlet_day_stock,
        on=["date", "outlet_id"],
        how="left",
        validate="many_to_one",
    )
    data = data.loc[data["outlet_day_total_trays"] > 0].copy()

    # Remove manual-entry / other records where sales exceed delivered stock.
    data = data.loc[data["units_sold"] <= data["units_available"]].copy()

    data["sold_out"] = data["units_sold"] >= data["units_available"]
    data["log_demand_observed"] = np.log1p(data["units_sold"])
    data["log_demand_floor"] = np.log1p(data["units_available"])
    data["leftover_units"] = data["units_available"] - data["units_sold"]

    return data.drop(columns=["outlet_day_total_trays"]).reset_index(drop=True)


def prepare_holdout_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and type the future rows without applying historical filters."""
    _validate_columns(raw, HOLDOUT_REQUIRED_COLUMNS, "holdout")
    holdout = _coerce_common_types(raw)
    holdout = holdout.dropna(subset=KEY_COLUMNS).copy()

    if holdout[KEY_COLUMNS].duplicated().any():
        raise ValueError("Holdout contains duplicate date/outlet/item keys.")
    if holdout[["price_sgd", "unit_cost_sgd"]].isna().any().any():
        raise ValueError("Holdout price_sgd and unit_cost_sgd are required.")
    if (holdout["price_sgd"] <= 0).any() or (holdout["unit_cost_sgd"] < 0).any():
        raise ValueError("Holdout prices must be positive and unit costs non-negative.")

    return holdout.reset_index(drop=True)
