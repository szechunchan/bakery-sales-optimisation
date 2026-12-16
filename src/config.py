"""Project configuration and feature definitions."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_path: Path = Path("data/bakery.db")
    output_path: Path = Path("submission.csv")
    units_per_tray: int = 12
    validation_months: int = 1
    em_rounds: int = 2
    min_uncensored_rows: int = 100
    sigma_min: float = 0.05
    sigma_max: float = 3.0
    random_state: int = 42


NUMERIC_FEATURES = [
    "price_sgd",
    "unit_cost_sgd",
    "unit_margin",
    "margin_ratio",
    "public_holiday",
    "school_holiday",
    "promo",
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "day_of_year",
    "is_weekend",
    "day_sin",
    "day_cos",
    "month_sin",
    "month_cos",
]

CATEGORICAL_FEATURES = ["outlet_id", "item_id", "location_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
QUANTILES = (0.10, 0.50, 0.90)

HISTORICAL_REQUIRED_COLUMNS = [
    "date", "outlet_id", "outlet_name", "location_type", "item_id",
    "item_name", "price_sgd", "unit_cost_sgd", "public_holiday",
    "school_holiday", "promo", "trays_received", "units_sold", "keyed_in",
]

HOLDOUT_REQUIRED_COLUMNS = [
    "date", "outlet_id", "outlet_name", "location_type", "item_id",
    "item_name", "price_sgd", "unit_cost_sgd", "public_holiday",
    "school_holiday", "promo",
]

KEY_COLUMNS = ["date", "outlet_id", "item_id"]
NUMERIC_INPUT_COLUMNS = [
    "price_sgd", "unit_cost_sgd", "public_holiday", "school_holiday",
    "promo", "trays_received", "units_sold", "keyed_in",
]
