"""End-to-end training, validation and holdout inference entry point."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import Settings
from .data import clean_historical_data, prepare_holdout_data
from .features import create_features
from .evaluation import evaluate_predictions
from .init import load_source_data
from .model import fit_censored_global_model
from .optimizer import optimise_trays
from .splitting import split_last_month

LOGGER = logging.getLogger(__name__)


def run_pipeline(settings: Settings) -> Path:
    raw_sales, raw_holdout = load_source_data(settings)
    historical = clean_historical_data(raw_sales, settings.units_per_tray)
    holdout = prepare_holdout_data(raw_holdout)

    # Chronological validation: the final observed calendar month is held out.
    train_data, test_data = split_last_month(historical)
    train_features = create_features(train_data)
    test_features = create_features(test_data)

    validation_fit = fit_censored_global_model(
        train_features,
        em_rounds=settings.em_rounds,
        min_uncensored_rows=settings.min_uncensored_rows,
        sigma_min=settings.sigma_min,
        sigma_max=settings.sigma_max,
    )

    # Validation predictions are intentionally retained in-memory; the split
    # ensures evaluation can be added without leaking the final month.
    test_base = validation_fit["model"].predict(test_features)
    test_mu = (
        test_base
        + validation_fit["beta_promo"]
        * test_features["promo"].to_numpy(dtype=float)
    )
    test_predictions = np.maximum(
        np.exp(test_mu + 0.5 * validation_fit["sigma"] ** 2) - 1, 0
    )
    validation_metrics = evaluate_predictions(test_features, test_predictions)
    LOGGER.info("Chronological validation metrics: %s", validation_metrics)

    # Refit on all cleaned historical data before generating the future output.
    full_features = create_features(historical)
    final_fit = fit_censored_global_model(
        full_features,
        em_rounds=settings.em_rounds,
        min_uncensored_rows=settings.min_uncensored_rows,
        sigma_min=settings.sigma_min,
        sigma_max=settings.sigma_max,
    )

    holdout_features = create_features(holdout)
    holdout_base = final_fit["model"].predict(holdout_features)
    holdout_mu = (
        holdout_base
        + final_fit["beta_promo"]
        * holdout_features["promo"].to_numpy(dtype=float)
    )

    forecast = optimise_trays(
        holdout_features,
        holdout_mu,
        final_fit["sigma"],
        units_per_tray=settings.units_per_tray,
    )

    submission = forecast[
        ["date", "outlet_id", "item_id", "expected_demand", "optimised_trays"]
    ].rename(
        columns={
            "expected_demand": "predicted_demand",
            "optimised_trays": "trays",
        }
    )
    submission = submission.sort_values(
        ["date", "outlet_id", "item_id"]
    ).reset_index(drop=True)

    if submission[["predicted_demand", "trays"]].isna().any().any():
        raise ValueError("Submission contains missing predictions or tray quantities.")
    if (submission["trays"] < 1).any():
        raise ValueError("Submission contains an order quantity below one tray.")

    output_path = Path(settings.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    LOGGER.info("Submission written to %s", output_path)
    return output_path


def parse_args() -> Settings:
    parser = argparse.ArgumentParser(description="Train bakery demand model and create submission.csv")
    parser.add_argument("--db", type=Path, default=Path("data/bakery.db"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--em-rounds", type=int, default=2)
    args = parser.parse_args()
    return Settings(
        database_path=args.db,
        output_path=args.output,
        em_rounds=args.em_rounds,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
