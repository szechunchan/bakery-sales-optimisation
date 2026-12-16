"""Profit-maximising tray-order optimisation under a lognormal demand model."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def expected_mismatch_lognormal(
    mu: np.ndarray,
    sigma: float,
    order_units: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return expected leftover and unmet units for log1p-demand ~ Normal."""
    mu = np.asarray(mu, dtype=float)
    order_units = np.asarray(order_units, dtype=float)
    threshold = np.log1p(order_units)
    alpha = (threshold - mu) / sigma

    probability_unmet = norm.sf(alpha)
    probability_leftover = norm.cdf(alpha)
    upper_demand_moment = (
        np.exp(mu + 0.5 * sigma**2)
        * norm.sf((threshold - mu - sigma**2) / sigma)
        - probability_unmet
    )
    expected_demand = np.exp(mu + 0.5 * sigma**2) - 1
    expected_unmet = upper_demand_moment - order_units * probability_unmet
    demand_below_order = expected_demand - upper_demand_moment
    expected_leftovers = order_units * probability_leftover - demand_below_order

    return np.maximum(expected_leftovers, 0), np.maximum(expected_unmet, 0)


def optimise_trays(
    frame: pd.DataFrame,
    mu: np.ndarray,
    sigma: float,
    units_per_tray: int = 12,
) -> pd.DataFrame:
    result = frame.copy().reset_index(drop=True)
    mu = np.asarray(mu, dtype=float)

    unit_cost = result["unit_cost_sgd"].to_numpy(dtype=float)
    unit_price = result["price_sgd"].to_numpy(dtype=float)
    overage_cost = np.maximum(unit_cost, 0)
    underage_cost = np.maximum(unit_price - unit_cost, 0)

    critical_ratio = np.clip(
        underage_cost / np.maximum(underage_cost + overage_cost, 1e-10),
        0.001,
        0.999,
    )
    target_demand = np.maximum(
        np.expm1(mu + sigma * norm.ppf(critical_ratio)), 0
    )
    max_trays_per_row = np.maximum(
        1, np.ceil(target_demand / units_per_tray).astype(int) + 2
    )

    candidate_trays = np.arange(1, int(max_trays_per_row.max()) + 1)
    candidate_units = candidate_trays * units_per_tray
    expected_leftovers, expected_unmet = expected_mismatch_lognormal(
        mu[:, None], sigma, candidate_units[None, :]
    )
    candidate_costs = (
        expected_leftovers * overage_cost[:, None]
        + expected_unmet * underage_cost[:, None]
    )
    candidate_costs[candidate_trays[None, :] > max_trays_per_row[:, None]] = np.inf

    best_indices = np.argmin(candidate_costs, axis=1)
    result["optimised_trays"] = candidate_trays[best_indices].astype(int)
    result["expected_demand"] = np.maximum(np.exp(mu + 0.5 * sigma**2) - 1, 0)
    result["optimised_order_units"] = result["optimised_trays"] * units_per_tray
    result["predicted_stockout_probability"] = norm.sf(
        (np.log1p(result["optimised_order_units"].to_numpy()) - mu) / sigma
    )
    return result
