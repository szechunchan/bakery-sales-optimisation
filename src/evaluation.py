"""Validation metrics that respect stockout-censored observations."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_predictions(test_data: pd.DataFrame, predicted_demand: np.ndarray) -> dict:
    """Evaluate point forecasts only where demand is fully observed.

    Sold-out rows provide only a lower bound on demand, so they are excluded
    from exact-demand MAE/RMSE/WAPE and evaluated separately for floor coverage.
    """
    frame = test_data.copy()
    frame["predicted_demand"] = np.asarray(predicted_demand, dtype=float)

    uncensored = frame.loc[~frame["sold_out"]]
    metrics = {"test_rows": int(len(frame)), "uncensored_rows": int(len(uncensored))}

    if not uncensored.empty:
        actual = uncensored["units_sold"].to_numpy(dtype=float)
        predicted = uncensored["predicted_demand"].to_numpy(dtype=float)
        metrics.update(
            {
                "mae": float(mean_absolute_error(actual, predicted)),
                "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
                "wape": float(np.abs(actual - predicted).sum() / max(actual.sum(), 1.0)),
                "bias": float(np.mean(predicted - actual)),
            }
        )

    censored = frame.loc[frame["sold_out"]]
    if not censored.empty:
        metrics["censored_floor_coverage"] = float(
            (censored["predicted_demand"] >= censored["units_available"]).mean()
        )

    return metrics
