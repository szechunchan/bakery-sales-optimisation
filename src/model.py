"""Censored global demand model (gradient boosting + Tobit-style EM)."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
)


def build_model() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    regressor = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=20,
        loss="squared_error",
        random_state=42,
    )
    return Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", regressor)]
    )


def _fit_tobit_parameters(
    base_predictions: np.ndarray,
    data: pd.DataFrame,
    sigma_min: float,
    sigma_max: float,
) -> tuple[float, float, float]:
    observed = data["log_demand_observed"].to_numpy(dtype=float)
    floor = data["log_demand_floor"].to_numpy(dtype=float)
    censored = data["sold_out"].to_numpy(dtype=bool)
    promo = data["promo"].to_numpy(dtype=float)

    def negative_log_likelihood(params: np.ndarray) -> float:
        beta_promo = params[0]
        sigma = np.exp(params[1])
        mu = base_predictions + beta_promo * promo

        residual = observed[~censored] - mu[~censored]
        uncensored_ll = (
            -np.log(sigma)
            - 0.5 * np.log(2 * np.pi)
            - 0.5 * (residual / sigma) ** 2
        )
        alpha = (floor[censored] - mu[censored]) / sigma
        censored_ll = log_ndtr(-alpha)
        return -float(uncensored_ll.sum() + censored_ll.sum())

    result = minimize(
        negative_log_likelihood,
        x0=np.array([0.0, np.log(0.5)]),
        method="L-BFGS-B",
        bounds=[(-5.0, 5.0), (np.log(sigma_min), np.log(sigma_max))],
    )
    if not result.success:
        raise RuntimeError(f"Tobit parameter optimisation failed: {result.message}")

    return float(result.x[0]), float(np.exp(result.x[1])), float(-result.fun)


def _conditional_log_demand_mean(
    base_predictions: np.ndarray,
    data: pd.DataFrame,
    beta_promo: float,
    sigma: float,
) -> np.ndarray:
    promo = data["promo"].to_numpy(dtype=float)
    floor = data["log_demand_floor"].to_numpy(dtype=float)
    mu = base_predictions + beta_promo * promo
    alpha = (floor - mu) / sigma
    log_pdf = -0.5 * alpha**2 - 0.5 * np.log(2 * np.pi)
    log_survival = log_ndtr(-alpha)
    mills_ratio = np.exp(np.clip(log_pdf - log_survival, -50, 50))
    return mu + sigma * mills_ratio


def fit_censored_global_model(
    training_data: pd.DataFrame,
    em_rounds: int = 2,
    min_uncensored_rows: int = 100,
    sigma_min: float = 0.05,
    sigma_max: float = 3.0,
) -> dict:
    data = training_data.copy().reset_index(drop=True)
    X = data[FEATURE_COLUMNS]
    uncensored = ~data["sold_out"].to_numpy(dtype=bool)

    if int(uncensored.sum()) < min_uncensored_rows:
        raise ValueError("Insufficient uncensored observations for model fitting.")

    model = build_model()
    model.fit(X.loc[uncensored], data.loc[uncensored, "log_demand_observed"])

    beta_promo, sigma = 0.0, 0.5
    training_history = []

    for round_number in range(em_rounds):
        base_predictions = model.predict(X)
        beta_promo, sigma, log_likelihood = _fit_tobit_parameters(
            base_predictions, data, sigma_min, sigma_max
        )

        completed_target = data["log_demand_observed"].to_numpy(dtype=float).copy()
        censored = data["sold_out"].to_numpy(dtype=bool)
        if censored.any():
            completed_target[censored] = _conditional_log_demand_mean(
                base_predictions[censored],
                data.loc[censored],
                beta_promo,
                sigma,
            )

        adjusted_target = completed_target - beta_promo * data["promo"].to_numpy(dtype=float)
        model = build_model()
        model.fit(X, adjusted_target)
        training_history.append(
            {
                "round": round_number + 1,
                "beta_promo": beta_promo,
                "sigma": sigma,
                "log_likelihood": log_likelihood,
            }
        )

    final_predictions = model.predict(X)
    beta_promo, sigma, final_log_likelihood = _fit_tobit_parameters(
        final_predictions, data, sigma_min, sigma_max
    )

    return {
        "model": model,
        "beta_promo": beta_promo,
        "sigma": sigma,
        "history": pd.DataFrame(training_history),
        "final_log_likelihood": final_log_likelihood,
    }
