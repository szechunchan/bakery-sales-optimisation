"""Time-ordered train/test split using the final observed calendar month."""

import pandas as pd


def split_last_month(
    data: pd.DataFrame,
    date_column: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(data[date_column], errors="coerce").dropna()
    if dates.empty:
        raise ValueError("Cannot split data without valid dates.")

    last_month_start = dates.max().to_period("M").to_timestamp()
    train = data.loc[data[date_column] < last_month_start].copy()
    test = data.loc[data[date_column] >= last_month_start].copy()

    if train.empty or test.empty:
        raise ValueError(
            "The final observed calendar month cannot be used as a test set; "
            "ensure the history spans at least two calendar months."
        )

    return train.reset_index(drop=True), test.reset_index(drop=True)
