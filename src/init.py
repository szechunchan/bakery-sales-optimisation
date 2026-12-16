"""Input initialisation: database connection and source-table loading."""

import sqlite3
from pathlib import Path
from typing import Tuple

import pandas as pd

from .config import Settings


def load_source_data(settings: Settings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load sales history and holdout rows from the configured SQLite DB."""
    database_path = Path(settings.database_path)
    if not database_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {database_path}")

    with sqlite3.connect(database_path) as connection:
        sales = pd.read_sql_query("SELECT * FROM sales", connection)
        holdout = pd.read_sql_query("SELECT * FROM holdout", connection)

    if sales.empty:
        raise ValueError("The sales table is empty.")
    if holdout.empty:
        raise ValueError("The holdout table is empty.")

    return sales, holdout
