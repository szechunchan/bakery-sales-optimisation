# Bakery Demand Forecasting Pipeline

A modular, reproducible pipeline that reads the `sales` and `holdout` tables from SQLite, cleans historical records, performs a chronological last-calendar-month validation split, fits a censored global demand model, optimises tray quantities for expected profit, and writes `submission.csv`.

## Repository layout

```text
bakery-demand-forecast/
├── data/
│   └── bakery.db                 # place the source SQLite database here
├── src/
│   ├── __init__.py
│   ├── config.py                 # settings, schema and feature definitions
│   ├── init.py                   # SQLite loading
│   ├── data.py                   # type coercion and business-rule cleaning
│   ├── features.py               # shared feature engineering
│   ├── splitting.py              # final observed calendar month as test set
│   ├── model.py                  # gradient boosting + censored Tobit-style EM
│   ├── optimizer.py              # expected mismatch-cost / tray optimisation
│   └── main.py                   # orchestration and submission generation
├── run.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Put `bakery.db` under `data/`. The database must contain `sales` and `holdout` tables with the columns described in the original assessment dataset.

## Run

```bash
python run.py
```

Optional paths and model iterations:

```bash
python run.py --db data/bakery.db --output submission.csv --em-rounds 2
```

## Data-cleaning rules

The historical cleaning stage:

1. Parses dates and numeric fields and trims identifier/name whitespace.
2. Removes rows missing the date, outlet, item, trays received or units sold needed for training.
3. Removes negative tray/sales quantities.
4. Identifies an outlet-day as closed when the total trays received across all items is zero, then excludes every row for that outlet-day.
5. Removes impossible inventory observations where `units_sold > trays_received * 12`.
6. Marks sold-out observations as censored at the delivered inventory level. These rows are retained because the true demand may have exceeded observed sales.

No exploratory audit tables, notebook display calls, or print-based diagnostics are included. The pipeline uses logging only for its run-level output.

## Modelling and validation

- Validation is chronological: all dates in the final observed calendar month form the test set; earlier dates form training data.
- The model is a global gradient-boosting regressor with shared calendar, price/margin, outlet and item features.
- Sold-out observations are treated as right-censored demand. A Tobit-style likelihood estimates residual scale and promotion uplift, while an EM-style step imputes conditional expected log-demand for censored rows.
- After the validation fit, the model is refitted on all cleaned history before predicting the holdout period.
- Tray quantities are selected by minimising expected overage plus underage cost. Overage cost is unit cost because leftovers are discarded; underage cost is the lost contribution margin (`price - unit_cost`). Orders are in whole trays, with a minimum of one tray.

