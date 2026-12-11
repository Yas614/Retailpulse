from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"


def load_cleaned(path=None):
    """Load the CSV written by src/clean.py."""
    path = Path(path) if path else PROCESSED_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/clean.py` first."
        )
    return pd.read_csv(path, parse_dates=["InvoiceDate"], dtype={"Invoice": str})


def completed_purchases(df, known_customers_only=False):
    """Product rows that are real sales: not fees, not cancelled, positive qty and price."""
    out = df.loc[
        df["is_product"]
        & ~df["is_Cancelled"]
        & ~df["is_cancelled_pair"]
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
    ].copy()
    if known_customers_only:
        out = out.loc[out["Customer ID"].notna()].copy()
    return out


def daily_sales_table(purchases):
    """Trading-day totals plus a calendar index with closed days as NaN (not zero)."""
    daily = (
        purchases.groupby(purchases["InvoiceDate"].dt.normalize())
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("Invoice", "nunique"),
            Units=("Quantity", "sum"),
        )
        .sort_index()
    )
    daily.index.name = "Date"
    calendar = daily.reindex(
        pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    )
    return daily, calendar
