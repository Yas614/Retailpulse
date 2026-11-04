from pathlib import Path

import pandas as pd

# Stock codes that are fees / services, not products (PADS is a real product, so it is not here).
NON_PRODUCT_CODES = ["POST", "D", "M", "BANK CHARGES", "DOT", "C2"]

BASE = Path(__file__).resolve().parent.parent
raw_path = BASE / "data" / "raw" / "online_retail_II.xlsx"
out_path = BASE / "data" / "processed" / "cleaned_data.csv"


def load_raw(path):
    return pd.read_excel(path, sheet_name="Year 2010-2011")


def drop_accounting_noise(df):
    """Drop the 'Adjust bad debt' entries (StockCode B): accounting write-offs, not sales."""
    before = len(df)
    df = df[df["StockCode"] != "B"]
    print(f"dropped accounting rows: {before - len(df)}")
    return df


def flag_non_products(df):
    df = df.copy()
    df["is_product"] = ~df["StockCode"].isin(NON_PRODUCT_CODES)
    print(f"non-product rows flagged: {(~df['is_product']).sum():,}")
    return df


def flag_cancellation(df):
    df = df.copy()
    df["is_Cancelled"] = df["Invoice"].astype(str).str.startswith("C")
    print(f"cancelled rows flagged: {df['is_Cancelled'].sum():,}")
    return df


def handle_missing_customer_id(df):
    df = df.copy()
    df["Customer ID"] = df["Customer ID"].astype("Int64")  # nullable int, keeps the missing IDs
    print(f"rows with no Customer ID: {df['Customer ID'].isna().sum():,}")
    return df


def drop_true_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    print(f"dropped true duplicates: {before - len(df):,}")
    return df


def flag_cancelled_pairs(df):
    """Mark purchases that were cancelled in full, plus the C-invoice row that cancels each one.

    For every cancellation we look backward in time for the nearest earlier purchase by the
    same customer, same product and same quantity. Both rows get is_cancelled_pair = True.
    Cancellations that match nothing (partial returns, rows with no Customer ID) stay unflagged.
    """
    df = df.copy()
    df["is_cancelled_pair"] = False

    base = df[df["is_product"] & df["Customer ID"].notna()]
    cancels = base[base["is_Cancelled"] & (base["Quantity"] < 0)]
    buys = base[~base["is_Cancelled"] & (base["Quantity"] > 0) & (base["Price"] > 0)]
    if cancels.empty or buys.empty:
        return df

    def key(frame, qty):
        return (
            frame["Customer ID"].astype("float64").astype(int).astype(str) + "|"
            + frame["StockCode"].astype(str) + "|"
            + qty.astype(int).astype(str)
        )

    left = pd.DataFrame({
        "InvoiceDate": cancels["InvoiceDate"],
        "match_key": key(cancels, -cancels["Quantity"]),
        "cancel_idx": cancels.index,
    }).sort_values("InvoiceDate")
    right = pd.DataFrame({
        "InvoiceDate": buys["InvoiceDate"],
        "match_key": key(buys, buys["Quantity"]),
        "buy_idx": buys.index,
    }).sort_values("InvoiceDate")

    matched = pd.merge_asof(left, right, on="InvoiceDate", by="match_key", direction="backward")
    matched = matched.dropna(subset=["buy_idx"]).drop_duplicates("buy_idx")

    df.loc[matched["cancel_idx"], "is_cancelled_pair"] = True
    df.loc[matched["buy_idx"].astype(int), "is_cancelled_pair"] = True
    print(f"cancelled pairs matched: {len(matched):,}")
    return df


def fill_missing_descriptions(df):
    df = df.copy()
    df["Description"] = df["Description"].fillna("No Description")
    return df


def add_derived_columns(df):
    df = df.copy()
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour
    df["date"] = df["InvoiceDate"].dt.date
    return df


def is_stock_adjustment(df):
    """Zero-price negative quantities: damaged / lost / written-off stock, not sales."""
    df = df.copy()
    df["is_stock_adjustment"] = (
        df["is_product"] & (df["Quantity"] < 0) & (df["Price"] == 0) & (df["Revenue"] == 0)
    )
    return df


def flag_free_items(df):
    """Zero-price positive quantities: stock given away (samples, replacements, promotions)."""
    df = df.copy()
    df["is_free_item"] = df["is_product"] & (df["Quantity"] > 0) & (df["Price"] == 0)
    return df


def clean_data(path):
    df = load_raw(path)
    print(f"raw shape: {df.shape}")

    df = drop_accounting_noise(df)
    df = flag_non_products(df)
    df = flag_cancellation(df)
    df = handle_missing_customer_id(df)
    df = drop_true_duplicates(df)
    df = flag_cancelled_pairs(df)
    df = fill_missing_descriptions(df)
    df = add_derived_columns(df)
    df = is_stock_adjustment(df)
    df = flag_free_items(df)

    print(f"cleaned shape: {df.shape}")
    print(f"is stock adjustment: {df['is_stock_adjustment'].sum():,}")
    print(f"is free item: {df['is_free_item'].sum():,}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"saved to {out_path}")
    return df


if __name__ == "__main__":
    clean_data(raw_path)