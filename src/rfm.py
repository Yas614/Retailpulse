"""RFM customer segmentation, shared by the notebook and the dashboard build.

One definition lives here so the notebook, the README and the dashboard cannot drift apart.
"""

import numpy as np
import pandas as pd

SEGMENT_ORDER = [
    "Champions",
    "Loyal",
    "Potential Loyalists",
    "New",
    "At Risk",
    "Lost",
    "Needs Attention",
]


def build_rfm(df):
    """One row per known customer with Recency, Frequency, Monetary, scores 1-5 and a Segment.

    - Orders cancelled in full (is_cancelled_pair) are removed on both sides.
    - Recency and Frequency come from completed purchases.
    - Monetary is NET spend: purchases minus unmatched returns.
    - Customers whose purchases and returns cancel out are dropped.
    """
    known = df.loc[
        df["Customer ID"].notna() & df["is_product"] & ~df["is_cancelled_pair"]
    ].copy()
    purchases = known.loc[
        ~known["is_Cancelled"] & (known["Quantity"] > 0) & (known["Price"] > 0)
    ]
    net_spend = known.groupby("Customer ID")["Revenue"].sum()

    snapshot = purchases["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = purchases.groupby("Customer ID").agg(
        last_purchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Country=("Country", "first"),
    )
    rfm["Recency"] = (snapshot - rfm["last_purchase"].dt.normalize()).dt.days
    rfm["Monetary"] = net_spend.reindex(rfm.index)

    # 0.01 instead of 0: purchases and returns that cancel out leave floating-point residue.
    rfm = rfm.loc[rfm["Monetary"] > 0.01, ["Recency", "Frequency", "Monetary", "Country"]].copy()
    rfm.index = rfm.index.astype(int)
    rfm.index.name = "Customer ID"

    rfm["R_Score"] = pd.qcut(rfm["Recency"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.cut(
        rfm["Frequency"], bins=[0, 1, 2, 4, 9, np.inf], labels=[1, 2, 3, 4, 5]
    ).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"], q=5, labels=[1, 2, 3, 4, 5]).astype(int)

    R, F, M = rfm["R_Score"], rfm["F_Score"], rfm["M_Score"]
    rfm["Segment"] = np.select(
        [
            (R >= 4) & (F >= 4) & (M >= 4),       # Champions
            (F >= 4) & (R >= 3),                  # Loyal
            (R >= 3) & (F >= 3),                  # Potential Loyalists: recent, 3-4 orders
            (R >= 4) & (F == 1),                  # New
            (R <= 2) & ((F >= 3) | (M >= 4)),     # At Risk
            (R <= 2),                             # Lost
        ],
        ["Champions", "Loyal", "Potential Loyalists", "New", "At Risk", "Lost"],
        default="Needs Attention",
    )
    return rfm


def segment_summary(rfm):
    """One row per segment: size, typical R/F/M, net sales and shares. No customer-level data."""
    s = rfm.groupby("Segment").agg(
        Customers=("Recency", "size"),
        MedianRecencyDays=("Recency", "median"),
        MedianOrders=("Frequency", "median"),
        MedianMonetary=("Monetary", "median"),
        NetSales=("Monetary", "sum"),
    )
    s["CustomerShare"] = s["Customers"] / s["Customers"].sum()
    s["NetSalesShare"] = s["NetSales"] / s["NetSales"].sum()
    order = [seg for seg in SEGMENT_ORDER if seg in s.index]
    return s.reindex(order).reset_index()