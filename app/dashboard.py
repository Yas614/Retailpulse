"""RetailPulse dashboard.

Reads only the small files in dashboard_data/ (built by src/build_dashboard_data.py).
It never touches the raw data and never imports from src/.

Run from the project root:   streamlit run app/dashboard.py
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="RetailPulse", page_icon="📈", layout="wide")   # first Streamlit call

DATA_DIR = Path(__file__).resolve().parent.parent / "dashboard_data"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SEGMENT_ORDER = ["Champions", "Loyal", "Potential Loyalists", "New", "At Risk", "Lost", "Needs Attention"]


# ---------- loading ----------
@st.cache_data
def load_csv(name, **kwargs):
    return pd.read_csv(DATA_DIR / name, **kwargs)


@st.cache_data
def load_meta():
    return json.loads((DATA_DIR / "meta.json").read_text())


def gbp(value):
    return f"£{value:,.0f}"


needed = ["daily_country.csv", "product_month.csv", "rfm_segments.csv",
          "model_scores.csv", "forecast_test.csv", "meta.json"]
missing = [f for f in needed if not (DATA_DIR / f).is_file()]
if missing:
    st.error(f"Missing files in dashboard_data/: {', '.join(missing)}. "
             "Run `python -m src.build_dashboard_data` from the project root first.")
    st.stop()

daily = load_csv("daily_country.csv", parse_dates=["date"])
products = load_csv("product_month.csv", dtype={"StockCode": str})
segments = load_csv("rfm_segments.csv")
scores = load_csv("model_scores.csv")
forecast = load_csv("forecast_test.csv", parse_dates=["date"])
meta = load_meta()

# ---------- sidebar filters ----------
st.sidebar.header("Filters")
data_min, data_max = daily["date"].min().date(), daily["date"].max().date()
picked = st.sidebar.date_input("Date range", value=(data_min, data_max), min_value=data_min, max_value=data_max)
if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
    st.info("Pick an end date to continue.")
    st.stop()
start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])

countries = st.sidebar.multiselect("Countries (leave empty for all)", sorted(daily["Country"].unique()))

view = daily[(daily["date"] >= start) & (daily["date"] <= end)]
if countries:
    view = view[view["Country"].isin(countries)]

st.title("RetailPulse")
st.caption("Retail sales and demand analysis of the UCI Online Retail II data "
           f"({meta['first_date']} to {meta['last_date']}).")

tab_overview, tab_products, tab_forecast = st.tabs(["Overview", "Products and customers", "Forecast"])

# ---------- tab 1: overview ----------
with tab_overview:
    if view.empty:
        st.warning("No sales for this selection.")
    else:
        gross = view["revenue"].sum()
        returns = view["returns_value"].sum()
        orders = view["orders"].sum()
        units = view["units"].sum()
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Gross sales", gbp(gross))
        k2.metric("Returns", gbp(returns))
        k3.metric("Net sales", gbp(gross - returns))
        k4.metric("Orders", f"{orders:,}")
        k5.metric("Average order value", gbp(gross / orders) if orders else "n/a")

        monthly = (
            view.assign(month=view["date"].dt.to_period("M").dt.to_timestamp())
            .groupby("month")
            .agg(gross=("revenue", "sum"), returns=("returns_value", "sum"))
            .reset_index()
        )
        monthly["net"] = monthly["gross"] - monthly["returns"]
        month_end = monthly["month"] + pd.offsets.MonthEnd(0)
        partial = (monthly["month"] < start) | (month_end > end)
        monthly["coverage"] = partial.map({True: "Partial month", False: "Full month"})

        base = alt.Chart(monthly).encode(x=alt.X("month:T", title="Month"), y=alt.Y("net:Q", title="Net sales (£)"))
        chart = base.mark_line(color="#4c78a8") + base.mark_point(filled=True, size=90).encode(
            color=alt.Color("coverage:N", title=None,
                            scale=alt.Scale(domain=["Full month", "Partial month"], range=["#4c78a8", "#e8872e"])),
            tooltip=[alt.Tooltip("month:T", title="Month", format="%b %Y"),
                     alt.Tooltip("net:Q", title="Net sales", format=",.0f"),
                     alt.Tooltip("coverage:N", title="Coverage")],
        )
        st.subheader("Monthly net sales")
        st.altair_chart(chart, width="stretch")
        if (monthly["coverage"] == "Partial month").any():
            st.caption("Orange points are months the selected range does not cover completely "
                       "(the data ends on " + meta["last_date"] + "), so they should not be compared with full months.")

        left, right = st.columns(2)
        with left:
            st.subheader("Average sales by weekday")
            by_day = view.groupby("date")["revenue"].sum().reset_index()
            by_day["weekday"] = by_day["date"].dt.day_name()
            wd = by_day.groupby("weekday")["revenue"].mean().reindex(WEEKDAYS).dropna().reset_index()
            wd_chart = alt.Chart(wd).mark_bar().encode(
                x=alt.X("weekday:N", sort=WEEKDAYS, title=None),
                y=alt.Y("revenue:Q", title="Average sales on trading days (£)"),
                tooltip=[alt.Tooltip("revenue:Q", format=",.0f")],
            )
            st.altair_chart(wd_chart, width="stretch")
        with right:
            st.subheader("Top countries by sales")
            by_country = view.groupby("Country")["revenue"].sum().sort_values(ascending=False)
            share = by_country / by_country.sum()
            top = pd.DataFrame({"Sales (£)": by_country.round(0).astype(int), "Share": (share * 100).round(1)}).head(10)
            st.dataframe(top, width="stretch")

# ---------- tab 2: products and customers ----------
with tab_products:
    st.subheader("Top products")
    c1, c2 = st.columns(2)
    metric = c1.radio("Rank by", ["Revenue", "Units"], horizontal=True)
    n_top = c2.slider("How many products", 5, 20, 10)
    start_month, end_month = start.strftime("%Y-%m"), end.strftime("%Y-%m")
    prod = products[(products["month"] >= start_month) & (products["month"] <= end_month)]
    st.caption("Product figures use whole months from the selected range and ignore the country filter.")
    col = "revenue" if metric == "Revenue" else "units"
    top = (prod.groupby(["StockCode", "description"])[["revenue", "units"]].sum()
           .reset_index().nlargest(n_top, col))
    top["label"] = top["description"]
    p_chart = alt.Chart(top).mark_bar().encode(
        y=alt.Y("label:N", sort="-x", title=None),
        x=alt.X(f"{col}:Q", title=metric if metric == "Units" else "Revenue (£)"),
        tooltip=["StockCode", "description", alt.Tooltip("revenue:Q", format=",.0f"), alt.Tooltip("units:Q", format=",")],
    )
    st.altair_chart(p_chart, width="stretch")

    st.subheader("Customer segments (RFM)")
    st.caption(f"{meta['rfm_customers']:,} known customers, scored on recency, frequency and net spend "
               f"as of {meta['last_date']}. Customers with no ID are not included.")
    seg_long = segments.melt(id_vars="Segment", value_vars=["CustomerShare", "NetSalesShare"],
                             var_name="Measure", value_name="Share")
    seg_long["Measure"] = seg_long["Measure"].map({"CustomerShare": "Share of customers", "NetSalesShare": "Share of net sales"})
    seg_chart = alt.Chart(seg_long).mark_bar().encode(
        y=alt.Y("Segment:N", sort=SEGMENT_ORDER, title=None),
        x=alt.X("Share:Q", axis=alt.Axis(format="%"), title=None),
        yOffset="Measure:N",
        color=alt.Color("Measure:N", title=None),
        tooltip=["Segment", "Measure", alt.Tooltip("Share:Q", format=".1%")],
    )
    st.altair_chart(seg_chart, width="stretch")
    table = segments.rename(columns={
        "MedianRecencyDays": "Median days since last order", "MedianOrders": "Median orders",
        "MedianMonetary": "Median net spend (£)", "NetSales": "Net sales (£)",
        "CustomerShare": "Customer share", "NetSalesShare": "Net sales share"})
    for c in ("Customer share", "Net sales share"):
        table[c] = (table[c] * 100).round(1).astype(str) + "%"
    st.dataframe(table.round(0), hide_index=True, width="stretch")

# ---------- tab 3: forecast ----------
with tab_forecast:
    st.subheader("Daily revenue forecast")
    st.caption(f"One-day-ahead forecasts for {meta['test_start']} to {meta['test_end']}. "
               "Every model only uses information available the day before.")
    ranked = scores.copy()
    is_baseline = ranked["model"].str.startswith("baseline")
    best_base = ranked[is_baseline].iloc[0]
    learned = ranked[~is_baseline]
    if not learned.empty:
        best_learned = learned.iloc[0]
        a, b = st.columns(2)
        a.metric("Best simple baseline", f"{best_base['WAPE_%']:.1f}% error", help=best_base["model"])
        b.metric("Best learned model", f"{best_learned['WAPE_%']:.1f}% error", help=best_learned["model"])
    st.caption("Error is WAPE: total absolute error as a share of total actual sales. With about 60 test days, "
               "gaps of one to three points are within noise, so a simple baseline that matches a learned model is a real result.")

    chosen = st.multiselect("Models to draw", [c for c in forecast.columns if c not in ("date", "Actual")],
                            default=[c for c in forecast.columns if c not in ("date", "Actual")][:2])
    long = forecast[["date", "Actual"] + chosen].melt("date", var_name="Series", value_name="Revenue").dropna()
    f_chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("date:T", title=None), y=alt.Y("Revenue:Q", title="Revenue (£)"),
        color=alt.Color("Series:N", title=None),
        strokeDash=alt.condition(alt.datum.Series == "Actual", alt.value([1, 0]), alt.value([5, 3])),
        tooltip=["date:T", "Series:N", alt.Tooltip("Revenue:Q", format=",.0f")],
    )
    st.altair_chart(f_chart, width="stretch")

    st.subheader("All models")
    shown = scores.rename(columns={"WAPE_%": "Daily error %", "Weekly_WAPE_%": "Weekly error %"})
    st.dataframe(shown.round(1), hide_index=True, width="stretch")
    with st.expander("How to read this"):
        st.markdown(
            "- **Daily error %** is how far off each day's forecast is, on average.\n"
            "- **Weekly error %** adds the daily forecasts up per week first, so daily noise partly cancels.\n"
            "- **Bias** above zero means the model under-forecasts on average.\n"
            "- Most of the remaining error comes from a few very large orders that no calendar or lag feature can predict.")

st.divider()
st.caption("Data: Chen, D. (2012). Online Retail II, UCI Machine Learning Repository, CC BY 4.0. "
           f"Dashboard data built {meta['built_at']}.")