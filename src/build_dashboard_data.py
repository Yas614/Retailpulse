#Turn the big cleaned CSV into the small files the dashboard reads.



import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data_loader import completed_purchases, daily_sales_table, load_cleaned
from src.forecasting import run_target, weekly_wape
from src.rfm import build_rfm, segment_summary

OUT_DIR = Path(__file__).resolve().parent.parent / "dashboard_data"

# Numbers from your README: (expected value, allowed difference). Edit them if the README changes.
# STRICT = True stops the build when one does not match. False only prints a warning.
README_CHECKS = {
    "gross purchases (GBP)": (9_838_000, 1_000),
    "return value (GBP)": (336_500, 1_000),
    "Champions customers": (780, 2),
}
STRICT = False

# Models drawn on the dashboard's forecast chart (names must match run_target's output).
FORECAST_MODELS = [
    "baseline: same weekday last week",
    "baseline: recent level x weekday factor",
    "LR: ratio target",
    "Holt-Winters: one-step (period 6)",
]


def build_daily_country(purchases, returns):
    """Revenue, orders and units per day and country, plus the value of returns."""
    gross = (
        purchases.assign(date=purchases["InvoiceDate"].dt.normalize())
        .groupby(["date", "Country"])
        .agg(revenue=("Revenue", "sum"), orders=("Invoice", "nunique"), units=("Quantity", "sum"))
    )
    ret = (
        returns.assign(date=returns["InvoiceDate"].dt.normalize(), returns_value=-returns["Revenue"])
        .groupby(["date", "Country"])
        .agg(returns_value=("returns_value", "sum"))
    )
    out = gross.join(ret, how="outer").fillna(0).reset_index()
    out["orders"] = out["orders"].astype(int)
    out["units"] = out["units"].astype(int)
    return out.sort_values(["date", "Country"])


def build_product_month(purchases):
    """Revenue and units per product per month, with one description per stock code."""
    p = purchases.assign(
        month=purchases["InvoiceDate"].dt.to_period("M").astype(str),
        StockCode=purchases["StockCode"].astype(str),
    )
    names = p.groupby("StockCode")["Description"].agg(lambda s: s.mode().iat[0])
    out = (
        p.groupby(["month", "StockCode"])
        .agg(revenue=("Revenue", "sum"), units=("Quantity", "sum"))
        .reset_index()
    )
    out["description"] = out["StockCode"].map(names)
    return out


def build_forecast_files(daily, calendar):
    """Run the Revenue forecasts and return (scores table, actual-vs-forecast table)."""
    table, preds, actual, _train_rows, _test_rows, _scale = run_target(daily, calendar, "Revenue")
    scores = table.copy()
    scores["Weekly_WAPE_%"] = pd.Series({n: weekly_wape(actual, p) for n, p in preds.items()})
    scores.index.name = "model"
    chosen = {"Actual": actual}
    for name in FORECAST_MODELS:
        if name in preds:
            chosen[name] = preds[name]
    forecast = pd.DataFrame(chosen).rename_axis("date").reset_index()
    return scores.reset_index(), forecast


def check(name, actual, expected, tolerance, failures):
    ok = abs(actual - expected) <= tolerance
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {actual:,.1f} (README says {expected:,}, +/- {tolerance:,})")
    if not ok:
        failures.append(name)


def main():
    OUT_DIR.mkdir(exist_ok=True)

    df = load_cleaned()
    purchases = completed_purchases(df)
    returns = df.loc[df["is_product"] & df["is_Cancelled"] & ~df["is_cancelled_pair"]]
    daily, calendar = daily_sales_table(purchases)
    rfm = build_rfm(df)

    daily_country = build_daily_country(purchases, returns)
    product_month = build_product_month(purchases)
    segments = segment_summary(rfm)
    scores, forecast = build_forecast_files(daily, calendar)

    # Hard checks: the dashboard files must agree with the analysis they came from.
    assert abs(daily_country["revenue"].sum() - purchases["Revenue"].sum()) < 1, "daily_country total != purchases total"
    assert abs(daily["Revenue"].sum() - purchases["Revenue"].sum()) < 1, "daily table total != purchases total"
    assert abs(product_month["revenue"].sum() - purchases["Revenue"].sum()) < 1, "product_month total != purchases total"

    # Soft checks against the numbers published in the README.
    print("Checks against the README:")
    failures = []
    champions = int(segments.loc[segments["Segment"] == "Champions", "Customers"].sum())
    check("gross purchases (GBP)", purchases["Revenue"].sum(), *README_CHECKS["gross purchases (GBP)"], failures)
    check("return value (GBP)", float(-returns["Revenue"].sum()), *README_CHECKS["return value (GBP)"], failures)
    check("Champions customers", champions, *README_CHECKS["Champions customers"], failures)
    if failures and STRICT:
        raise SystemExit(f"README checks failed: {failures}")
    if failures:
        print("  Some README checks failed. Fix the README or the code before you publish.")

    daily_country.to_csv(OUT_DIR / "daily_country.csv", index=False)
    product_month.to_csv(OUT_DIR / "product_month.csv", index=False)
    segments.to_csv(OUT_DIR / "rfm_segments.csv", index=False)
    scores.to_csv(OUT_DIR / "model_scores.csv", index=False)
    forecast.to_csv(OUT_DIR / "forecast_test.csv", index=False)

    meta = {
        "first_date": str(daily.index.min().date()),
        "last_date": str(daily.index.max().date()),
        "gross_purchases": round(float(purchases["Revenue"].sum()), 2),
        "returns_value": round(float(-returns["Revenue"].sum()), 2),
        "rfm_customers": int(len(rfm)),
        "test_start": str(forecast["date"].min().date()),
        "test_end": str(forecast["date"].max().date()),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    print("\nWrote:")
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.name:22s} {f.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()