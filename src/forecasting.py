"""One-step daily forecasts for completed product sales.

Lag features at day t use only values up to t-1. Holt-Winters in the score
table is also one-step: it is refit on history before each test day so it
sees yesterday's actual, the same information the lag models get.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing

TEST_START = pd.Timestamp("2011-10-01")
SEASONAL_PERIODS = 6  # this retailer has no Saturday trading in the sample
DEFAULT_MAKERS = {
    "LR": lambda: LinearRegression(),
    "RF": lambda: RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    ),
}


def build_frame(daily, calendar, target):
    """Lag and calendar features for one target. Closed days stay NaN in `calendar`."""
    y = daily[target]
    f = pd.DataFrame(index=daily.index)
    f["y"] = y

    for k in (1, 2, 7):
        f[f"o_lag_{k}"] = y.shift(k)
    f["o_mean7"] = y.shift(1).rolling(7).mean()
    f["o_std7"] = y.shift(1).rolling(7).std()
    f["o_dow"] = daily.index.dayofweek
    f["o_month"] = daily.index.month

    f["lag_1"] = y.shift(1)
    f["lag_2"] = y.shift(2)
    f["level6"] = y.shift(1).rolling(SEASONAL_PERIODS).mean()
    f["std6"] = y.shift(1).rolling(SEASONAL_PERIODS).std()
    f["same_wd"] = calendar[target].reindex(daily.index - pd.Timedelta(days=7)).to_numpy()
    f["same_wd"] = f["same_wd"].fillna(f["level6"])
    f["gap_days"] = daily.index.to_series().diff().dt.days.to_numpy()
    f["weekday"] = daily.index.dayofweek

    f["b_shift7"] = y.shift(7)
    f["b_ma7"] = f["o_mean7"]
    return f


def ready_index(frame):
    return frame.dropna().index


def split_index(index, test_start=TEST_START):
    test_start = pd.Timestamp(test_start)
    return index[index < test_start], index[index >= test_start]


def weekday_dummies(frame):
    return pd.get_dummies(frame["weekday"], prefix="wd").astype(int)


def numeric_calendar_columns():
    return ["o_lag_1", "o_lag_2", "o_lag_7", "o_mean7", "o_std7", "o_dow", "o_month"]


def lag_feature_matrix(frame):
    dummies = weekday_dummies(frame)
    return pd.concat(
        [frame[["lag_1", "lag_2", "same_wd", "level6", "std6", "gap_days"]], dummies],
        axis=1,
    )


def ratio_feature_matrix(frame):
    dummies = weekday_dummies(frame)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "lag1_r": frame["lag_1"] / frame["level6"],
                    "lag2_r": frame["lag_2"] / frame["level6"],
                    "same_wd_r": frame["same_wd"] / frame["level6"],
                    "cv6": frame["std6"] / frame["level6"],
                    "gap_days": frame["gap_days"],
                },
                index=frame.index,
            ),
            dummies,
        ],
        axis=1,
    )


def weekday_level_pred(frame, train_rows, pred_rows):
    ratio = frame["y"] / frame["level6"]
    factor = ratio.loc[train_rows].groupby(frame.loc[train_rows, "weekday"]).mean()
    return frame.loc[pred_rows, "level6"] * frame.loc[pred_rows, "weekday"].map(factor)


def seasonal_naive_scale(y, periods=SEASONAL_PERIODS):
    diffs = y.diff(periods).abs().dropna()
    if diffs.empty:
        return np.nan
    return float(diffs.mean())


def score(actual, pred, mase_scale):
    pred = pred.reindex(actual.index)
    err = actual - pred
    mae = float(err.abs().mean())
    total = float(actual.abs().sum())
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "WAPE_%": float(err.abs().sum() / total * 100) if total else np.nan,
        "Bias": float(err.mean()),
        "MASE": float(mae / mase_scale) if mase_scale and mase_scale > 0 else np.nan,
    }


def weekly_wape(actual, pred, rule="W-SAT", min_days=5):
    grouped = pd.DataFrame({"a": actual, "p": pred}).resample(rule)
    complete = grouped.size() >= min_days
    totals = grouped.sum().loc[complete]
    denom = totals["a"].abs().sum()
    if denom == 0:
        return np.nan
    return float((totals["a"] - totals["p"]).abs().sum() / denom * 100)


def fit_predict(make, X_train, y_train, X_test, index):
    model = make()
    model.fit(X_train, y_train)
    return pd.Series(model.predict(X_test), index=index)


def holt_winters_one_step(history, seasonal_periods=SEASONAL_PERIODS):
    """One-step forecast from a trading-day series treated as regular period-6 data."""
    values = np.asarray(history, dtype=float)
    if len(values) < seasonal_periods * 2:
        return np.nan
    try:
        fitted = ExponentialSmoothing(
            values,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        ).fit(optimized=True, remove_bias=True)
        return float(np.asarray(fitted.forecast(1))[0])
    except (ValueError, np.linalg.LinAlgError):
        return np.nan


def holt_winters_test_preds(y, train_rows, test_rows, seasonal_periods=SEASONAL_PERIODS):
    """Expanding one-step Holt-Winters: each test day uses all earlier actuals."""
    history = list(y.loc[train_rows].astype(float))
    preds = []
    for day in test_rows:
        preds.append(holt_winters_one_step(history, seasonal_periods=seasonal_periods))
        history.append(float(y.loc[day]))
    return pd.Series(preds, index=test_rows)


def run_target(
    daily,
    calendar,
    target,
    test_start=TEST_START,
    makers=None,
    include_holt_winters=True,
):
    makers = makers or DEFAULT_MAKERS
    frame = build_frame(daily, calendar, target)
    rows = ready_index(frame)
    train_rows, test_rows = split_index(rows, test_start)
    y = frame["y"]
    mase_scale = seasonal_naive_scale(y.loc[train_rows])
    preds = {}

    preds["baseline: shift(7) on trading days"] = frame.loc[test_rows, "b_shift7"]
    preds["baseline: 7-trading-day average"] = frame.loc[test_rows, "b_ma7"]
    preds["baseline: same weekday last week"] = frame.loc[test_rows, "same_wd"]
    preds["baseline: recent level (6 days)"] = frame.loc[test_rows, "level6"]
    preds["baseline: recent level x weekday factor"] = weekday_level_pred(
        frame, train_rows, test_rows
    )

    orig_cols = numeric_calendar_columns()
    lag_X = lag_feature_matrix(frame)
    ratio_X = ratio_feature_matrix(frame)
    ratio = y / frame["level6"]

    for name, make in makers.items():
        preds[f"{name}: numeric weekday and month"] = fit_predict(
            make,
            frame.loc[train_rows, orig_cols],
            y.loc[train_rows],
            frame.loc[test_rows, orig_cols],
            test_rows,
        )
        preds[f"{name}: lag features"] = fit_predict(
            make,
            lag_X.loc[train_rows],
            y.loc[train_rows],
            lag_X.loc[test_rows],
            test_rows,
        )
        ratio_pred = fit_predict(
            make,
            ratio_X.loc[train_rows],
            ratio.loc[train_rows],
            ratio_X.loc[test_rows],
            test_rows,
        )
        preds[f"{name}: ratio target"] = ratio_pred * frame.loc[test_rows, "level6"]

    if include_holt_winters:
        preds["Holt-Winters: one-step (period 6)"] = holt_winters_test_preds(
            y, train_rows, test_rows
        )

    actual = y.loc[test_rows]
    table = pd.DataFrame(
        {name: score(actual, pred, mase_scale) for name, pred in preds.items()}
    ).T.sort_values("WAPE_%")
    return table, preds, actual, train_rows, test_rows, mase_scale


def bootstrap_gain(actual, pred_new, pred_ref, n=5000, seed=0):
    d = ((actual - pred_ref).abs() - (actual - pred_new).abs()).to_numpy()
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(low), float(high), float((means > 0).mean())


def walk_forward(
    daily,
    calendar,
    target,
    test_start=TEST_START,
    seasonal_periods=SEASONAL_PERIODS,
):
    """Refit at every test origin. Features at t still use only t-1 information."""
    frame = build_frame(daily, calendar, target)
    rows = ready_index(frame)
    _, test_rows = split_index(rows, test_start)
    y = frame["y"]
    lag_X = lag_feature_matrix(frame)
    ratio_X = ratio_feature_matrix(frame)
    ratio = y / frame["level6"]
    names = [
        "baseline: same weekday last week",
        "baseline: recent level x weekday factor",
        "LR: ratio target",
        "Holt-Winters: one-step (period 6)",
    ]
    store = {name: [] for name in names}
    used = []
    history = list(y.loc[rows[rows < test_rows.min()]].astype(float))

    for day in test_rows:
        train = rows[rows < day]
        if len(train) < seasonal_periods * 4:
            history.append(float(y.loc[day]))
            continue
        used.append(day)
        store["baseline: same weekday last week"].append(frame.loc[day, "same_wd"])
        store["baseline: recent level x weekday factor"].append(
            weekday_level_pred(frame, train, pd.Index([day])).iloc[0]
        )
        lr_pred = fit_predict(
            LinearRegression,
            ratio_X.loc[train],
            ratio.loc[train],
            ratio_X.loc[[day]],
            pd.Index([day]),
        )
        store["LR: ratio target"].append(float(lr_pred.iloc[0] * frame.loc[day, "level6"]))
        store["Holt-Winters: one-step (period 6)"].append(
            holt_winters_one_step(history, seasonal_periods=seasonal_periods)
        )
        history.append(float(y.loc[day]))

    index = pd.Index(used)
    actual = y.loc[index]
    train_for_scale = rows[rows < test_start]
    mase_scale = seasonal_naive_scale(y.loc[train_for_scale], periods=seasonal_periods)
    preds = {name: pd.Series(values, index=index) for name, values in store.items()}
    table = pd.DataFrame(
        {name: score(actual, pred, mase_scale) for name, pred in preds.items()}
    ).T.sort_values("WAPE_%")
    return table, preds, actual, mase_scale
