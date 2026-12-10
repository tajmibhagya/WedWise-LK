"""Gold price history and a transparent trend extrapolation for the wedding date.

Data: data/raw/gold_xau_lkr_raw.csv, LKR per XAU (one troy ounce of pure gold).
Method: carry the latest price forward at the average daily growth of the whole history.
It is a trend calculation, not a machine learning model. Fifteen methods, including Ridge,
Extra Trees, Gradient Boosting, CatBoost, LightGBM and a voting ensemble, were compared in
notebooks/gold_model_selection.ipynb (code in gold_models.py). None of the learned models was
more accurate than this rule at 1, 3 or 6 months ahead, so it is the one used.
"""
from datetime import date

import numpy as np
import pandas as pd

from features import ROOT

DATA_FILE = ROOT / "data" / "raw" / "gold_xau_lkr_raw.csv"
GRAMS_PER_TROY_OUNCE = 31.1034768
GRAMS_PER_PAWN = 8
BACKTEST_FROM = "2023-01-01"   # earlier years are needed to estimate the first trend
BACKTEST_STEP_DAYS = 14
MAX_TESTED_DAYS = 730
ERROR_QUANTILE = 0.8


def load(path=DATA_FILE):
    """Daily 24K price per pawn (8 g), oldest first, one row per published date."""
    raw = pd.read_csv(path, parse_dates=["Date"])
    raw = raw[(raw.Currency == "XAU") & (raw["Exchange Rate"] > 0)]
    series = raw.drop_duplicates("Date").set_index("Date")["Exchange Rate"].sort_index()
    return series * GRAMS_PER_PAWN / GRAMS_PER_TROY_OUNCE


def _calendar(series):
    return series.resample("D").last().ffill()


def _trend(history, days):
    """Latest price grown at the average daily log change of the history."""
    daily = np.log(history.iloc[-1] / history.iloc[0]) / (len(history) - 1)
    return float(history.iloc[-1] * np.exp(daily * days))


def backtest(series, days):
    """Percentage errors of the trend and of 'price stays the same', `days` ahead.

    Each test uses only prices known on its starting date.
    """
    daily = _calendar(series)
    last_start = daily.index[-1] - pd.Timedelta(days=days)
    rows = []
    for start in pd.date_range(BACKTEST_FROM, last_start, freq=f"{BACKTEST_STEP_DAYS}D"):
        history = daily[:start]
        actual = daily[start + pd.Timedelta(days=days)]
        rows.append((abs(_trend(history, days) - actual) / actual,
                     abs(history.iloc[-1] - actual) / actual))
    return pd.DataFrame(rows, columns=["trend", "unchanged"])


def forecast(series, when: date):
    """Forecast 24K per pawn with an indicative historical-error band, not an interval."""
    last_date, latest = series.index[-1], float(series.iloc[-1])
    days = max((pd.Timestamp(when) - last_date).days, 0)
    price = _trend(_calendar(series), days) if days else latest
    error = (float(backtest(series, min(days, MAX_TESTED_DAYS)).trend.quantile(ERROR_QUANTILE))
             if days else 0.0)
    return {"price": price, "low": price * max(1 - error, 0), "high": price * (1 + error),
            "error": error, "days": days, "latest": latest, "latest_date": last_date.date(),
            "beyond_tested": days > MAX_TESTED_DAYS}
