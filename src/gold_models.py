"""Candidate gold price forecasters and one honest way to compare them.

Every candidate answers the same question: knowing the price history up to a date, what will
the price be `days` later? A rolling-origin backtest asks it again and again over the past, using
only what was known on each starting date. The score is the absolute percentage error.

Candidates
  baselines     "Unchanged" and the average growth of the whole history
  trend rules   average growth over the last 90, 180 or 365 days, and a damped version
  learned       direct models fitted on lagged returns: Ridge, Extra Trees, Gradient Boosting,
                CatBoost, LightGBM, and an equal-weight voting ensemble of the last three
  blended       a learned model averaged with the average-growth rule (shrinkage)

Run the comparison with the notebook notebooks/gold_model_selection.ipynb.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

SEED = 42
LAGS = (5, 20, 60, 120, 250)
HORIZONS = {"1 month": 30, "3 months": 90, "6 months": 180}
BACKTEST_FROM = "2023-01-01"
STEP_DAYS = 14
MIN_TRAIN = 250


def calendar(series):
    return series.resample("D").last().ffill()


def features(daily):
    """Features known on each date: past returns, volatility and distance from the average."""
    log = np.log(daily)
    out = pd.DataFrame(index=daily.index)
    for lag in LAGS:
        out[f"ret_{lag}"] = log - log.shift(lag)
    out["vol_60"] = log.diff().rolling(60).std()
    out["gap_120"] = log - log.rolling(120).mean()
    out["gap_365"] = log - log.rolling(365).mean()
    return out


def drift(history, window=None, damping=1.0):
    """Daily log growth, from the last `window` days (or all), multiplied by `damping`."""
    log = np.log(history if window is None else history.iloc[-(window + 1):])
    return damping * float((log.iloc[-1] - log.iloc[0]) / (len(log) - 1))


RULES = {
    "Unchanged": lambda h: 0.0,
    "Average growth (all history)": lambda h: drift(h),
    "Average growth (last 365 days)": lambda h: drift(h, 365),
    "Average growth (last 180 days)": lambda h: drift(h, 180),
    "Average growth (last 90 days)": lambda h: drift(h, 90),
    "Half of average growth": lambda h: drift(h, None, 0.5),
}


def _learned():
    return {
        "Ridge": lambda: Ridge(alpha=1.0),
        "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=200, min_samples_leaf=20,
                                                   n_jobs=2, random_state=SEED),
        "Gradient Boosting": lambda: GradientBoostingRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED),
        "CatBoost": lambda: CatBoostRegressor(iterations=300, depth=3, learning_rate=0.05,
                                              random_seed=SEED, verbose=False, thread_count=2,
                                              allow_writing_files=False),
        "LightGBM": lambda: LGBMRegressor(n_estimators=200, num_leaves=7, learning_rate=0.05,
                                          min_child_samples=30, subsample=0.8, subsample_freq=1,
                                          random_state=SEED, verbose=-1, n_jobs=2),
    }


LEARNED = list(_learned())
ENSEMBLE_MEMBERS = ("Extra Trees", "CatBoost", "LightGBM")


def learned_growth(daily, origin, days):
    """Predicted log growth over `days` from every learned model, trained on the past only."""
    known = daily[:origin]
    table = features(known)
    # A target is known only if its end date is on or before the origin (no peeking).
    target = np.log(known).shift(-days) - np.log(known)
    train = pd.concat([table, target.rename("y")], axis=1).dropna()
    if len(train) < MIN_TRAIN:
        return None
    now = table.iloc[[-1]]
    out = {}
    for name, make in _learned().items():
        out[name] = float(make().fit(train.drop(columns="y"), train.y).predict(now)[0])
    out["Voting ensemble"] = float(np.mean([out[m] for m in ENSEMBLE_MEMBERS]))
    return out


def compare(series, horizons=HORIZONS, start=BACKTEST_FROM, step=STEP_DAYS):
    """Absolute percentage error of every candidate at every horizon, one row per test."""
    daily = calendar(series)
    rows = []
    for label, days in horizons.items():
        last = daily.index[-1] - pd.Timedelta(days=days)
        for origin in pd.date_range(start, last, freq=f"{step}D"):
            actual = daily[origin + pd.Timedelta(days=days)]
            history = daily[:origin]
            now = float(history.iloc[-1])
            guesses = {name: now * np.exp(rule(history) * days) for name, rule in RULES.items()}
            growth = learned_growth(daily, origin, days)
            if growth is not None:
                for name, value in growth.items():
                    guesses[name] = now * np.exp(value)
                base = RULES["Average growth (all history)"](history) * days
                for name in ("Extra Trees", "CatBoost", "Voting ensemble"):
                    guesses[f"{name} + average growth"] = now * np.exp(0.5 * growth[name]
                                                                       + 0.5 * base)
            for name, guess in guesses.items():
                rows.append((label, origin, name, abs(guess - actual) / actual * 100))
    return pd.DataFrame(rows, columns=["horizon", "origin", "method", "ape"])


def summarise(errors):
    """Mean error by method and horizon, plus the mean over horizons and a standard error."""
    wide = errors.pivot_table(index="method", columns="horizon", values="ape", aggfunc="mean")
    wide = wide[list(HORIZONS)]
    wide["mean of horizons"] = wide.mean(axis=1)
    return wide.sort_values("mean of horizons")
