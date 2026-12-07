"""Ensemble models for a hotel that is already in the data.

The main model (train.py) prices a hotel it has never seen, so it cannot use the hotel
name. These models do use it. Their accuracy applies only to hotels in the training data.
Models taught in the lectures are compared as baselines only (see evaluation.py).
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from features import CATEGORICAL, DISHES, FEATURES, GROUP, NUMERIC, ROOT, load_training_data, prepare

VENUE = "venue"
CATS = CATEGORICAL + [VENUE]
SEED = 42
MIN_PRICES = 3  # a hotel is offered in the app only with at least this many prices
MODEL_DIR = ROOT / "models"


def training_table():
    X, y, groups, raw = load_training_data()
    return X.assign(**{VENUE: groups}), y, raw


def _encoder():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True,
                              keep_empty_features=True), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
    ])


class Model:
    """One regressor, optionally fitted on the logarithm of the price."""

    def __init__(self, kind, log=False, **params):
        self.kind, self.log, self.params = kind, log, params

    def _build(self):
        if self.kind == "CatBoost":
            return CatBoostRegressor(loss_function="MAE", iterations=400, random_seed=SEED,
                                     verbose=False, allow_writing_files=False, thread_count=1,
                                     cat_features=CATS, **self.params)
        if self.kind == "LightGBM":
            return make_pipeline(_encoder(), lgb.LGBMRegressor(
                objective="mae", n_estimators=300, min_child_samples=2, random_state=SEED,
                verbose=-1, n_jobs=1, **self.params))
        if self.kind == "Random Forest":
            return make_pipeline(_encoder(), RandomForestRegressor(
                n_estimators=200, random_state=SEED, **self.params))
        if self.kind == "Extra Trees":
            return make_pipeline(_encoder(), ExtraTreesRegressor(
                n_estimators=200, random_state=SEED, **self.params))
        if self.kind == "Gradient Boosting":
            return make_pipeline(_encoder(), GradientBoostingRegressor(
                loss="absolute_error", n_estimators=100, random_state=SEED, **self.params))
        if self.kind == "Decision Tree":
            return make_pipeline(_encoder(), DecisionTreeRegressor(random_state=SEED, **self.params))
        return make_pipeline(_encoder(), LinearRegression())

    def fit(self, X, y):
        self.model = self._build().fit(X, np.log(y) if self.log else y)
        return self

    def predict(self, X):
        out = self.model.predict(X)
        return np.exp(out) if self.log else out


class Ensemble:
    """Weighted sum of fitted members: equal weights (voting) or learned ones (stacking)."""

    def __init__(self, members, weights, intercept=0.0):
        self.members, self.weights, self.intercept = members, weights, intercept

    def predict(self, X):
        return self.intercept + sum(w * m.predict(X) for w, m in zip(self.weights, self.members))


class HotelMedian:
    """Baseline: the median price of the same hotel, else of all hotels."""

    def fit(self, X, y):
        self.medians = pd.Series(y, index=X[VENUE].to_numpy()).groupby(level=0).median()
        self.overall = float(np.median(y))
        return self

    def predict(self, X):
        return X[VENUE].map(self.medians).fillna(self.overall).to_numpy(float)


def load():
    return (joblib.load(MODEL_DIR / "known_venue.joblib"),
            json.loads((MODEL_DIR / "known_venue_info.json").read_text()))


def hotels(info):
    """Hotels with enough prices to be offered."""
    return sorted(v for v, d in info["venues"].items() if d["rows"] >= MIN_PRICES)


def hotel_rows(table, venue):
    return table[table[GROUP] == venue]


def build_row(table, venue, dishes=None, level_quantile=0.5, couple_room=None):
    """Feature row for one hotel. Facts the user does not choose come from its own records.

    `dishes` replaces the hotel's own menu size. Without it, the quantile of this hotel's
    menus is used. A hotel that never published dish counts keeps them missing.
    """
    rows = hotel_rows(table, venue)
    features = prepare(rows)
    year = features.menu_year.max()
    recent = features[features.menu_year == year] if not np.isnan(year) else features
    record = {c: recent[c].mode().iloc[0] for c in CATEGORICAL}
    record["menu_year"] = None if np.isnan(year) else str(int(year))
    record["min_guests"] = recent.min_guests.median()
    for dish in DISHES:
        known = features[dish].dropna()
        if known.empty:
            record[dish] = np.nan
        elif dishes is not None:
            record[dish] = dishes[dish]
        else:
            record[dish] = round(known.quantile(level_quantile))
    if couple_room is True:
        record["incl_couple_room"] = "yes"
    return prepare(pd.DataFrame([record]))[FEATURES].assign(**{VENUE: venue})


def predict_price(model, info, row):
    """Price and an indicative band from held-out errors, not a calibrated interval."""
    price = float(max(model.predict(row)[0], 0))
    band = info["error_p80"]
    return price, max(price - band, 0), price + band
