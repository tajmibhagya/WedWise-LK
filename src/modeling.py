"""Model wrappers with one common interface: fit(X, y), predict(X), contributions(X)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from features import CATEGORICAL, NUMERIC

SEED = 42


def _preprocessor():
    """Fitted on training folds only, so no information leaks from the test venue."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True,
                              keep_empty_features=True), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


class SklearnModel:
    def __init__(self, estimator):
        self.pipeline = Pipeline([("prep", _preprocessor()), ("model", estimator)])

    def fit(self, X, y):
        self.pipeline.fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)


class CatBoostModel:
    def __init__(self, **params):
        self.model = CatBoostRegressor(loss_function="MAE", random_seed=SEED, verbose=False,
                                       allow_writing_files=False, thread_count=2, **params)

    def fit(self, X, y):
        self.model.fit(Pool(X, y, cat_features=CATEGORICAL))
        return self

    def predict(self, X):
        return self.model.predict(Pool(X, cat_features=CATEGORICAL))

    def contributions(self, X):
        """SHAP values per feature, plus the base value in the last column."""
        return self.model.get_feature_importance(Pool(X, cat_features=CATEGORICAL),
                                                 type="ShapValues")


class LightGBMModel:
    def __init__(self, **params):
        self.model = lgb.LGBMRegressor(objective="mae", random_state=SEED, verbose=-1,
                                       n_jobs=2, **params)
        self.categories = {}

    def _encode(self, X):
        X = X.copy()
        for col in CATEGORICAL:
            values = X[col]
            X[col] = pd.Categorical(values.where(values.isin(self.categories[col])),
                                    categories=self.categories[col])
        return X

    def fit(self, X, y):
        self.categories = {c: sorted(X[c].unique()) for c in CATEGORICAL}
        self.model.fit(self._encode(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self._encode(X))

    def contributions(self, X):
        return self.model.predict(self._encode(X), pred_contrib=True)


class LogTarget:
    """Learn the logarithm of the price, then convert back. Prices change by percentages
    (a bigger menu or a later year multiplies the price), so this suits them better."""

    def __init__(self, inner):
        self.inner = inner

    def fit(self, X, y):
        self.inner.fit(X, np.log(y))
        return self

    def predict(self, X):
        return np.exp(self.inner.predict(X))

    def contributions(self, X):
        """SHAP values in log-price units (not LKR); only for wrapped models that have them."""
        return self.inner.contributions(X)

    def __getattr__(self, name):
        if name == "contributions" or name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


class VotingModel:
    """Equal-weight average of already configured members."""

    def __init__(self, members):
        self.members = members

    def fit(self, X, y):
        for member in self.members:
            member.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)

    def contributions(self, X):
        """Average SHAP values of the boosted members only."""
        parts = [m.contributions(X) for m in self.members if _has_contributions(m)]
        return np.mean(parts, axis=0)


def _has_contributions(model):
    inner = getattr(model, "inner", model)
    return hasattr(inner, "contributions")


# name -> (factory, hyperparameter grid, role)
SEARCH_SPACE = {
    "Median": (lambda: SklearnModel(DummyRegressor(strategy="median")), {}, "baseline"),
    "Linear Regression": (lambda: SklearnModel(LinearRegression()), {}, "baseline"),
    "Random Forest": (
        lambda **p: SklearnModel(RandomForestRegressor(random_state=SEED, n_jobs=1, **p)),
        {"n_estimators": [200], "max_depth": [3, 5, None], "min_samples_leaf": [1, 3]},
        "baseline"),
    "Decision Tree": (
        lambda **p: SklearnModel(DecisionTreeRegressor(random_state=SEED, **p)),
        {"max_depth": [2, 3, 5], "min_samples_leaf": [1, 3]},
        "baseline"),
    "Gradient Boosting": (
        lambda **p: SklearnModel(GradientBoostingRegressor(loss="absolute_error",
                                                           random_state=SEED, **p)),
        {"n_estimators": [100], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
        "baseline"),
    "Extra Trees": (
        lambda **p: SklearnModel(ExtraTreesRegressor(random_state=SEED, n_jobs=1, **p)),
        {"n_estimators": [200], "max_depth": [3, None], "min_samples_leaf": [1, 3]},
        "advanced"),
    "CatBoost": (
        CatBoostModel,
        {"depth": [2, 4], "learning_rate": [0.03, 0.1], "iterations": [200, 500],
         "l2_leaf_reg": [1, 5]},
        "advanced"),
    "LightGBM": (
        LightGBMModel,
        {"num_leaves": [3, 7], "learning_rate": [0.03, 0.1], "n_estimators": [100, 300],
         "min_child_samples": [2, 5]},
        "advanced"),
}
