"""Forecasters: statistical baselines and pooled ML models.

Every forecaster has the same interface:

    fit(train_sup, panel_upto_origin)  -> self
    predict(test_sup)                  -> np.ndarray of predicted LEVELS

``train_sup`` / ``test_sup`` come from ``features.make_supervised``.
``panel_upto_origin`` is the long panel truncated to the forecast origin,
which is what the per-country baselines are fitted on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .features import feature_columns


# ---------------------------------------------------------------- baselines
class Naive:
    """Random walk: the forecast is the last observed value."""
    name = "Naive (last value)"

    def fit(self, train, panel):
        return self

    def predict(self, test):
        return test["Lag_1"].to_numpy()


class Drift:
    """Random walk with drift: last value + h * average yearly change for that country."""
    name = "Drift"

    def __init__(self, horizon: int = 1, window: int | None = 10):
        self.horizon, self.window = horizon, window

    def fit(self, train, panel):
        p = panel.sort_values(["Code", "Year"])
        if self.window:
            p = p.groupby("Code").tail(self.window + 1)
        self.drift_ = p.groupby("Code")["Rate"].apply(lambda s: s.diff().mean()).fillna(0.0)
        return self

    def predict(self, test):
        return test["Lag_1"].to_numpy() + self.horizon * test["Code"].map(self.drift_).fillna(0.0).to_numpy()


class CountryAR1:
    """Separate AR(1) per country: y_t = a + b * y_{t-1}, iterated h steps."""
    name = "AR(1) per country"

    def __init__(self, horizon: int = 1, min_obs: int = 8):
        self.horizon, self.min_obs = horizon, min_obs

    def fit(self, train, panel):
        self.coef_ = {}
        for code, g in panel.groupby("Code"):
            y = g.sort_values("Year")["Rate"].to_numpy()
            if len(y) <= self.min_obs:
                continue
            X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
            a, b = np.linalg.lstsq(X, y[1:], rcond=None)[0]
            self.coef_[code] = (a, float(np.clip(b, -1.0, 1.0)))
        return self

    def predict(self, test):
        out = []
        for code, last in zip(test["Code"], test["Lag_1"]):
            a, b = self.coef_.get(code, (0.0, 1.0))  # unknown country -> random walk
            y = last
            for _ in range(self.horizon):
                y = a + b * y
            out.append(y)
        return np.asarray(out)


# ---------------------------------------------------------------- ML models
def _year_blocked_cv(years: pd.Series, n_folds: int = 4):
    """Expanding-window CV over years: validate on each of the last n_folds years."""
    ys = np.sort(years.unique())
    yv = years.to_numpy()
    for val_year in ys[-n_folds:]:
        yield np.where(yv < val_year)[0], np.where(yv == val_year)[0]


class PooledML:
    """One global model across all countries using lag/diff features.

    target="change" predicts y_T - Lag_1 and adds Lag_1 back;
    target="level" predicts y_T directly (the original notebook's setup).
    """

    def __init__(self, name, estimator, grid=None, target="change", tune=False):
        self.name, self.estimator, self.grid = name, estimator, grid or {}
        self.target, self.tune = target, tune

    def fit(self, train, panel):
        X = train[feature_columns(train)]
        y = train["Target_Change" if self.target == "change" else "Target"]
        if self.tune and self.grid:
            search = GridSearchCV(
                self.estimator, self.grid, cv=list(_year_blocked_cv(train["Year"])),
                scoring="neg_mean_squared_error", n_jobs=-1,
            )
            self.model_ = search.fit(X, y).best_estimator_
            self.best_params_ = search.best_params_
        else:
            from sklearn.base import clone
            self.model_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, test):
        pred = self.model_.predict(test[feature_columns(test)])
        return pred + test["Lag_1"].to_numpy() if self.target == "change" else pred


def default_models(horizon: int = 1, tune: bool = False, seed: int = 42) -> list:
    enet = Pipeline([("scale", StandardScaler()),
                     ("enet", ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000))])
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                               n_jobs=-1, random_state=seed)
    xgb = XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8,
                       colsample_bytree=0.8, min_child_weight=5, tree_method="hist", n_jobs=1, random_state=seed)

    enet_grid = {"enet__alpha": [0.001, 0.01, 0.1], "enet__l1_ratio": [0.1, 0.5, 0.9]}
    rf_grid = {"min_samples_leaf": [5, 20, 50], "max_features": [0.5, 1.0]}
    xgb_grid = {"max_depth": [2, 3, 5], "n_estimators": [200, 400]}

    return [
        Naive(),
        Drift(horizon),
        CountryAR1(horizon),
        PooledML("Elastic Net (change)", enet, enet_grid, "change", tune),
        PooledML("Random Forest (change)", rf, rf_grid, "change", tune),
        PooledML("XGBoost (change)", xgb, xgb_grid, "change", tune),
        # Level-target versions reproduce the original notebook's framing.
        PooledML("Elastic Net (level)", enet, enet_grid, "level", tune),
        PooledML("XGBoost (level)", xgb, xgb_grid, "level", tune),
    ]
