"""Forecasters with one interface: fit(X, y) and predict(X) -> np.ndarray.

Baselines need no training; the challengers are fitted on the training
window only (walk-forward), with scaling learned inside the pipeline.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class Persistence48:
    """Naive baseline: tomorrow looks like the same hour two days ago (the latest full
    day known at 18:00)."""

    name = "Naive (same hour, 2 days ago)"
    needs = ["ci_lag48"]

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        """Learn from the training window and return self."""
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one forecast per row of X."""
        return X["ci_lag48"].to_numpy()


class SeasonalMean7:
    """Statistical baseline: mean of the same hour over the last 7 known days."""

    name = "Seasonal mean (7 days)"
    needs = ["ci_same_hour_mean7"]

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        """Learn from the training window and return self."""
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one forecast per row of X."""
        return X["ci_same_hour_mean7"].to_numpy()


class RidgeForecaster:
    """Challenger 1: regularised linear regression; hour of day one-hot encoded."""

    name = "Ridge regression"

    def __init__(self, features: list[str], alpha: float = 1.0) -> None:
        self.needs = features
        numeric = [f for f in features if f != "hour"]
        categorical = [f for f in features if f == "hour"]
        preprocess = ColumnTransformer(
            [
                ("num", StandardScaler(), numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ]
        )
        self.model = make_pipeline(preprocess, Ridge(alpha=alpha))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        """Learn from the training window and return self."""
        self.model.fit(X[self.needs], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one forecast per row of X."""
        return self.model.predict(X[self.needs])


class GBMForecaster:
    """Challenger 2: gradient-boosted trees (captures non-linear merit-order
    effects)."""

    name = "Gradient boosting"

    def __init__(self, features: list[str], seed: int = 42, **params: float) -> None:
        self.needs = features
        self.model = HistGradientBoostingRegressor(random_state=seed, **params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        """Learn from the training window and return self."""
        self.model.fit(X[self.needs], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one forecast per row of X."""
        return self.model.predict(X[self.needs])


def build_models(cfg: dict, features: list[str]) -> list:
    """Return the two baselines followed by the two trained challengers."""
    return [
        Persistence48(),
        SeasonalMean7(),
        RidgeForecaster(features, **cfg["models"]["ridge"]),
        GBMForecaster(features, seed=cfg["seed"], **cfg["models"]["gbm"]),
    ]
