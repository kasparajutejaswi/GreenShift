"""Tests for walk-forward validation, baselines and metrics."""

import numpy as np
import pandas as pd

from src.evaluation.metrics import daily_rank_corr, mae
from src.models.forecasters import Persistence48
from src.models.validation import walk_forward


class SpyModel:
    """Records the last training timestamp seen in each fit."""

    name = "spy"
    seen = []

    def fit(self, X, y):
        SpyModel.seen.append(X.index.max())
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_walk_forward_trains_only_on_the_past():
    idx = pd.date_range("2024-01-01", "2024-04-30 23:00", freq="h", tz="Europe/Berlin")
    data = pd.DataFrame({"y": np.arange(len(idx), dtype=float)}, index=idx)
    SpyModel.seen = []
    p = walk_forward(SpyModel(), data, "y", "2024-02-01", "2024-05-01")
    starts = pd.date_range("2024-02-01", "2024-04-01", freq="MS", tz="Europe/Berlin")
    assert len(SpyModel.seen) == 3
    assert all(last < s for last, s in zip(SpyModel.seen, starts, strict=True))
    assert p.index.min() == pd.Timestamp("2024-02-01", tz="Europe/Berlin")


def test_persistence_and_metrics():
    X = pd.DataFrame({"ci_lag48": [100.0, 200.0]})
    assert list(Persistence48().predict(X)) == [100.0, 200.0]
    assert mae([1, 3], [2, 2]) == 1


def test_rank_corr_perfect_ordering():
    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="Europe/Berlin")
    y = pd.Series(np.tile(np.arange(24.0), 2), index=idx)
    assert np.isclose(daily_rank_corr(y, y * 2 + 5), 1.0)
