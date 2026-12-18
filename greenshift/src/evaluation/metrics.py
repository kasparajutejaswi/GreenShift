"""Forecast metrics. MAE is the primary metric (in gCO2/kWh, easy to explain);
the within-day rank correlation is what scheduling actually needs: a forecast
that is biased but orders the hours correctly still picks the right window."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute percentage error, in percent."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100)


def _rank_corr(group: pd.DataFrame) -> float:
    """Spearman correlation for one day; NaN when it has too few hours."""
    if len(group) <= 3:
        return np.nan
    return group["y_true"].rank().corr(group["y_pred"].rank())


def daily_rank_corr(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Spearman correlation between actual and forecast hourly values within each
    day."""
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    day = df.index.tz_localize(None).normalize()
    return float(df.groupby(day).apply(_rank_corr).mean())


def score_all(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Compute every metric on the hours where both series have a value."""
    ok = y_true.notna() & y_pred.notna()
    y_true, y_pred = y_true[ok], y_pred[ok]
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE_%": mape(y_true, y_pred),
        "daily_rank_corr": daily_rank_corr(y_true, y_pred),
        "n_hours": int(ok.sum()),
    }
