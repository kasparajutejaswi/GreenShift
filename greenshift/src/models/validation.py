"""Walk-forward (expanding window) validation: train on everything before a
month, predict that month, move one month on. Never a random split."""

from __future__ import annotations

import copy

import pandas as pd


def walk_forward(
    model, data: pd.DataFrame, target: str, start: str, end: str, freq: str = "MS"
) -> pd.Series:
    """Return out-of-sample predictions for [start, end), refitting at every period
    start."""
    tz = data.index.tz
    bounds = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=freq, tz=tz)
    if bounds[-1] < pd.Timestamp(end, tz=tz):
        bounds = bounds.append(pd.DatetimeIndex([pd.Timestamp(end, tz=tz)]))
    preds = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        train = data[data.index < lo]
        test = data[(data.index >= lo) & (data.index < hi)]
        if test.empty:
            continue
        fitted = copy.deepcopy(model).fit(train, train[target])
        preds.append(pd.Series(fitted.predict(test), index=test.index))
    return pd.concat(preds).rename(getattr(model, "name", "prediction"))
