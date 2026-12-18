"""Target construction and leakage-safe features.

Decision setting: every day at 18:00 GreenShift forecasts the carbon
intensity of every hour of the *next* day. 18:00 is when the TSOs' day-ahead
wind and solar forecasts must be published (EU Regulation 543/2013); the
day-ahead auction result is already known from ~12:45. A feature is allowed
only if its value is known at 18:00 the day before the target hour:
  - day-ahead forecasts of wind, solar, other generation and load (SMARD)
  - the day-ahead price of the target hour (auction results ~12:45)
  - actual carbon intensity observed up to 18:00 the day before
  - the calendar
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

DAY_AHEAD = [
    "fc_wind_onshore",
    "fc_wind_offshore",
    "fc_solar",
    "fc_other",
    "fc_generation_total",
    "fc_load",
]
FEATURE_GROUPS = {
    "calendar": [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
        "is_holiday",
        "hour",
    ],
    "history": [
        "ci_lag48",
        "ci_lag168",
        "ci_recent24",
        "ci_same_hour_mean7",
        "lignite_share_recent24",
    ],
    "day_ahead_gen": DAY_AHEAD + ["fc_res_share", "fc_residual_load"],
    "price": ["price_eur_mwh"],
}


def carbon_intensity(df: pd.DataFrame, factors: dict) -> pd.Series:
    """Generation-weighted life-cycle intensity of German production, gCO2eq/kWh.
    Pumped storage is left out: it shifts energy rather than producing it."""
    fuels = [f for f in factors if f != "pumped_storage"]
    gen = df[fuels].clip(lower=0)
    total = gen.sum(axis=1, min_count=len(fuels))
    emissions = sum(gen[f] * factors[f] for f in fuels)
    return (emissions / total).rename("carbon_intensity")


def _cyclic(values: pd.Index, period: float) -> tuple[pd.Index, pd.Index]:
    """Encode a cyclic calendar value as its sine and cosine."""
    return np.sin(2 * np.pi * values / period), np.cos(2 * np.pi * values / period)


def _issue_time(idx: pd.DatetimeIndex, issue_hour: int) -> pd.DatetimeIndex:
    """Issue time (e.g. 18:00 local) on the day before each target timestamp."""
    day = (
        idx.tz_localize(None).normalize()
        - pd.Timedelta(days=1)
        + pd.Timedelta(hours=issue_hour)
    )
    return day.tz_localize(idx.tz, ambiguous="NaT", nonexistent="shift_forward")


def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return the target and all candidate features, one row per hour."""
    ci = carbon_intensity(df, cfg["emission_factors"])
    out = pd.DataFrame(index=df.index)
    out["carbon_intensity"] = ci
    idx = df.index

    # calendar
    hour = idx.hour
    out["hour"] = hour
    out["hour_sin"], out["hour_cos"] = _cyclic(hour, 24)
    out["dow_sin"], out["dow_cos"] = _cyclic(idx.day_of_week, 7)
    out["doy_sin"], out["doy_cos"] = _cyclic(idx.day_of_year, 365.25)
    out["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    german_holidays = holidays.Germany(years=range(idx.year.min(), idx.year.max() + 1))
    out["is_holiday"] = (
        pd.Series(idx.date, index=idx).map(lambda d: d in german_holidays).astype(int)
    )

    # history: only values observed before the issue time (18:00 on D-1)
    out["ci_lag48"] = ci.shift(48)  # same hour, two days earlier
    out["ci_lag168"] = ci.shift(168)  # same hour, one week earlier
    out["ci_same_hour_mean7"] = sum(ci.shift(24 * k) for k in range(2, 9)) / 7
    recent = ci.rolling(24, min_periods=20).mean()  # mean of the 24 h ending at t
    fuels = [f for f in cfg["emission_factors"] if f != "pumped_storage"]
    lignite_share = df["lignite"] / df[fuels].sum(axis=1)
    lignite_recent = lignite_share.rolling(24, min_periods=20).mean()
    # last full hour before the issue time
    issue = _issue_time(idx, cfg["forecast"]["issue_hour"]) - pd.Timedelta(hours=1)
    out["ci_recent24"] = recent.reindex(issue).to_numpy()
    out["lignite_share_recent24"] = lignite_recent.reindex(issue).to_numpy()

    # day-ahead information (published before the issue time)
    for c in DAY_AHEAD + ["price_eur_mwh"]:
        out[c] = df[c]
    renewables = df["fc_wind_onshore"] + df["fc_wind_offshore"] + df["fc_solar"]
    out["fc_res_share"] = renewables / df["fc_load"]
    out["fc_residual_load"] = df["fc_load"] - renewables
    return out


def feature_list(groups: list[str]) -> list[str]:
    """Return the column names of the given feature groups, in order."""
    return [c for g in groups for c in FEATURE_GROUPS[g]]
