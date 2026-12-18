"""Tests for the target and the leakage-safe features."""

import numpy as np
import pandas as pd

from src.features.build_features import build_features, carbon_intensity


def test_carbon_intensity_is_weighted_mean(cfg):
    idx = pd.date_range("2024-01-01", periods=2, freq="h", tz="Europe/Berlin")
    df = pd.DataFrame({f: [0.0, 0.0] for f in cfg["emission_factors"]}, index=idx)
    df["lignite"] = [100.0, 0.0]
    df["wind_onshore"] = [100.0, 100.0]
    ci = carbon_intensity(df, cfg["emission_factors"])
    ef = cfg["emission_factors"]
    assert np.isclose(ci.iloc[0], (ef["lignite"] + ef["wind_onshore"]) / 2)
    assert np.isclose(ci.iloc[1], ef["wind_onshore"])


def test_features_do_not_use_the_future(cfg, synthetic):
    """Changing actual generation on the target day must not change that day's
    features."""
    base = build_features(synthetic, cfg)
    target_day = synthetic.loc["2024-03-21"].index
    altered = synthetic.copy()
    altered.loc[target_day[0] :, "lignite"] *= (
        3  # the target day and everything after it
    )
    alt = build_features(altered, cfg)
    feats = [c for c in base.columns if c != "carbon_intensity"]
    pd.testing.assert_frame_equal(
        base.loc[target_day, feats], alt.loc[target_day, feats]
    )
    assert not np.allclose(
        base.loc[target_day, "carbon_intensity"],
        alt.loc[target_day, "carbon_intensity"],
    )


def test_recent_history_stops_at_issue_time(cfg, synthetic):
    """Changing data after 18:00 on D-1 must not change D's features either."""
    base = build_features(synthetic, cfg)
    day = synthetic.loc["2024-03-21"].index
    altered = synthetic.copy()
    altered.loc[day[0] - pd.Timedelta(hours=6) :, "lignite"] *= 3  # from 18:00 on D-1
    alt = build_features(altered, cfg)
    feats = [c for c in base.columns if c != "carbon_intensity"]
    pd.testing.assert_frame_equal(base.loc[day, feats], alt.loc[day, feats])
