"""Tests for the command-line application: live cache, clock changes, replay note."""

import sys

import numpy as np
import pandas as pd
import pytest

from src import recommend as app
from src.data import ingest
from src.features.build_features import DAY_AHEAD

DAY = pd.Timestamp("2024-03-21")


class ConstantModel:
    """Forecasts the same intensity for every hour."""

    def predict(self, X):
        return np.full(len(X), 300.0)


@pytest.fixture
def bundle():
    return {
        "model": ConstantModel(),
        "features": ["ci_lag48", "ci_recent24", *DAY_AHEAD, "price_eur_mwh"],
        "trained_until": "2024-03-10 23:00:00+01:00",
    }


@pytest.fixture
def live_cfg(cfg, tmp_path):
    """Project settings with an empty data folder and a start date that fits the
    synthetic data."""
    return {
        **cfg,
        "paths": {**cfg["paths"], "processed_dir": tmp_path},
        "smard": {**cfg["smard"], "start": "2024-03-01"},
    }


@pytest.fixture
def downloads(monkeypatch, synthetic):
    """Replace the SMARD download with synthetic data; list the requested end dates."""
    calls = []

    def fake_download(cfg):
        end = cfg["smard"]["end"]
        calls.append(end)
        return synthetic[synthetic.index < pd.Timestamp(end, tz=ingest.TZ)]

    monkeypatch.setattr(ingest, "download_all", fake_download)
    return calls


def _day_forecast(day, values):
    start = pd.Timestamp(day, tz=ingest.TZ)
    idx = pd.date_range(
        start, start + pd.DateOffset(days=1), freq="h", inclusive="left"
    )
    return pd.DataFrame({"forecast": values(idx)}, index=idx)


def test_incomplete_live_file_is_downloaded_again(
    live_cfg, bundle, downloads, synthetic
):
    """A file saved before 18:00 has rows for the target day, but no values in them."""
    early = synthetic.loc[:"2024-03-21"].copy()
    early.loc["2024-03-21", [*DAY_AHEAD, "price_eur_mwh"]] = np.nan
    early.to_csv(live_cfg["paths"]["processed_dir"] / app.LIVE_FILE)
    fc = app.forecast_day(live_cfg, bundle, DAY)
    assert downloads == ["2024-03-22"]
    assert len(fc) == 24


def test_complete_live_file_is_reused(live_cfg, bundle, downloads):
    app.forecast_day(live_cfg, bundle, DAY)
    app.forecast_day(live_cfg, bundle, DAY)
    app.forecast_day(live_cfg, bundle, DAY, refresh=False)
    assert len(downloads) == 1


@pytest.mark.parametrize("cached_until", [None, "2024-03-15"])
def test_no_refresh_never_downloads(
    live_cfg, bundle, downloads, synthetic, cached_until
):
    if cached_until:
        cached = synthetic.loc[:cached_until]
        cached.to_csv(live_cfg["paths"]["processed_dir"] / app.LIVE_FILE)
    with pytest.raises(SystemExit, match="without --no-refresh"):
        app.forecast_day(live_cfg, bundle, DAY, refresh=False)
    assert downloads == []


@pytest.mark.parametrize(
    ("day", "n_hours"), [("2026-03-29", 23), ("2026-06-01", 24), ("2026-10-25", 25)]
)
def test_window_uses_clock_hours_when_clocks_change(day, n_hours):
    """The forecast falls all day, so the best slot is the last one in the window."""
    fc = _day_forecast(day, lambda idx: np.arange(len(idx), 0.0, -1))
    assert len(fc) == n_hours
    rec = app.recommend(fc, duration=3, earliest=12, latest_end=21)
    assert fc.index[rec["start"]].hour == 18
    rec = app.recommend(fc, duration=3, earliest=12, latest_end=24)
    assert rec["end"] == n_hours


def test_report_prints_clock_hours(capsys):
    fc = _day_forecast("2026-10-25", lambda idx: np.arange(len(idx), 0.0, -1))
    fc["actual"] = np.nan
    app.print_report(fc, DAY, app.recommend(fc, 3, 12, 21))
    app.print_report(fc, DAY, app.recommend(fc, 3, 12, 24))
    out = capsys.readouterr().out
    assert "start 18:00, finish 21:00" in out
    assert "start 21:00, finish 24:00" in out


@pytest.mark.parametrize(
    ("trained_until", "noted"),
    [("2024-04-01 23:00:00+02:00", True), ("2024-03-20 23:00:00+01:00", False)],
)
def test_replay_of_a_training_day_is_flagged(
    live_cfg, bundle, downloads, monkeypatch, capsys, trained_until, noted
):
    bundle["trained_until"] = trained_until
    monkeypatch.setattr(app, "load_config", lambda: live_cfg)
    monkeypatch.setattr(app, "load_model", lambda cfg: bundle)
    monkeypatch.setattr(sys, "argv", ["recommend", "--date", "2024-03-21"])
    app.main()
    assert ("including this day" in capsys.readouterr().out) is noted
