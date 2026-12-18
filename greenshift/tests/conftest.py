"""Shared fixtures."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def synthetic(cfg):
    """Six weeks of plausible hourly SMARD-like data, no network needed."""
    idx = pd.date_range("2024-03-01", periods=24 * 42, freq="h", tz="Europe/Berlin")
    rng = np.random.default_rng(0)
    h = idx.hour.to_numpy()
    solar = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 20000
    wind = (
        15000 + 8000 * np.sin(np.arange(len(idx)) / 37) + rng.normal(0, 500, len(idx))
    )
    cols = {c: np.full(len(idx), 2000.0) for c in cfg["smard"]["generation"].values()}
    cols.update(
        solar=solar,
        wind_onshore=wind,
        lignite=12000 - solar * 0.2,
        natural_gas=6000 + rng.normal(0, 300, len(idx)),
    )
    cols["load"] = 55000 + 5000 * np.sin((h - 6) / 24 * 2 * np.pi)
    for name in cfg["smard"]["day_ahead"].values():
        cols[name] = np.full(len(idx), 1000.0)
    cols.update(
        fc_solar=solar * 1.05,
        fc_wind_onshore=wind * 0.95,
        fc_load=cols["load"] * 1.01,
        price_eur_mwh=80 - solar / 500,
    )
    return pd.DataFrame(cols, index=idx)
