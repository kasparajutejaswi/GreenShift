"""Tests for the window optimiser and the simulation."""

import numpy as np
import pandas as pd
import pytest

from src.scheduling.scheduler import best_start, simulate, summarise


def test_best_start_finds_cleanest_window():
    signal = np.array([5, 5, 1, 1, 5, 0, 0, 5], dtype=float)
    assert best_start(signal, 2, 0, 8) == 5
    assert best_start(signal, 2, 0, 5) == 2  # window must end by hour 5


@pytest.mark.parametrize("window", [(4, 6, 8), (0, 0, 8), (2, -1, 8), (2, 0, 9)])
def test_best_start_rejects_impossible_windows(window):
    with pytest.raises(ValueError):
        best_start(np.zeros(8), *window)


def test_simulation_scores_on_actuals_and_oracle_is_best():
    idx = pd.date_range("2024-06-03", periods=24 * 5, freq="h", tz="Europe/Berlin")
    rng = np.random.default_rng(1)
    actual = pd.Series(
        300
        + 100 * np.cos(np.arange(len(idx)) / 24 * 2 * np.pi)
        + rng.normal(0, 10, len(idx)),
        index=idx,
    )
    task = {
        "duration": 3,
        "earliest": 0,
        "latest_end": 24,
        "default_start": 0,
        "power_kw": 1000,
    }
    sim = simulate(actual, {"good": actual + 5, "bad": -actual}, task)
    s = summarise(sim)
    assert (
        s.loc["Perfect foresight", "kg_co2"]
        <= s.loc["good", "kg_co2"]
        <= s.loc["bad", "kg_co2"]
    )
    assert np.isclose(s.loc["good", "share_of_max_saving_%"], 100)
