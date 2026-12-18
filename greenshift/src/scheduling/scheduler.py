"""Carbon-aware scheduling: given an hourly signal for tomorrow, pick the start
hour of a flexible task that minimises the signal over its run time.

The same optimiser is fed different signals (forecast CO2, day-ahead price,
perfect foresight), and every resulting schedule is scored on the *actual*
carbon intensity, so the comparison is fair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def check_window(
    duration: int, earliest: int, latest_end: int, hours: int = 24
) -> None:
    """Raise ValueError when a task cannot fit its allowed window."""
    if duration < 1:
        raise ValueError(f"duration must be at least 1 hour, got {duration}")
    if not 0 <= earliest < latest_end <= hours:
        raise ValueError(f"window {earliest}-{latest_end} must lie within 0-{hours}")
    if latest_end - earliest < duration:
        raise ValueError(f"a {duration} h task does not fit in {earliest}-{latest_end}")


def best_start(
    signal: np.ndarray, duration: int, earliest: int, latest_end: int
) -> int:
    """Index of the start hour that minimises the summed signal over
    [start, start+duration)."""
    check_window(duration, earliest, latest_end, len(signal))
    candidates = range(earliest, latest_end - duration + 1)
    costs = [signal[s : s + duration].sum() for s in candidates]
    return list(candidates)[int(np.argmin(costs))]


def simulate(
    actual: pd.Series, signals: dict[str, pd.Series], task: dict
) -> pd.DataFrame:
    """For each day with 24 complete hours, choose a start per signal and record the
    actual emissions (kg CO2) of running the task then.
    'Default' = start at task['default_start']."""
    df = pd.DataFrame({"actual": actual, **signals}).dropna()
    days = df.groupby(df.index.tz_localize(None).normalize())
    duration, power_kw = task["duration"], task["power_kw"]
    window = (duration, task["earliest"], task["latest_end"])
    rows = []
    for day, group in days:
        if len(group) != 24:  # skip DST-change days (23 or 25 hours)
            continue
        hourly = group["actual"].to_numpy()
        row = {"day": day}
        starts = {
            "Default": task["default_start"],
            "Perfect foresight": best_start(hourly, *window),
        }
        for name in signals:
            starts[name] = best_start(group[name].to_numpy(), *window)
        for name, start in starts.items():
            # g/kWh * kW * h = g  ->  kg
            row[name] = hourly[start : start + duration].sum() * power_kw / 1000
        rows.append(row)
    return pd.DataFrame(rows).set_index("day")


def summarise(sim: pd.DataFrame) -> pd.DataFrame:
    """Totals and savings against the default start time, per strategy."""
    total = sim.sum()
    default = total["Default"]
    saving = default - total
    oracle_saving = default - total["Perfect foresight"]
    out = pd.DataFrame(
        {
            "kg_co2": total,
            "saving_vs_default_%": 100 * saving / default,
            "share_of_max_saving_%": 100 * saving / oracle_saving
            if oracle_saving > 0
            else np.nan,
        }
    )
    return out.sort_values("kg_co2")
