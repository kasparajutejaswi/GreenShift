"""GreenShift command-line application.

Forecast tomorrow's hourly carbon intensity for Germany and recommend when to
run a flexible task.

    python -m src.recommend                         # tomorrow, 4-hour task, any time
    python -m src.recommend --date 2026-12-15 --duration 3 --earliest 0 --latest-end 8

Needs a trained model (models/gbm_final.pkl, written by `python -m src.pipeline`).
Day-ahead wind/solar/load forecasts for the target day appear on SMARD after
~18:00 the day before; earlier than that the tool says so and stops.
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.ingest import TZ, load_dataset
from src.features.build_features import build_features
from src.scheduling.scheduler import best_start, check_window

LIVE_FILE = "smard_live.csv"


def load_model(cfg: dict) -> dict:
    """Return the saved bundle: model, feature names and last training hour."""
    with (cfg["paths"]["models_dir"] / "gbm_final.pkl").open("rb") as fh:
        return pickle.load(fh)


def _day_features(raw: pd.DataFrame, cfg: dict, day: pd.Timestamp) -> pd.DataFrame:
    """Return the feature rows of one calendar day; empty if the data ends earlier."""
    feats = build_features(raw, cfg)
    return feats[feats.index.date == day.date()]


def forecast_day(
    cfg: dict, bundle: dict, day: pd.Timestamp, refresh: bool = True
) -> pd.DataFrame:
    """Return the 24 (or 23/25) hourly forecasts for `day`, plus actuals if already
    known."""
    features = bundle["features"]
    # live data goes to its own file, so the research dataset stays fixed
    live = cfg["paths"]["processed_dir"] / LIVE_FILE
    rows = pd.DataFrame(columns=features)
    if live.exists():
        rows = _day_features(load_dataset(cfg, filename=LIVE_FILE), cfg, day)
    # a file saved before 18:00 already has rows for the day, but without values
    if rows.empty or rows[features].isna().any(axis=None):
        if not refresh:
            raise SystemExit(
                f"The cached live file has no complete data for {day:%Y-%m-%d}. "
                "Run again without --no-refresh."
            )
        end = str((day + pd.Timedelta(days=1)).date())
        cfg = {**cfg, "smard": {**cfg["smard"], "end": end}}
        raw = load_dataset(cfg, refresh=True, filename=LIVE_FILE)
        rows = _day_features(raw, cfg, day)
    X = rows[features]
    if X.isna().any(axis=None):
        missing = X.columns[X.isna().any()].tolist()
        raise SystemExit(
            f"Inputs for {day:%Y-%m-%d} are not published yet ({missing}). "
            "Try after 18:00 the day before."
        )
    return pd.DataFrame(
        {
            "forecast": bundle["model"].predict(X),
            "actual": rows["carbon_intensity"],
            "price_eur_mwh": rows["price_eur_mwh"],
        },
        index=rows.index,
    )


def recommend(fc: pd.DataFrame, duration: int, earliest: int, latest_end: int) -> dict:
    """Pick the lowest-carbon start hour and compare it with the other allowed slots.

    `earliest` and `latest_end` are clock hours; the returned `start` and `end` are row
    positions in `fc`. They differ on the days the clocks change (23 or 25 rows).
    """
    signal = fc["forecast"].to_numpy()
    first, last = (int(i) for i in fc.index.hour.searchsorted([earliest, latest_end]))
    start = best_start(signal, duration, first, last)
    slots = range(first, last - duration + 1)
    slot_means = [signal[s : s + duration].mean() for s in slots]
    return {
        "start": start,
        "end": start + duration,
        "forecast_g_per_kwh": signal[start : start + duration].mean(),
        "worst_g_per_kwh": max(slot_means),
        "avg_g_per_kwh": float(np.mean(slot_means)),
    }


def print_report(fc: pd.DataFrame, day: pd.Timestamp, rec: dict) -> None:
    """Print the hourly forecast as a bar chart, then the recommended window."""
    low, high = fc["forecast"].min(), fc["forecast"].max()
    print(f"\nGreenShift forecast for {day:%A %d %B %Y} (gCO2eq/kWh)\n")
    for i, (time, row) in enumerate(fc.iterrows()):
        bar = "#" * int(1 + 30 * (row.forecast - low) / max(high - low, 1))
        mark = "  <- run" if rec["start"] <= i < rec["end"] else ""
        actual = f"{row.actual:6.0f}" if pd.notna(row.actual) else "     -"
        print(f"  {time:%H:%M}  {row.forecast:6.0f}  actual {actual}  {bar}{mark}")
    clock = [*fc.index.strftime("%H:%M"), "24:00"]
    chosen, average = rec["forecast_g_per_kwh"], rec["avg_g_per_kwh"]
    saving = 100 * (average - chosen) / average
    print(
        f"\nRecommended: start {clock[rec['start']]}, finish {clock[rec['end']]} "
        f"(forecast {chosen:.0f} g/kWh, {saving:.0f}% below the average allowed slot, "
        f"worst slot {rec['worst_g_per_kwh']:.0f} g/kWh)"
    )


def main() -> None:
    """Parse the command line, forecast the day and print the recommendation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--date", type=pd.Timestamp, help="target day YYYY-MM-DD (default: tomorrow)"
    )
    parser.add_argument("--duration", type=int, default=4)
    parser.add_argument("--earliest", type=int, default=0)
    parser.add_argument("--latest-end", type=int, default=24)
    parser.add_argument(
        "--no-refresh", action="store_true", help="use the cached live file only"
    )
    args = parser.parse_args()
    try:
        check_window(args.duration, args.earliest, args.latest_end)
    except ValueError as err:
        parser.error(str(err))

    today = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
    day = args.date or today + pd.Timedelta(days=1)
    cfg = load_config()
    bundle = load_model(cfg)
    fc = forecast_day(cfg, bundle, day, refresh=not args.no_refresh)
    try:
        rec = recommend(fc, args.duration, args.earliest, args.latest_end)
    except ValueError:  # the window loses an hour when the clocks go forward
        raise SystemExit(
            f"The clocks change on {day:%Y-%m-%d}: a {args.duration} h task does "
            f"not fit between {args.earliest:02d}:00 and {args.latest_end:02d}:00."
        ) from None
    print_report(fc, day, rec)
    trained_until = pd.Timestamp(bundle["trained_until"])
    if fc.index[0] <= trained_until:
        print(
            f"Note: the saved model was trained on data up to "
            f"{trained_until:%Y-%m-%d}, including this day.\n"
            "The forecast looks more accurate than a real one; see "
            "reports/test_models.csv for fair scores."
        )


if __name__ == "__main__":
    main()
