"""Report figures: one function per figure, each saved as a PNG."""

from __future__ import annotations

import calendar
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.scheduling.scheduler import best_start

COLORS = {
    "actual": "#1f2d3d",
    "model": "#2a9d8f",
    "alt": "#e9c46a",
    "bad": "#e76f51",
    "grey": "#9aa5b1",
    "naive": "#8d99ae",
    "price": "#7b5ea7",
}
FUEL_COLORS = {
    "lignite": "#6b4226",
    "hard_coal": "#3d3d3d",
    "natural_gas": "#e76f51",
    "nuclear": "#b56576",
    "other_conventional": "#9aa5b1",
    "biomass": "#6a994e",
    "hydro": "#2a6f97",
    "wind_onshore": "#48cae4",
    "wind_offshore": "#0077b6",
    "solar": "#f4c430",
    "other_renewable": "#a7c957",
}
plt.rcParams.update(
    {
        "figure.dpi": 140,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    """Write the figure to disk and free its memory."""
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_intensity_history(data: pd.DataFrame, path: Path) -> None:
    """Daily and 30-day mean carbon intensity over the whole study period."""
    ci = data["carbon_intensity"]
    daily = ci.resample("D").mean()
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(daily.index, daily, lw=0.6, color=COLORS["grey"], label="Daily mean")
    ax.plot(
        daily.index,
        daily.rolling(30, center=True).mean(),
        lw=1.8,
        color=COLORS["actual"],
        label="30-day mean",
    )
    ax.axvline(
        pd.Timestamp("2023-04-15", tz=ci.index.tz), color=COLORS["bad"], ls="--", lw=1
    )
    ax.text(
        pd.Timestamp("2023-04-25", tz=ci.index.tz),
        daily.max() * 0.97,
        "Last nuclear plants\nclosed",
        fontsize=7,
        va="top",
    )
    ax.set_ylabel("gCO$_2$eq / kWh")
    ax.set_title("Carbon intensity of German electricity generation, 2021-2026")
    ax.legend(frameon=False, loc="lower left")
    _save(fig, path)


def plot_generation_mix(raw: pd.DataFrame, path: Path) -> None:
    """Monthly generation per fuel, stacked."""
    fuels = [f for f in FUEL_COLORS if f in raw.columns]
    monthly = raw[fuels].clip(lower=0).resample("MS").sum() / 1e6
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.stackplot(
        monthly.index,
        monthly.T,
        labels=[f.replace("_", " ") for f in fuels],
        colors=[FUEL_COLORS[f] for f in fuels],
        lw=0,
    )
    ax.set_ylabel("TWh per month")
    ax.set_title("Monthly generation mix (SMARD)")
    ax.legend(
        ncol=6,
        fontsize=6.5,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )
    _save(fig, path)


def plot_hour_month_heatmap(data: pd.DataFrame, path: Path) -> None:
    """Average carbon intensity by month and hour of day."""
    ci = data["carbon_intensity"]
    pivot = ci.groupby([ci.index.month, ci.index.hour]).mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 3))
    im = ax.imshow(pivot, aspect="auto", cmap="RdYlGn_r")
    ax.set_yticks(range(12), calendar.month_abbr[1:])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("Hour of day (local time)")
    ax.set_title(
        "Average carbon intensity by month and hour: solar makes midday cleanest"
    )
    fig.colorbar(im, ax=ax, label="gCO$_2$eq / kWh")
    _save(fig, path)


def plot_ablation(ablation: pd.DataFrame, path: Path) -> None:
    """Validation MAE per feature set."""
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.barh(
        ablation["features"],
        ablation["MAE"],
        color=[COLORS["grey"], COLORS["model"], COLORS["model"]],
    )
    for row, value in enumerate(ablation["MAE"]):
        ax.text(value + 0.5, row, f"{value:.1f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Walk-forward validation MAE 2025 (gCO$_2$/kWh)")
    ax.set_title("Feature ablation (gradient boosting)")
    _save(fig, path)


def plot_forecast_week(
    actual: pd.Series, preds: dict[str, pd.Series], path: Path
) -> None:
    """Every model against the actual values for one test week."""
    start = actual.index[0] + pd.Timedelta(days=21)
    week = slice(start, start + pd.Timedelta(days=7))
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(
        actual.loc[week].index,
        actual.loc[week],
        color=COLORS["actual"],
        lw=2,
        label="Actual",
    )
    styles = {
        "Naive (same hour, 2 days ago)": (COLORS["naive"], ":"),
        "Seasonal mean (7 days)": (COLORS["alt"], "--"),
        "Ridge regression": (COLORS["price"], "-"),
        "Gradient boosting": (COLORS["model"], "-"),
    }
    for name, pred in preds.items():
        color, linestyle = styles.get(name, (COLORS["grey"], "-"))
        ax.plot(
            pred.loc[week].index,
            pred.loc[week],
            color=color,
            ls=linestyle,
            lw=1.2,
            label=name,
        )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=actual.index.tz))
    ax.set_ylabel("gCO$_2$eq / kWh")
    ax.set_title("Day-ahead forecasts vs. actual, one test week")
    ax.legend(
        ncol=3,
        fontsize=7,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )
    _save(fig, path)


def plot_error_by_hour(by_hour: pd.Series, path: Path) -> None:
    """Test MAE of the best model per hour of day."""
    fig, ax = plt.subplots(figsize=(6, 2.4))
    ax.bar(by_hour.index, by_hour.values, color=COLORS["model"])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("MAE (gCO$_2$/kWh)")
    ax.set_title("Test error by hour of day (best model)")
    _save(fig, path)


def plot_importance(importance: pd.Series, path: Path) -> None:
    """The twelve most important features."""
    top = importance.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(top.index, top.values, color=COLORS["model"])
    ax.set_xlabel("Increase in MAE when the feature is shuffled (gCO$_2$/kWh)")
    ax.set_title("Permutation feature importance (test period)")
    _save(fig, path)


def _strategy_color(strategy: str) -> str:
    """Bar colour for one scheduling strategy."""
    if "Perfect" in strategy:
        return COLORS["actual"]
    if "price" in strategy:
        return COLORS["price"]
    if "boost" in strategy or "Ridge" in strategy:
        return COLORS["model"]
    return COLORS["grey"]


def plot_scheduling(sched: pd.DataFrame, path: Path) -> None:
    """CO2 saved per strategy, one panel per task."""
    shown = sched[sched["strategy"] != "Default"]
    tasks = shown["task"].unique()
    fig, axes = plt.subplots(1, len(tasks), figsize=(10, 3.2), sharey=True)
    for ax, task in zip(axes, tasks, strict=True):
        savings = shown[shown["task"] == task].set_index("strategy")
        savings = savings["saving_vs_default_%"].sort_values()
        labels = [name.replace("Forecast: ", "") for name in savings.index]
        colors = [_strategy_color(name) for name in savings.index]
        ax.barh(labels, savings.values, color=colors)
        ax.set_title(task.split(" (")[0], fontsize=9)
        ax.set_xlabel("CO$_2$ saved vs. default start (%)")
    fig.suptitle("Carbon-aware scheduling on the 2026 test period", fontweight="bold")
    _save(fig, path)


def plot_schedule_example(
    actual: pd.Series, pred: pd.Series, price: pd.Series, task: dict, path: Path
) -> None:
    """One example day: the signals and the start each strategy picks."""
    dates = actual.index.tz_localize(None).normalize()
    hours_per_day = actual.groupby(dates).count()
    full_days = hours_per_day.index[hours_per_day == 24]
    day = full_days[len(full_days) // 2]
    on_day = dates == day
    day_actual = actual[on_day].to_numpy()
    day_pred = pred[on_day].to_numpy()
    day_price = price[on_day].to_numpy()
    duration, earliest, latest_end = (
        task["duration"],
        task["earliest"],
        task["latest_end"],
    )
    choices = [
        ("Default start", task["default_start"], COLORS["bad"]),
        (
            "GreenShift choice",
            best_start(day_pred, duration, earliest, latest_end),
            COLORS["model"],
        ),
        (
            "Cheapest-price choice",
            best_start(day_price, duration, earliest, latest_end),
            COLORS["price"],
        ),
    ]
    hours = np.arange(24)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(hours, day_actual, color=COLORS["actual"], lw=2, label="Actual intensity")
    ax.plot(
        hours,
        day_pred,
        color=COLORS["model"],
        lw=1.5,
        ls="--",
        label="Forecast (made 18:00 the day before)",
    )
    ax.axvspan(
        earliest - 0.5,
        latest_end - 0.5,
        color=COLORS["grey"],
        alpha=0.12,
        label="Allowed window",
    )
    for label, start, color in choices:
        ax.plot(
            [start, start + duration - 1],
            [day_actual.min() * 0.97] * 2,
            lw=5,
            color=color,
            solid_capstyle="butt",
            label=label,
        )
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("gCO$_2$eq / kWh")
    ax.set_title(f"{task['label']}: choices on {day:%d %b %Y}")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _save(fig, path)
