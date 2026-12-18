"""GreenShift dashboard:  streamlit run app/dashboard.py

Browse the out-of-sample 2026 test forecasts, see which hours GreenShift
recommends for a flexible task, and how much CO2 that saves.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.scheduling.scheduler import best_start, simulate, summarise  # noqa: E402

st.set_page_config(page_title="GreenShift", layout="wide")
cfg = load_config()


@st.cache_data
def load_predictions() -> pd.DataFrame:
    """Load the saved test-period predictions with a local-time index."""
    df = pd.read_csv(ROOT / "reports" / "test_predictions.csv", index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Berlin")
    return df


preds = load_predictions()
models = [c for c in preds.columns if c not in ("actual", "price_eur_mwh")]

st.title("GreenShift: when is German electricity cleanest tomorrow?")
st.caption(
    "Day-ahead carbon-intensity forecasts (issued 18:00 the day before) on the "
    "held-back 2026 test period. Data: SMARD / Bundesnetzagentur."
)

with st.sidebar:
    st.header("Flexible task")
    tasks = cfg["scheduling"]["tasks"]
    key = st.selectbox("Preset", list(tasks), format_func=lambda k: tasks[k]["label"])
    task = dict(tasks[key])
    task["duration"] = st.slider("Duration (hours)", 1, 8, task["duration"])
    task["earliest"], task["latest_end"] = st.slider(
        "Allowed window", 0, 24, (task["earliest"], task["latest_end"])
    )
    task["default_start"] = min(
        max(task["default_start"], task["earliest"]),
        task["latest_end"] - task["duration"],
    )
    task["power_kw"] = st.number_input("Power (kW)", 1, 100000, task["power_kw"])
    default_model = "Gradient boosting"
    model = st.selectbox(
        "Forecast model",
        models,
        index=models.index(default_model) if default_model in models else 0,
    )

hours_per_day = preds.groupby(preds.index.date).size()
days = sorted(hours_per_day.index[hours_per_day == 24])
day = st.select_slider("Day", options=days, value=days[len(days) // 2])
day_preds = preds[preds.index.date == day]

duration = task["duration"]
window = (duration, task["earliest"], task["latest_end"])
if task["latest_end"] - task["earliest"] < duration:
    st.error("The allowed window is shorter than the task.")
    st.stop()

forecast_start = best_start(day_preds[model].to_numpy(), *window)
price_start = best_start(day_preds["price_eur_mwh"].to_numpy(), *window)
actual = day_preds["actual"].to_numpy()


def emissions_kg(start: int) -> float:
    """Actual CO2 in kg if the task starts at the given hour of the chosen day."""
    return actual[start : start + duration].sum() * task["power_kw"] / 1000


default_kg = emissions_kg(task["default_start"])
greenshift_kg = emissions_kg(forecast_start)
change = 100 * (greenshift_kg - default_kg) / default_kg

col_start, col_default, col_greenshift, col_price = st.columns(4)
col_start.metric("Recommended start", f"{forecast_start:02d}:00")
col_default.metric("CO2 at default start", f"{default_kg:,.0f} kg")
col_greenshift.metric(
    "CO2 with GreenShift",
    f"{greenshift_kg:,.0f} kg",
    f"{change:.0f}%",
    delta_color="inverse",
)
col_price.metric("CO2 if cheapest hours", f"{emissions_kg(price_start):,.0f} kg")

chart = pd.DataFrame(
    {"Actual": actual, f"Forecast ({model})": day_preds[model].to_numpy()},
    index=[f"{h:02d}" for h in range(24)],
)
st.line_chart(chart, y_label="gCO2eq/kWh", x_label="hour")
st.write(
    f"Run window: **{forecast_start:02d}:00 to {forecast_start + duration:02d}:00**. "
    f"Cheapest-price window: {price_start:02d}:00 to {price_start + duration:02d}:00."
)

st.subheader("Whole test period")
signals = {
    f"Forecast: {model}": preds[model],
    "Cheapest price": preds["price_eur_mwh"],
}
sim = simulate(preds["actual"], signals, task)
st.dataframe(summarise(sim).style.format("{:,.1f}"))
st.caption(
    f"{len(sim)} days. Savings are measured on actual carbon intensity, "
    "not on the forecast."
)
