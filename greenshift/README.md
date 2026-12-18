# GreenShift: forecasting Germany's grid carbon intensity to schedule flexible electricity use

**Module:** M516 Business Project in Big Data & AI (Gisma University of Applied Sciences), topic *AI for Sustainability*
**Author:** Kasparaju Tejaswi (GH1050598)· **Video demo:** <VIDEO URL>

Every kWh drawn from the German grid carries a different CO2 cost depending on the hour: in 2026 the
average day swung by about 283 gCO2eq/kWh between its cleanest and dirtiest hour. GreenShift forecasts, at 18:00 each
day, the carbon intensity of every hour of the next day and tells the owner of a flexible load (EV charging,
an industrial batch process, a data-centre job) when to run it.

## Results (held-back test period, Jan to Nov 2026)

| Model | MAE (gCO2/kWh) | RMSE | MAPE | within-day rank corr. |
|---|---|---|---|---|
| Naive (same hour, 2 days ago) | 104.8 | 137.8 | 34.2% | 0.66 |
| Seasonal mean (7 days) | 97.7 | 126.3 | 33.6% | 0.70 |
| Ridge regression | 34.9 | 45.1 | 13.2% | 0.94 |
| **Gradient boosting** | **24.4** | **31.0** | **8.4%** | **0.94** |

Carbon-aware scheduling with the gradient-boosting forecast, scored on *actual* emissions over 331 days:

| Flexible task | CO2 saved vs. default start | Share of perfect-foresight saving | Cheapest-price rule |
|---|---|---|---|
| EV charging overnight (4 h between 00:00 and 08:00) | 4.5% | 93% | 1.7% |
| Industrial batch (4 h between 06:00 and 22:00, 1 MW) | 36.6% | 99% | 36.0% |
| Any-time job (3 h, 100 kW) | 15.6% | 95% | 11.8% |

## Project structure

```
greenshift/
├── config.yaml              project settings: paths, SMARD ids, emission factors, split dates, hyper-parameters, tasks
├── requirements.txt         pinned library versions
├── data/                    raw (API cache, not in Git) and processed data, see data/README.md
├── notebooks/               01_data_exploration.ipynb
├── src/
│   ├── config.py            loads config.yaml
│   ├── data/ingest.py       fetch -> validate -> clean -> store
│   ├── features/            carbon-intensity target and leakage-safe features
│   ├── models/              forecasters (2 baselines, ridge, gradient boosting) and walk-forward validation
│   ├── evaluation/          MAE, RMSE, MAPE, within-day rank correlation
│   ├── scheduling/          lowest-carbon window optimiser and simulation
│   ├── visualization/       report figures
│   ├── pipeline.py          end-to-end experiment
│   └── recommend.py         CLI application: tomorrow's best window, from live SMARD data
├── app/dashboard.py         Streamlit dashboard
├── models/                  trained model (gbm_final.pkl)
├── reports/                 result tables, experiment log, figures
├── docs/                    architecture and flow diagrams (Graphviz), demo video plan
└── tests/                   32 pytest tests: data validation, leakage, walk-forward, scheduler, command line, pipeline
```

## How to run

Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                      # 32 tests, no network needed
python -m src.pipeline                   # full experiment (~2 min; downloads data on first run, ~10 min)
python -m src.recommend --duration 4 --earliest 0 --latest-end 8   # tomorrow's cleanest 4 h overnight (after 18:00)
python -m src.recommend --date 2026-12-15 --no-refresh             # replay a past day from the live file saved by the command above
streamlit run app/dashboard.py           # interactive dashboard on the 2026 test period
```

The saved model is trained on all data up to 30 November 2026. Replaying a day before that date looks more accurate than a
real forecast, and the command says so; the fair scores are the test results above.

`python -m src.data.ingest` rebuilds `data/processed/smard_hourly.csv` from the API on its own.
If `mlflow` is installed, every run in the pipeline is also logged to MLflow; otherwise runs go to
`reports/experiments.jsonl`.

## Method in brief

1. **Data:** 20 hourly SMARD series, 2021-01-01 to 2026-11-30 (51,840 hours). Validation stops the pipeline on missing
   columns, duplicate or missing hours, negative generation or more than 2% gaps.
2. **Target:** generation-weighted life-cycle carbon intensity, sum(generation x emission factor) / sum(generation),
   using IPCC AR5 median factors (lignite, other conventional and other renewables are assumptions, see `config.yaml`).
3. **Features:** only what is known at 18:00 the day before: TSO day-ahead wind, solar, other-generation and load forecasts,
   the day-ahead price, intensity observed up to 18:00, and calendar variables. A unit test checks that no future data leaks in.
4. **Validation:** expanding-window walk-forward with a monthly refit over 2025, used for every decision
   (feature groups, model choice). 2026 is touched once, for the final scores.
5. **Scheduling:** the same optimiser is fed each forecast, the day-ahead price and perfect foresight. Each schedule is
   scored on the actual intensity.

## Data and licences

SMARD Strommarktdaten, Bundesnetzagentur (CC BY 4.0): https://www.smard.de/home/downloadcenter/download-marktdaten
