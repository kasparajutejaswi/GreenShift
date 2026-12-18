"""End-to-end pipeline: python -m src.pipeline

1. ingest SMARD data (cached), validate, clean
2. compute hourly carbon intensity and leakage-safe features
3. 2025 walk-forward validation: feature-group ablation, model comparison,
   overfitting check
4. held-back 2026 test period: final scores, error analysis
5. carbon-aware scheduling simulation on the test period
6. results tables, experiment log, figures and the trained model
"""

from __future__ import annotations

import json
import pickle
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import load_config
from src.data.ingest import load_dataset
from src.evaluation.metrics import mae, score_all
from src.features.build_features import FEATURE_GROUPS, build_features, feature_list
from src.models.forecasters import GBMForecaster, build_models
from src.models.validation import walk_forward
from src.scheduling.scheduler import simulate, summarise
from src.visualization import plots

TARGET = "carbon_intensity"
ABLATION = [
    ["calendar", "history"],
    ["calendar", "history", "day_ahead_gen"],
    ["calendar", "history", "day_ahead_gen", "price"],
]


def log_run(cfg: dict, record: dict) -> None:
    """Append one experiment to reports/experiments.jsonl; mirror it to MLflow when
    installed."""
    record = {"timestamp": datetime.now(UTC).isoformat(timespec="seconds"), **record}
    log_path = cfg["paths"]["results_dir"] / "experiments.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=float) + "\n")
    try:
        import mlflow
    except ImportError:
        return
    params = {k: str(v) for k, v in record.items() if isinstance(v, (str, list))}
    metrics = {
        k: v
        for k, v in record.items()
        if isinstance(v, (int, float)) and np.isfinite(v)
    }
    mlflow.set_experiment("greenshift")
    with mlflow.start_run(run_name=f"{record['stage']}|{record['model']}"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def prepare_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the cleaned hourly table and the model-ready feature table."""
    raw = load_dataset(cfg)
    data = build_features(raw, cfg)
    data = data.dropna(subset=[TARGET, *feature_list(list(FEATURE_GROUPS))])
    # warm-up for lag features
    data = data[data.index >= data.index[0] + pd.Timedelta(days=9)]
    first, last = data.index[0], data.index[-1]
    print(f"    {len(data):,} usable hours, {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    return raw, data


def evaluate(
    cfg: dict, model, data: pd.DataFrame, start: str, end: str, **labels: str
) -> tuple[pd.Series, dict]:
    """Walk-forward one model over [start, end), then score and log the run."""
    pred = walk_forward(model, data, TARGET, start, end, cfg["forecast"]["refit"])
    scores = score_all(data.loc[pred.index, TARGET], pred)
    stage = labels.pop("stage")
    record = {"stage": stage, "model": model.name, **labels, **scores}
    log_run(cfg, record)
    return pred, record


def run_ablation(cfg: dict, data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compare feature groups on 2025; return the scores and the best feature list."""
    train_end, val_end = cfg["forecast"]["train_end"], cfg["forecast"]["test_start"]
    before_test = data[data.index < val_end]
    records = []
    for groups in ABLATION:
        model = GBMForecaster(
            feature_list(groups), seed=cfg["seed"], **cfg["models"]["gbm"]
        )
        _, record = evaluate(
            cfg,
            model,
            before_test,
            train_end,
            val_end,
            stage="validation_ablation",
            features=" + ".join(groups),
        )
        records.append(record)
    ablation = pd.DataFrame(records)
    ablation.to_csv(
        cfg["paths"]["results_dir"] / "validation_ablation.csv", index=False
    )
    best_groups = ABLATION[int(ablation["MAE"].idxmin())]
    shown = ablation[["features", "MAE", "daily_rank_corr"]]
    print(shown.round(3).to_string(index=False))
    print(f"    chosen feature set: {' + '.join(best_groups)}")
    return ablation, feature_list(best_groups)


def compare_models(cfg: dict, data: pd.DataFrame, features: list[str]) -> str:
    """Score every model on 2025, check overfitting; return the best model's name."""
    results_dir = cfg["paths"]["results_dir"]
    train_end, val_end = cfg["forecast"]["train_end"], cfg["forecast"]["test_start"]
    before_test = data[data.index < val_end]
    records = [
        evaluate(cfg, model, before_test, train_end, val_end, stage="validation")[1]
        for model in build_models(cfg, features)
    ]
    val = pd.DataFrame(records)
    val.to_csv(results_dir / "validation_models.csv", index=False)

    train = data[data.index < train_end]
    valid = data[(data.index >= train_end) & (data.index < val_end)]
    gap_rows = []
    for model in build_models(cfg, features)[2:]:
        model.fit(train, train[TARGET])
        gap_rows.append(
            {
                "model": model.name,
                "train_MAE": mae(train[TARGET], model.predict(train)),
                "validation_MAE_static": mae(valid[TARGET], model.predict(valid)),
            }
        )
    gap = pd.DataFrame(gap_rows)
    gap.to_csv(results_dir / "overfitting_check.csv", index=False)
    shown = val[["model", "MAE", "RMSE", "daily_rank_corr"]]
    print(shown.round(3).to_string(index=False))
    print(gap.round(2).to_string(index=False))
    return val.loc[val["MAE"].idxmin(), "model"]


def run_test(
    cfg: dict, data: pd.DataFrame, features: list[str]
) -> dict[str, pd.Series]:
    """Score every model on the held-back test period; return their predictions."""
    test_start = cfg["forecast"]["test_start"]
    test_end = str((data.index[-1] + pd.Timedelta(hours=1)).tz_localize(None))
    preds, records = {}, []
    for model in build_models(cfg, features):
        preds[model.name], record = evaluate(
            cfg, model, data, test_start, test_end, stage="test"
        )
        records.append(record)
    test = pd.DataFrame(records)
    test.to_csv(cfg["paths"]["results_dir"] / "test_models.csv", index=False)
    shown = test[["model", "MAE", "RMSE", "MAPE_%", "daily_rank_corr"]]
    print(shown.round(3).to_string(index=False))
    return preds


def analyse_errors(cfg: dict, actual: pd.Series, pred: pd.Series) -> pd.Series:
    """Write test error by hour, month and worst day; return the error by hour."""
    results_dir = cfg["paths"]["results_dir"]
    abs_err = (pred - actual).abs()
    by_hour = abs_err.groupby(abs_err.index.hour).mean()
    by_month = abs_err.groupby(abs_err.index.month).mean()
    by_day = abs_err.groupby(abs_err.index.tz_localize(None).normalize()).mean()
    worst_days = by_day.sort_values(ascending=False).head(10)
    pd.DataFrame({"MAE": by_hour}).to_csv(results_dir / "test_error_by_hour.csv")
    pd.DataFrame({"MAE": by_month}).to_csv(results_dir / "test_error_by_month.csv")
    worst_days.to_csv(results_dir / "test_worst_days.csv", header=["MAE"])
    return by_hour


def run_scheduling(
    cfg: dict, actual: pd.Series, preds: dict[str, pd.Series], price: pd.Series
) -> pd.DataFrame:
    """Simulate every configured task under each signal; return the savings table."""
    signals = {f"Forecast: {name}": pred for name, pred in preds.items()}
    signals["Cheapest price (dynamic tariff)"] = price
    summaries = []
    for task in cfg["scheduling"]["tasks"].values():
        sim = simulate(actual, signals, task)
        summary = summarise(sim).reset_index(names="strategy")
        summary.insert(0, "task", task["label"])
        summary["days"] = len(sim)
        summaries.append(summary)
    sched = pd.concat(summaries)
    sched.to_csv(cfg["paths"]["results_dir"] / "scheduling_results.csv", index=False)
    print(sched.round(1).to_string(index=False))
    return sched


def train_final_model(cfg: dict, data: pd.DataFrame, features: list[str]) -> pd.Series:
    """Save the deployed model; return out-of-sample permutation importance."""
    seed, params = cfg["seed"], cfg["models"]["gbm"]
    test_start = cfg["forecast"]["test_start"]
    # importance is measured out of sample: model trained before the test period
    history = data[data.index < test_start]
    pre_test = GBMForecaster(features, seed=seed, **params)
    pre_test.fit(history, history[TARGET])
    # the deployed model (used by src.recommend and the dashboard) learns from all
    # available data
    final = GBMForecaster(features, seed=seed, **params).fit(data, data[TARGET])
    bundle = {
        "model": final,
        "features": features,
        "trained_until": str(data.index[-1]),
    }
    with (cfg["paths"]["models_dir"] / "gbm_final.pkl").open("wb") as fh:
        pickle.dump(bundle, fh)

    test = data[data.index >= test_start]
    sample = test.sample(min(4000, len(test)), random_state=seed)
    result = permutation_importance(
        pre_test.model,
        sample[features],
        sample[TARGET],
        n_repeats=5,
        random_state=seed,
        scoring="neg_mean_absolute_error",
    )
    importance = pd.Series(result.importances_mean, index=features)
    importance = importance.sort_values(ascending=False)
    importance.to_csv(
        cfg["paths"]["results_dir"] / "feature_importance.csv", header=["MAE_increase"]
    )
    return importance


def main() -> None:
    """Run all six stages and write every table, figure and the final model."""
    cfg = load_config()
    np.random.seed(cfg["seed"])
    results_dir, figures_dir = cfg["paths"]["results_dir"], cfg["paths"]["figures_dir"]
    (results_dir / "experiments.jsonl").unlink(missing_ok=True)

    print("1/6 data")
    raw, data = prepare_data(cfg)

    print("2/6 validation 2025: feature ablation (gradient boosting)")
    ablation, features = run_ablation(cfg, data)

    print("3/6 validation 2025: model comparison and overfitting check")
    best_name = compare_models(cfg, data, features)

    print("4/6 held-back test period")
    preds = run_test(cfg, data, features)
    best_pred = preds[best_name]
    actual = data.loc[best_pred.index, TARGET]
    price = data.loc[best_pred.index, "price_eur_mwh"]
    test_table = pd.DataFrame({"actual": actual, **preds, "price_eur_mwh": price})
    test_table.to_csv(results_dir / "test_predictions.csv")
    by_hour = analyse_errors(cfg, actual, best_pred)

    print("5/6 carbon-aware scheduling on the test period")
    sched = run_scheduling(cfg, actual, preds, price)

    print("6/6 final model, importance, figures")
    importance = train_final_model(cfg, data, features)
    plots.plot_intensity_history(data, figures_dir / "01_carbon_intensity_history.png")
    plots.plot_generation_mix(raw, figures_dir / "02_generation_mix.png")
    plots.plot_hour_month_heatmap(data, figures_dir / "03_hour_month_profile.png")
    plots.plot_ablation(ablation, figures_dir / "04_feature_ablation.png")
    plots.plot_forecast_week(actual, preds, figures_dir / "05_forecast_week.png")
    plots.plot_error_by_hour(by_hour, figures_dir / "06_error_by_hour.png")
    plots.plot_importance(importance, figures_dir / "07_feature_importance.png")
    plots.plot_schedule_example(
        actual,
        best_pred,
        price,
        cfg["scheduling"]["tasks"]["ev_overnight"],
        figures_dir / "08_schedule_example.png",
    )
    plots.plot_scheduling(sched, figures_dir / "09_scheduling_savings.png")
    print("done: results in reports/, figures in reports/figures/")


if __name__ == "__main__":
    main()
