"""Tests for the end-to-end pipeline on six weeks of synthetic data."""

import json
import pickle
import sys
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src import pipeline
from src.data.ingest import TZ
from src.features.build_features import feature_list
from src.models.forecasters import GBMForecaster

TEST_START = "2024-04-02"


@pytest.fixture
def small_cfg(cfg, synthetic, tmp_path, monkeypatch):
    """Project settings with temporary folders, short periods and a small model."""
    paths = {name: tmp_path / name for name in cfg["paths"]}
    for path in paths.values():
        path.mkdir()
    synthetic.to_csv(paths["processed_dir"] / "smard_hourly.csv")
    small = {
        **cfg,
        "paths": paths,
        "forecast": {
            **cfg["forecast"],
            "train_end": "2024-03-25",
            "test_start": TEST_START,
            "refit": "7D",
        },
        "models": {**cfg["models"], "gbm": {"max_iter": 20, "min_samples_leaf": 10}},
    }
    monkeypatch.setattr(pipeline, "load_config", lambda: small)
    monkeypatch.setitem(sys.modules, "mlflow", None)  # never log test runs to MLflow
    return small


def test_full_run_writes_every_output(small_cfg, synthetic):
    pipeline.main()
    results, figures = (
        small_cfg["paths"]["results_dir"],
        small_cfg["paths"]["figures_dir"],
    )

    assert {p.name for p in results.iterdir()} == {
        "experiments.jsonl",
        "feature_importance.csv",
        "overfitting_check.csv",
        "scheduling_results.csv",
        "test_error_by_hour.csv",
        "test_error_by_month.csv",
        "test_models.csv",
        "test_predictions.csv",
        "test_worst_days.csv",
        "validation_ablation.csv",
        "validation_models.csv",
    }
    assert len(list(figures.glob("*.png"))) == 9

    log = [json.loads(s) for s in (results / "experiments.jsonl").open()]
    stages = pd.Series([run["stage"] for run in log]).value_counts().to_dict()
    assert stages == {"validation_ablation": 3, "validation": 4, "test": 4}

    preds = pd.read_csv(results / "test_predictions.csv", index_col=0)
    expected = synthetic.loc[TEST_START:].index
    assert len(preds) == len(expected)
    assert pd.Timestamp(preds.index[0]) == expected[0]
    assert preds.notna().all(axis=None)

    sched = pd.read_csv(results / "scheduling_results.csv")
    best = sched.loc[sched.groupby("task")["kg_co2"].idxmin(), "kg_co2"]
    oracle = sched.loc[sched["strategy"] == "Perfect foresight", "kg_co2"]
    assert np.allclose(sorted(best), sorted(oracle))
    assert sched["task"].nunique() == len(small_cfg["scheduling"]["tasks"])

    with (small_cfg["paths"]["models_dir"] / "gbm_final.pkl").open("rb") as fh:
        bundle = pickle.load(fh)
    _, data = pipeline.prepare_data(small_cfg)
    assert pd.Timestamp(bundle["trained_until"]) == synthetic.index[-1]
    # the saved model must have learned from all data, the test period included
    refit = GBMForecaster(
        bundle["features"], seed=small_cfg["seed"], **small_cfg["models"]["gbm"]
    ).fit(data, data[pipeline.TARGET])
    assert np.allclose(bundle["model"].predict(data), refit.predict(data))


def test_model_and_feature_choice_ignore_the_test_period(small_cfg):
    """Wrecking every value in the test period must not change any validation score."""
    _, data = pipeline.prepare_data(small_cfg)
    wrecked = data.copy()
    wrecked.loc[TEST_START:] = -999.0
    results = small_cfg["paths"]["results_dir"]
    outcomes = []
    for table in (data, wrecked):
        ablation, features = pipeline.run_ablation(small_cfg, table)
        best_name = pipeline.compare_models(small_cfg, table, features)
        scores = pd.read_csv(results / "validation_models.csv")
        gap = pd.read_csv(results / "overfitting_check.csv")
        outcomes.append((ablation, features, best_name, scores, gap))

    clean, after = outcomes
    for i in (0, 3, 4):
        pd.testing.assert_frame_equal(clean[i], after[i])
    assert clean[1:3] == after[1:3]
    ablation, features, best_name, scores, _ = clean
    assert features == feature_list(pipeline.ABLATION[ablation["MAE"].idxmin()])
    assert best_name == scores.sort_values("MAE")["model"].iloc[0]


def test_error_analysis_uses_the_model_chosen_on_validation(small_cfg, monkeypatch):
    """The validation winner is analysed even if another model wins the test."""
    chosen = "Naive (same hour, 2 days ago)"
    monkeypatch.setattr(pipeline, "compare_models", lambda *args: chosen)
    monkeypatch.setattr(pipeline, "plots", MagicMock())
    pipeline.main()

    results = small_cfg["paths"]["results_dir"]
    test = pd.read_csv(results / "test_models.csv").set_index("model")
    assert test["MAE"].idxmin() != chosen
    preds = pd.read_csv(results / "test_predictions.csv", index_col=0)
    hours = pd.to_datetime(preds.index, utc=True).tz_convert(TZ).hour
    expected = (preds[chosen] - preds["actual"]).abs().groupby(hours).mean()
    by_hour = pd.read_csv(results / "test_error_by_hour.csv", index_col=0)["MAE"]
    assert np.allclose(by_hour, expected)


def test_analyse_errors_finds_the_worst_day(small_cfg):
    idx = pd.date_range("2024-05-30", periods=72, freq="h", tz=TZ)
    actual = pd.Series(100.0, index=idx)
    pred = actual + 1
    pred.loc["2024-05-31"] = 80.0
    by_hour = pipeline.analyse_errors(small_cfg, actual, pred)

    results = small_cfg["paths"]["results_dir"]
    worst = pd.read_csv(results / "test_worst_days.csv", index_col=0)["MAE"]
    by_month = pd.read_csv(results / "test_error_by_month.csv", index_col=0)["MAE"]
    assert worst.index[0].startswith("2024-05-31")
    assert worst.iloc[0] == 20
    assert by_month.to_dict() == {5: 10.5, 6: 1.0}
    assert np.allclose(by_hour, 22 / 3)
