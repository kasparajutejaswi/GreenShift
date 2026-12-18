"""Tests for data validation and cleaning."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import ingest
from src.data.ingest import DataValidationError, _write_atomic, clean, validate


def _cfg_for(cfg, df):
    c = dict(cfg)
    c["smard"] = {
        **cfg["smard"],
        "start": str(df.index[0].date()),
        "end": str((df.index[-1] + pd.Timedelta(hours=1)).date()),
    }
    return c


def test_validate_accepts_good_data(cfg, synthetic):
    assert validate(synthetic, _cfg_for(cfg, synthetic)) is synthetic


def test_validate_rejects_missing_column(cfg, synthetic):
    with pytest.raises(DataValidationError, match="missing columns"):
        validate(synthetic.drop(columns="solar"), _cfg_for(cfg, synthetic))


def test_validate_rejects_negative_generation(cfg, synthetic):
    bad = synthetic.copy()
    bad.iloc[5, bad.columns.get_loc("lignite")] = -10
    with pytest.raises(DataValidationError, match="negative"):
        validate(bad, _cfg_for(cfg, synthetic))


def test_clean_interpolates_short_gaps_only(cfg, synthetic):
    df = synthetic.copy()
    df.iloc[10:12, df.columns.get_loc("solar")] = np.nan  # 2 h gap -> filled
    df.iloc[100:110, df.columns.get_loc("biomass")] = np.nan  # 10 h gap -> kept
    out = clean(df, _cfg_for(cfg, synthetic))
    assert out["solar"].iloc[10:12].notna().all()
    assert out["biomass"].iloc[100:110].isna().sum() > 0


def test_interrupted_write_keeps_the_old_file(tmp_path, monkeypatch):
    target = tmp_path / "chunk.json"
    _write_atomic(target, "old")
    write_text = Path.write_text

    def interrupted(self, text, **kwargs):
        write_text(self, text[:3], **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _write_atomic(target, "new content")
    assert target.read_text() == "old"


def test_late_values_of_a_finished_week_are_picked_up(cfg, tmp_path, monkeypatch):
    """Last week's final hour is published late; an old week is downloaded only once."""
    monday = pd.Timestamp.now(tz=ingest.TZ).normalize()
    monday -= pd.Timedelta(days=monday.day_of_week)
    old, last_week, this_week = (
        int((monday - pd.DateOffset(weeks=n)).timestamp() * 1000) for n in (5, 1, 0)
    )
    published = {old: 1.0, last_week: None, this_week: 3.0}
    chunk_requests = []

    def fake_get_json(url, cache, pause):
        if "index_" in url:
            return {"timestamps": list(published)}
        if cache is not None and cache.exists():
            return json.loads(cache.read_text())
        ts = int(url.rsplit("_", 1)[1].removesuffix(".json"))
        chunk_requests.append(ts)
        data = {"series": [[ts, published[ts]]]}
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
        return data

    monkeypatch.setattr(ingest, "_get_json", fake_get_json)
    start = str((monday - pd.DateOffset(weeks=6)).date())
    end = str((monday + pd.DateOffset(weeks=1)).date())
    test_cfg = {
        **cfg,
        "paths": {**cfg["paths"], "raw_dir": tmp_path},
        "smard": {**cfg["smard"], "start": start, "end": end},
    }
    first = ingest.fetch_series(test_cfg, 1223)
    published[last_week] = 2.0
    second = ingest.fetch_series(test_cfg, 1223)

    assert first.isna().tolist() == [False, True, False]
    assert second.tolist() == [1.0, 2.0, 3.0]
    assert chunk_requests.count(old) == 1
