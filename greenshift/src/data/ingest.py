"""Fetch -> validate -> clean -> store, for the SMARD electricity market data API.

SMARD (Bundesnetzagentur) serves every series as weekly JSON chunks:
    {base}/{filter}/{region}/index_{resolution}.json         -> list of chunk timestamps
    {base}/{filter}/{region}/{filter}_{region}_{resolution}_{ts}.json
                                                             -> [[ms_epoch, value], ...]
Raw chunks are cached under data/raw/smard/ and never modified, so a re-run
only downloads what is missing and the most recent weeks.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

TZ = "Europe/Berlin"
NUCLEAR_PHASE_OUT = pd.Timestamp("2023-04-16", tz=TZ)
# values arrive late: cache a weekly chunk only once its week has been over for 7 days
CACHE_MIN_AGE = pd.Timedelta(days=14)


class DataValidationError(ValueError):
    """Raised when downloaded data does not meet the expectations below."""


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file, so an interrupted run never leaves half a file."""
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def _get_json(url: str, cache: Path | None, pause: float, retries: int = 4) -> dict:
    """Return the JSON at url, from the cache if present, retrying failed requests."""
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            break
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    time.sleep(pause)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(cache, json.dumps(data))
    return data


def fetch_series(cfg: dict, filter_id: int) -> pd.Series:
    """Download every weekly chunk of one SMARD series that overlaps the study
    period."""
    s = cfg["smard"]
    base, region, res = s["base_url"], s["region"], s["resolution"]
    start = pd.Timestamp(s["start"], tz=TZ)
    end = pd.Timestamp(s["end"], tz=TZ)
    index = _get_json(
        f"{base}/{filter_id}/{region}/index_{res}.json", None, s["request_pause_s"]
    )
    chunks = [
        t
        for t in index["timestamps"]
        if start - pd.Timedelta(days=8) <= pd.Timestamp(t, unit="ms", tz="UTC") < end
    ]
    newest_to_cache = pd.Timestamp.now(tz="UTC") - CACHE_MIN_AGE
    raw_dir = cfg["paths"]["raw_dir"] / "smard" / str(filter_id)

    def get_chunk(ts: int) -> list[list]:
        url = f"{base}/{filter_id}/{region}/{filter_id}_{region}_{res}_{ts}.json"
        is_final = pd.Timestamp(ts, unit="ms", tz="UTC") <= newest_to_cache
        cache = raw_dir / f"{ts}.json" if is_final else None
        return _get_json(url, cache, s["request_pause_s"])["series"]

    with ThreadPoolExecutor(max_workers=s.get("workers", 4)) as pool:
        points = [p for chunk in pool.map(get_chunk, chunks) for p in chunk]
    ser = pd.Series({p[0]: p[1] for p in points}, dtype="float64")
    ser.index = pd.to_datetime(ser.index, unit="ms", utc=True).tz_convert(TZ)
    return ser.sort_index().loc[start : end - pd.Timedelta(hours=1)]


def download_all(cfg: dict) -> pd.DataFrame:
    """Download every configured SMARD series into one table, a column per series."""
    s = cfg["smard"]
    groups = {**s["generation"], **s["actual_other"], **s["day_ahead"]}
    cols = {}
    for fid, name in groups.items():
        print(f"  fetching {name:<20} (SMARD filter {fid})", flush=True)
        cols[name] = fetch_series(cfg, int(fid))
    return pd.DataFrame(cols)


def validate(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Stop the pipeline loudly if the data cannot be trusted."""
    s = cfg["smard"]
    expected = [
        *s["generation"].values(),
        *s["actual_other"].values(),
        *s["day_ahead"].values(),
    ]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    if df.index.duplicated().any():
        raise DataValidationError("duplicate timestamps")
    hours = pd.date_range(s["start"], s["end"], freq="h", tz=TZ, inclusive="left")
    if len(df) < 0.99 * len(hours):
        raise DataValidationError(f"only {len(df)} of {len(hours)} hours present")
    gen = df[list(s["generation"].values())]
    if (gen.drop(columns="pumped_storage") < 0).any().any():
        raise DataValidationError("negative generation values")
    share_missing = df[expected].isna().mean()
    bad = share_missing[share_missing > 0.02].drop("nuclear", errors="ignore")
    if len(bad):
        raise DataValidationError(f"too many gaps: {bad.round(3).to_dict()}")
    return df


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Explicit missing-value rules:
    - nuclear after the phase-out (15 Apr 2023) is 'not applicable' -> 0 MWh
    - gaps of up to 3 hours are reporting gaps -> linear interpolation
    - longer gaps stay NaN; days containing them are dropped by the feature step
    """
    out = df.copy()
    hours = pd.date_range(
        cfg["smard"]["start"], cfg["smard"]["end"], freq="h", tz=TZ, inclusive="left"
    )
    out = out.reindex(hours)
    after_phase_out = out.index >= NUCLEAR_PHASE_OUT
    out.loc[after_phase_out, "nuclear"] = out.loc[after_phase_out, "nuclear"].fillna(0)
    out = out.interpolate(limit=3, limit_area="inside")
    out.index.name = "timestamp"
    return out


def load_dataset(
    cfg: dict, refresh: bool = False, filename: str = "smard_hourly.csv"
) -> pd.DataFrame:
    """Return the cleaned hourly table, building it if needed
    (data/processed/<filename>)."""
    path = cfg["paths"]["processed_dir"] / filename
    if path.exists() and not refresh:
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
        return df
    df = clean(validate(download_all(cfg), cfg), cfg)
    _write_atomic(path, df.to_csv())
    return df


if __name__ == "__main__":
    from src.config import load_config

    data = load_dataset(load_config(), refresh=True)
    print(data.describe().T.round(1))
