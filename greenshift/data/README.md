# Data

| Folder | Content | In Git? |
|---|---|---|
| `raw/smard/<filter_id>/<week_ms>.json` | Untouched weekly JSON chunks from the SMARD API (cache) | No, re-downloaded by `python -m src.data.ingest` |
| `processed/smard_hourly.csv` | Cleaned hourly table, 1 Jan 2021 to 30 Nov 2026, 51,840 rows x 20 columns | Yes |

**Source:** SMARD Strommarktdaten, Bundesnetzagentur, https://www.smard.de/home/downloadcenter/download-marktdaten
(API used: `https://www.smard.de/app/chart_data/{filter}/DE/index_hour.json`). Licence: CC BY 4.0.

Columns: actual net generation per fuel (MWh), grid load, the TSOs' day-ahead forecasts of
wind onshore/offshore, solar, other and total generation and of load, and the DE-LU day-ahead price (EUR/MWh).
Filter ids are listed in `config.yaml`.
