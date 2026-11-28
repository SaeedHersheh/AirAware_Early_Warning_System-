"""Export the whole dataset the models work with into one zip, with a README (28 Nov 2026).

    python checks/export_dataset.py   ->  AirAware_dataset_<date>.zip (project folder)

Contents (all times UTC unless the column says local; PM2.5 in ug/m3):
  1_raw_readings.csv          every 15-minute AirAware reading (all stations)
  2_stations.csv              sensor ids, names, positions
  3_weather_hourly.csv        outdoor weather per sensor per hour (Open-Meteo history)
  4_hourly_table.csv          what the models start from: one row per sensor-hour, PM2.5 average,
                              wind (km/h fixed to m/s), weather, CAMS PM2.5 and dust, 925 hPa temperature
  5_model_inputs_3h.csv       the predictor's table for 3 hours ahead: every input it reads (card
                              pushes, trend, other sensors, night lid, CAMS) + the real answer
  6_guesses_november.csv      every hourly guess (1-6 h ahead) of the November test
  7_guesses_october.csv       the same for the October (swapped) test
  8_guesses_27nov.csv         the same for the live-day test of 27 November
  9_two_warnings_messages.csv the warnings the system would have sent in November
  README.md                   this description, column by column
Not included on purpose: the EQA pollution-source files (not public data).
"""
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.services import storage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / f"AirAware_dataset_{date.today():%Y-%m-%d}.zip"

README = """# AirAware dataset (exported {today})

Everything the AirAware warning models were built and tested with. Times are UTC unless a
column name says `local` (Palestine time). PM2.5 in ug/m3. Wind speed in m/s.

| File | What it is | Source |
|---|---|---|
| 1_raw_readings.csv | Every 15-minute reading of every AirAware station (PM2.5, wind speed, wind direction, inside-box temperature and humidity). NOTE: wind speed was stored in km/h until 2026-09-08 13:00 UTC and in m/s after; this raw file is as stored. | AirAware API (our backend) |
| 2_stations.csv | Station id, name, latitude, longitude | AirAware |
| 3_weather_hourly.csv | Outdoor relative humidity (%), temperature (C), dew point (C), wind speed (km/h), boundary layer height = mixing height (m) per sensor per hour | Open-Meteo Historical Forecast API |
| 4_hourly_table.csv | One row per sensor per hour (an hour needs 2 of its 4 readings): pm = PM2.5 average; speed (m/s, km/h fixed); wind_from (degrees, vector average); humidity, temperature, mixing_height (outdoor); cams_pm25, cams_dust (CAMS regional model); temp_925 (C at ~750 m) | built by core/factors.py + pipelines/final_test.with_outside_data |
| 5_model_inputs_3h.csv | The predictor's table, 3 hours ahead. One row per sensor per hour ("issued"): pm_now, trends (change_1h, now_vs_3d, now_vs_day...), others_vs_usual, upwind_dirty, mixing_later, inversion, ventilation, calm_hours_6h, temp_drop, cams_change, cams_dust, the card pushes for the target hour (card ...), target_hour, and the real answer pm_later. Card pushes here come from a pattern finder learned on ALL data (for description only; the tests learned only on the past). | core/predictor_table.py |
| 6_guesses_november.csv | Every hourly guess of the November test (models learned before 30 Oct): from_utc = newest hour used, ahead = hours ahead (1-6), target_utc, guess, pm_now, pm_later (real) | run.py quarter-test |
| 7_guesses_october.csv | The same for the October test (models learned on everything except October, 3-day gaps) | run.py quarter-swap-test |
| 8_guesses_27nov.csv | The same for the live-day test of 27 Nov 2026 (models learned on all days before), with corrector, analog, formula and card columns | run.py quarter-day-test 2026-11-27 |
| 9_two_warnings_messages.csv | The spike and exposure messages the system would have sent in November (English and Arabic) | run.py two-warnings-test |

Rules used: spike warning = any of the next 3 hours guessed >= 35; exposure warning = the
quarter's 6-hour average (measured hours + guesses) >= 30. Quarters: 00-06, 06-12, 12-18, 18-24 local.
Not included: the EQA pollution-source maps (not public).
"""


def main() -> None:
    stations = storage.load_stations()
    readings = storage.load_readings()
    weather_frames = []
    for sid in stations["sensor_id"]:
        p = config.DATA_DIR / "openmeteo_weather" / f"sensor_{sid}.json"
        if p.exists():
            h = json.loads(p.read_text())["hourly"]
            weather_frames.append(pd.DataFrame(h).rename(columns={"time": "hour_utc"}).assign(sensor_id=sid))
    weather = pd.concat(weather_frames, ignore_index=True)
    hourly = with_outside_data(factors.build(readings, storage.load_outdoor_weather(ALL_SENSORS), ALL_SENSORS, start=None),
                               stations.set_index("sensor_id"))
    pushes = PatternFinder().fit(hourly).weigh(hourly)
    model3 = predictor_table.build(hourly, pushes, stations, ahead=3)

    parts = config.RESULTS_DIR / "quarter_test_parts"
    files = {
        "1_raw_readings.csv": readings, "2_stations.csv": stations, "3_weather_hourly.csv": weather,
        "4_hourly_table.csv": hourly.drop(columns=["hr_sin", "hr_cos", "wd_sin", "wd_cos"], errors="ignore"),
        "5_model_inputs_3h.csv": model3,
        "6_guesses_november.csv": pd.read_pickle(parts / "v1_test.pkl"),
        "7_guesses_october.csv": pd.read_pickle(parts / "swap_october.pkl"),
    }
    day = config.RESULTS_DIR / "day_parts" / "day_2026-11-27.pkl"
    if day.exists():
        files["8_guesses_27nov.csv"] = pd.read_pickle(day)
    msg = config.RESULTS_DIR / "two_warnings_messages.csv"
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in files.items():
            z.writestr(name, df.to_csv(index=False))
            print(f"{name}: {len(df):,} rows")
        if msg.exists():
            z.write(msg, "9_two_warnings_messages.csv")
        z.writestr("README.md", README.format(today=date.today()))
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
