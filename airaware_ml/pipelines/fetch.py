"""fetch — download all AirAware history into data/readings.csv.

Always pulls the full history (from HISTORY_START to today) so the file is one
consistent snapshot. Takes about a minute.
"""
from datetime import date

import config
from airaware_ml.services import storage
from airaware_ml.services.airaware_api import AirAwareApiService


def run() -> None:
    start = date.fromisoformat(config.HISTORY_START)
    readings = AirAwareApiService().fetch_readings(start, date.today())
    storage.save_readings(readings)
    print(f"Saved {len(readings):,} readings from {readings.sensor_id.nunique()} stations "
          f"({readings.ts.min():%d %b} - {readings.ts.max():%d %b %H:%M}) to {config.READINGS_FILE.name}")
