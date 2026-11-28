"""update-weather — download the outdoor weather history again, up to today (27 Nov 2026).

Refreshes data/openmeteo_weather/sensor_<id>.json (outdoor humidity, temperature, dew point,
wind, mixing height) from Open-Meteo's historical-forecast archive at every sensor, from the
first day already in the file to today. The old file is kept as .bak until the new one is saved.
"""
import json
from datetime import date

import requests

import config
from airaware_ml.services import storage

FIELDS = "relative_humidity_2m,temperature_2m,dew_point_2m,wind_speed_10m,boundary_layer_height"


def run() -> None:
    folder = config.DATA_DIR / "openmeteo_weather"
    for _, s in storage.load_stations().iterrows():
        path = folder / f"sensor_{s['sensor_id']}.json"
        if not path.exists():
            continue
        old = json.loads(path.read_text())
        start = old["hourly"]["time"][0][:10]
        body = requests.get(config.OPEN_METEO_HISTORICAL_FORECAST_URL, timeout=120, params={
            "latitude": old["latitude"], "longitude": old["longitude"], "hourly": FIELDS,
            "start_date": start, "end_date": f"{date.today():%Y-%m-%d}", "timezone": old.get("timezone", "GMT")}).json()
        if not body.get("hourly", {}).get("time"):
            print(f"sensor {s['sensor_id']}: no answer, kept the old file")
            continue
        path.with_suffix(".json.bak").write_text(path.read_text())
        path.write_text(json.dumps(body))
        print(f"sensor {s['sensor_id']}: {body['hourly']['time'][0]} - {body['hourly']['time'][-1]}")
