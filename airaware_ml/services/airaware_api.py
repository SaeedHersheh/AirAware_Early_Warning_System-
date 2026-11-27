"""AirAwareApiService — reads sensor history from our own backend.

Concern living here: one call, fetch_readings(start, end), that returns every
15-minute reading in that range for all stations, with the wind Open-Meteo
stamped on it at collection time.

The backend endpoint (/api/ml/saeed_wind_research) scans Postgres, so we ask
for one week at a time: small responses, and one failed week never loses the
rest. Like the backend services, this never throws — a failed week is logged
and skipped, and the caller always gets a DataFrame with the same columns.
"""
import logging
from datetime import date, timedelta

import pandas as pd
import requests

import config

log = logging.getLogger(__name__)

COLUMNS = ["sensor_id", "ts", "city_name", "location_name", "pm25",
           "wind_direction", "wind_speed", "humidity", "temperature"]
NUMERIC = ["pm25", "wind_direction", "wind_speed", "humidity", "temperature"]


class AirAwareApiService:
    def __init__(self, url: str = config.AIRAWARE_API_URL, timeout: int = 180):
        self.url = url
        self.timeout = timeout

    def fetch_readings(self, start: date, end: date) -> pd.DataFrame:
        frames, day = [], start
        while day <= end:
            week_end = min(day + timedelta(days=6), end)
            frames.append(self._fetch_week(day, week_end))
            day = week_end + timedelta(days=1)
        return self._tidy(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame(columns=COLUMNS)

    def _fetch_week(self, start: date, end: date) -> pd.DataFrame:
        try:
            body = requests.get(self.url, params={"from": start.isoformat(), "to": end.isoformat()},
                                timeout=self.timeout).json()
            rows = body.get("data") or []
            log.info("AirAware %s..%s: %d readings", start, end, len(rows))
            return pd.DataFrame(rows)
        except Exception as e:  # network, JSON, server error — skip the week, keep going
            log.error("AirAware %s..%s failed: %s", start, end, e)
            return pd.DataFrame()

    @staticmethod
    def _tidy(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=COLUMNS)
        for c in NUMERIC:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["ts"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(config.TIMEZONE)
        return df[COLUMNS].drop_duplicates(["sensor_id", "ts"]).sort_values("ts", ignore_index=True)
