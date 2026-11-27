"""OpenMeteoService — wind forecasts for the Hijjawi site.

Concerns living here:

  1. upcoming_wind()   LIVE forecast for the next hours (used by `run.py warn`).
  2. archived_runs()   Past model runs exactly as they were issued (Single Runs
                       API). Lets us test the model with the forecast it would
                       really have had, not the wind that happened later.
  3. previous_day()    The forecast made one day earlier (Previous Runs API).
  4. cams_history()    CAMS air-quality data (PM2.5 and desert dust) for past days,
                       from Open-Meteo's Air Quality API (Copernicus CAMS model).
  5. upper_air_history()  temperature ~750 m up (925 hPa), for the night "lid".

Everything is in m/s to match what AirAware stores. Archived answers never
change, so they are cached on disk (data/forecast_cache) and fetched only once.
Like the backend's OpenMeteoService this never throws: on failure it logs and
returns an empty DataFrame with the expected columns.
"""
import json
import logging

import pandas as pd
import requests

import config

log = logging.getLogger(__name__)
WIND = "wind_speed_10m,wind_direction_10m"


class OpenMeteoService:
    def __init__(self, lat: float = config.STATION_LAT, lon: float = config.STATION_LON):
        self.lat, self.lon = lat, lon

    # 1 ── live forecast ───────────────────────────────────────────────────────
    def upcoming_wind(self, hours: int) -> pd.DataFrame:
        hourly = self._get(config.OPEN_METEO_FORECAST_URL,
                           {"hourly": WIND, "timezone": "UTC", "forecast_hours": hours})
        return self._wind_frame(hourly)

    # 2 ── archived model runs ─────────────────────────────────────────────────
    def archived_runs(self, model: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        frames = []
        first_run = start.floor(f"{config.RUN_EVERY_HOURS}h") - pd.Timedelta(hours=18)
        for run in pd.date_range(first_run, end, freq=f"{config.RUN_EVERY_HOURS}h"):
            hourly = self._get(config.OPEN_METEO_SINGLE_RUNS_URL,
                               {"hourly": WIND, "models": model, "forecast_hours": 16,
                                "run": run.strftime("%Y-%m-%dT%H:%M")},
                               cache=f"run_{model}_{run:%Y%m%d%H}.json")
            df = self._wind_frame(hourly)
            if not df.empty:
                frames.append(df.reset_index().assign(run=run))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["valid", "speed", "direction", "run"])

    # 3 ── forecast made one day earlier ───────────────────────────────────────
    def previous_day(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        hourly = self._get(config.OPEN_METEO_PREVIOUS_RUNS_URL,
                           {"hourly": "wind_speed_10m_previous_day1,wind_direction_10m_previous_day1",
                            "timezone": "UTC", "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"},
                           cache=f"previous_day1_{start:%Y%m%d}_{end:%Y%m%d}.json")
        hourly = {k.replace("_previous_day1", ""): v for k, v in hourly.items()}
        return self._wind_frame(hourly)

    # 4 ── CAMS air quality (Copernicus) ───────────────────────────────────────
    def cams_history(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly CAMS PM2.5 and desert dust (ug/m3) at this point, between two dates.
        CAMS is a big physics model of the whole world's air; its grid is ~40 km, so it sees
        regional haze and dust coming, not local sources. Cached: past days never change."""
        hourly = self._get(config.OPEN_METEO_AIR_QUALITY_URL,
                           {"hourly": "pm2_5,dust", "timezone": "UTC",
                            "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"},
                           cache=f"cams_{self.lat:.4f}_{self.lon:.4f}_{start:%Y%m%d}_{end:%Y%m%d}.json")
        if not hourly.get("time"):
            return pd.DataFrame(columns=["hour_utc", "cams_pm25", "cams_dust"])
        return pd.DataFrame({"hour_utc": pd.to_datetime(hourly["time"], utc=True),
                             "cams_pm25": hourly.get("pm2_5"), "cams_dust": hourly.get("dust")}).dropna()

    # 5 ── temperature up high (for the night "lid") ────────────────────────────
    def upper_air_history(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly temperature at the 925 hPa level (~750 m above sea level, a few hundred
        metres above our cities) between two dates. Warmer up there than at the ground =
        an inversion: a lid that traps pollution. Cached: past days never change."""
        hourly = self._get(config.OPEN_METEO_HISTORICAL_FORECAST_URL,
                           {"hourly": "temperature_925hPa", "timezone": "UTC",
                            "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"},
                           cache=f"t925_{self.lat:.4f}_{self.lon:.4f}_{start:%Y%m%d}_{end:%Y%m%d}.json")
        if not hourly.get("time"):
            return pd.DataFrame(columns=["hour_utc", "temp_925"])
        return pd.DataFrame({"hour_utc": pd.to_datetime(hourly["time"], utc=True),
                             "temp_925": hourly.get("temperature_925hPa")}).dropna()

    # ── helpers ───────────────────────────────────────────────────────────────
    def _get(self, url: str, params: dict, cache: str | None = None) -> dict:
        path = config.CACHE_DIR / cache if cache else None
        if path and path.exists():
            return json.loads(path.read_text())
        try:
            body = requests.get(url, params={"latitude": self.lat, "longitude": self.lon,
                                             "wind_speed_unit": "ms", **params}, timeout=120).json()
            hourly = body.get("hourly", {})
            if path and hourly:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(hourly))
            return hourly
        except Exception as e:
            log.error("Open-Meteo %s failed: %s", url, e)
            return {}

    @staticmethod
    def _wind_frame(hourly: dict) -> pd.DataFrame:
        if not hourly.get("time"):
            return pd.DataFrame(columns=["speed", "direction"]).rename_axis("valid")
        df = pd.DataFrame({"valid": pd.to_datetime(hourly["time"], utc=True),
                           "speed": hourly.get("wind_speed_10m"), "direction": hourly.get("wind_direction_10m")})
        return df.dropna().set_index("valid")
