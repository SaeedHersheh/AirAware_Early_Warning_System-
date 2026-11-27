"""Hourly table — 15-minute readings in, one clean row per hour out.

For every hour at Hijjawi:
  hij, city          Hijjawi PM2.5 and the median of the other Nablus stations
  ratio, excess      hij / city and hij - city
  level              normal / raised / high (see levels.py)
  wind_from, speed   hourly wind, averaged as a VECTOR so 350 and 10 degrees
                     give 0, not 180. Speed in m/s.
  hour, night        local time
  prev_level, ...    the previous hours, only when they really are the
                     previous hours (a data gap breaks the chain)

Hours where Hijjawi has fewer than 2 of its 4 readings are dropped.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core.levels import level


def build(readings: pd.DataFrame, station_id: int = config.STATION_ID,
          neighbour_ids: list = config.NEIGHBOUR_IDS) -> pd.DataFrame:
    """Defaults to Hijjawi; any station works by passing its id and its neighbours' ids."""
    r = readings[~readings["sensor_id"].isin(config.EXCLUDED_SENSORS) & readings["pm25"].between(0, 500)].copy()
    r["hour_utc"] = r["ts"].dt.tz_convert("UTC").dt.floor("1h")

    city = (r[r["sensor_id"].isin(neighbour_ids)]
            .pivot_table(index="hour_utc", columns="sensor_id", values="pm25", aggfunc="mean")
            .median(axis=1))

    s = r[r["sensor_id"] == station_id].dropna(subset=["wind_direction", "wind_speed"]).copy()
    rad = np.deg2rad(s["wind_direction"])
    s["u"], s["v"] = np.sin(rad), np.cos(rad)
    h = s.groupby("hour_utc").agg(hij=("pm25", "mean"), n=("pm25", "size"), u=("u", "mean"), v=("v", "mean"),
                                  speed=("wind_speed", "mean"), humidity=("humidity", "mean"),
                                  temperature=("temperature", "mean"))
    h = h[h["n"] >= 2]
    h["city"] = city.reindex(h.index)
    h = h.dropna(subset=["city", "humidity", "temperature"])

    h["wind_from"] = np.rad2deg(np.arctan2(h["u"], h["v"])) % 360
    h["ratio"] = h["hij"] / h["city"].clip(lower=1)
    h["excess"] = h["hij"] - h["city"]
    h["level"] = level(h["ratio"], h["excess"])

    h["local"] = h.index.tz_convert(config.TIMEZONE)
    h["hour"] = h["local"].dt.hour
    h["night"] = ~h["hour"].between(8, 17)

    step = h.index.to_series().diff()
    h["prev_level"] = h["level"].shift(1).where(step == pd.Timedelta("1h"))
    h["prev_ratio"] = h["ratio"].shift(1).where(step == pd.Timedelta("1h"))
    return h.drop(columns=["u", "v", "n"])
