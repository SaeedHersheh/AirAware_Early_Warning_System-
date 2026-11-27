"""Model inputs for a warning issued at hour t about hour t + H.

What the model is allowed to know at time t:
  - Hijjawi now: ratio_now, level_now, and the level one hour before (level_prev)
  - humidity and temperature now
  - for the TARGET hour t + H: the wind (direction as sin/cos, speed in m/s)
    and the time of day (as sin/cos so 23:00 and 00:00 are neighbours)

The target-hour wind comes from Open-Meteo. In training we use the wind it
reported for that hour; live (and in forecast_test) we swap in the forecast
with with_wind().
"""
import numpy as np
import pandas as pd

FEATURES = ["ratio_now", "level_now", "level_prev", "wd_sin", "wd_cos", "speed",
            "hr_sin", "hr_cos", "humidity", "temperature"]


def warning_rows(hourly: pd.DataFrame, hours_ahead: int) -> pd.DataFrame:
    """One row per (issue hour t, target hour t+H) where every input and the answer exist."""
    full = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h", name="issued"))
    target = full.shift(-hours_ahead)
    rows = pd.DataFrame({
        "ratio_now": full["ratio"], "level_now": full["level"], "level_prev": full["prev_level"],
        "humidity": full["humidity"], "temperature": full["temperature"],
        "target_hour": target["hour"],
        "wind_from": target["wind_from"], "speed": target["speed"],
        "actual": target["level"],
        "target": full.index + pd.Timedelta(hours=hours_ahead),
    })
    rows = rows.dropna(subset=["ratio_now", "level_now", "level_prev", "humidity", "temperature",
                               "wind_from", "speed", "actual"])
    return _encode(rows)


def with_wind(rows: pd.DataFrame, wind: pd.DataFrame) -> pd.DataFrame:
    """Replace the target-hour wind with another source (e.g. a forecast).
    `wind` is indexed by valid time (UTC) with columns speed, direction."""
    w = wind.reindex(rows["target"])
    out = rows.assign(speed=w["speed"].to_numpy(), wind_from=w["direction"].to_numpy())
    return _encode(out.dropna(subset=["speed", "wind_from"]))


def _encode(rows: pd.DataFrame) -> pd.DataFrame:
    rad = np.deg2rad(rows["wind_from"])
    hr = 2 * np.pi * rows["target_hour"] / 24
    return rows.assign(wd_sin=np.sin(rad), wd_cos=np.cos(rad), hr_sin=np.sin(hr), hr_cos=np.cos(hr))
