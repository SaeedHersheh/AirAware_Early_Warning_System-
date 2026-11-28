"""Helpers shared by the pipelines (28 Nov 2026) — one place, so the main commands do not depend on old experiments.

  ALL_SENSORS        the 14 sensor ids
  WEEKLY_FROM        first Monday of the weekly-retrain tests
  with_outside_data  adds CAMS (PM2.5, dust) and the temperature ~750 m up to the hourly table
  scorecard          scores a yes/no warning on hourly moments (caught, right, F1, early warnings)
  score_flags        scores yes/no answers: caught, right, F1, TSS
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.services.open_meteo import OpenMeteoService

ALL_SENSORS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
WEEKLY_FROM = "2026-10-26"          # a Monday; every week from here on is guessed in test c


def with_outside_data(hourly: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Add CAMS (PM2.5, desert dust) and the temperature ~750 m up, for every sensor and hour
    (from Open-Meteo, cached after the first download)."""
    start, end = hourly["local"].min(), hourly["local"].max()
    frames = []
    for sensor_id in hourly["sensor_id"].unique():
        s = stations.loc[sensor_id]
        service = OpenMeteoService(s["latitude"], s["longitude"])
        both = service.cams_history(start, end).merge(service.upper_air_history(start, end), on="hour_utc", how="outer")
        frames.append(both.assign(sensor_id=sensor_id))
    return hourly.merge(pd.concat(frames), on=["sensor_id", "hour_utc"], how="left")


def scorecard(check: pd.DataFrame, warn: np.ndarray, label: str, method: str, sensor: str) -> dict:
    orange = check["orange"].to_numpy(dtype=bool)
    clean_now = (check["pm_now"] < config.ORANGE_LINE).to_numpy()         # not orange at warning time
    new = orange & clean_now                                               # orange came later
    early = warn & clean_now                                               # EARLY warnings: sent while
    early_right = orange[early].mean() if early.any() else np.nan          # the air was still not orange
    sensor_weeks = len(check) / 168                                        # one row per sensor per hour
    caught = warn[orange].mean() if orange.any() else np.nan
    right = orange[warn].mean() if warn.any() else np.nan
    f1 = 2 * caught * right / (caught + right) if caught and right and caught + right else 0.0
    return {"test": label, "method": method, "sensor": sensor, "orange moments": int(orange.sum()),
            "caught %": None if np.isnan(caught) else round(100 * caught),
            "right %": None if np.isnan(right) else round(100 * right),
            "F1": round(f1, 2),
            "false alarms/week": round(((~orange) & warn).sum() / sensor_weeks, 1),
            "new orange caught %": round(100 * warn[new].mean()) if new.any() else None,
            "early warnings": int(early.sum()),
            "early warnings right %": None if np.isnan(early_right) else round(100 * early_right)}


def score_flags(dirty: np.ndarray, warn: np.ndarray) -> dict:
    hits, misses, false = (warn & dirty).sum(), (~warn & dirty).sum(), (warn & ~dirty).sum()
    caught = hits / max(hits + misses, 1)
    return {"answers": len(dirty), "dirty answers": int(dirty.sum()), "caught %": round(100 * caught),
            "right %": round(100 * hits / (hits + false)) if hits + false else None,
            "F1": round(2 * hits / max(2 * hits + misses + false, 1), 2),
            "TSS": round(caught - false / max((~dirty).sum(), 1), 2)}
