"""wind-directions — which wind direction is worst, learned at every sensor.

Every sensor gets the same treatment as Hijjawi, in parallel (one process each):
  - hourly table compared with the other sensors in its city (core/hourly.py)
  - two random forests learn from ALL its hours what wind direction, wind speed,
    time of day, humidity and temperature do:
        LOCAL  model: chance the sensor is raised or high vs its neighbours
                      (pollution from something near the sensor)
        TOTAL  model: the sensor's own PM2.5 in ug/m3
                      (everything, including city-wide pollution)
  - then each model is asked "what if the wind came from direction X?" for 16
    directions, keeping every other condition as it really was (partial
    dependence). Asked twice: under real conditions, and on a calm night
    (wind 1 m/s, 23:00) when local pollution is strongest.
  - the same table is also counted directly from the data (no model) as a check.

Writes results/wind_directions.csv (one row per sensor and direction) and
results/wind_directions_summary.csv (worst direction per sensor).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import config
from airaware_ml.core import hourly
from airaware_ml.services import storage

DIRECTIONS = np.arange(16) * 22.5
NAMES = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
INPUTS = ["wd_sin", "wd_cos", "speed", "hr_sin", "hr_cos", "humidity", "temperature"]
CALM_NIGHT = {"speed": 1.0, "hour": 23}


def _inputs(table: pd.DataFrame) -> pd.DataFrame:
    rad, hr = np.deg2rad(table.wind_from), 2 * np.pi * table.hour / 24
    return pd.DataFrame({"wd_sin": np.sin(rad), "wd_cos": np.cos(rad), "speed": table.speed,
                         "hr_sin": np.sin(hr), "hr_cos": np.cos(hr), "humidity": table.humidity,
                         "temperature": table.temperature}, index=table.index)


def _what_if(model, X: pd.DataFrame, calm_night: bool, chance: bool) -> np.ndarray:
    """Average prediction if the wind came from each of the 16 directions."""
    out = []
    for d in DIRECTIONS:
        x = X.copy()
        x["wd_sin"], x["wd_cos"] = np.sin(np.deg2rad(d)), np.cos(np.deg2rad(d))
        if calm_night:
            h = 2 * np.pi * CALM_NIGHT["hour"] / 24
            x["speed"], x["hr_sin"], x["hr_cos"] = CALM_NIGHT["speed"], np.sin(h), np.cos(h)
        p = model.predict_proba(x[INPUTS])[:, 1] if chance else model.predict(x[INPUTS])
        out.append(p.mean())
    return np.array(out)


def analyse(sensor_id: int, name: str, city: str, neighbours: list, readings: pd.DataFrame):
    table = hourly.build(readings, sensor_id, neighbours)
    if len(table) < 300:
        return None
    X = _inputs(table)
    local = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced",
                                   oob_score=True, n_jobs=1, random_state=0).fit(X, table.level >= 1)
    total = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, oob_score=True,
                                  n_jobs=1, random_state=0).fit(X, table.hij)
    sector = ((table.wind_from + 11.25) // 22.5 % 16).astype(int)
    seen = pd.DataFrame({"hours": sector.value_counts(),
                         "observed_raised_or_high": (table.level >= 1).groupby(sector).mean(),
                         "observed_pm25": table.hij.groupby(sector).mean()}).reindex(range(16))
    rows = pd.DataFrame({
        "sensor_id": sensor_id, "station": name, "city": city, "direction": NAMES, "degrees": DIRECTIONS,
        "local_chance": _what_if(local, X, False, True), "local_chance_calm_night": _what_if(local, X, True, True),
        "total_pm25": _what_if(total, X, False, False), "total_pm25_calm_night": _what_if(total, X, True, False),
        "hours": seen.hours.fillna(0).astype(int).values,
        "observed_raised_or_high": seen.observed_raised_or_high.values,
        "observed_pm25": seen.observed_pm25.values})
    rows["hours_total"] = len(table)
    rows["local_model_oob_accuracy"] = round(local.oob_score_, 3)
    rows["total_model_oob_r2"] = round(total.oob_score_, 3)
    return rows


def run() -> None:
    readings = storage.load_readings()
    st = pd.read_csv(config.DATA_DIR / "stations.csv")
    st = st[~st.sensor_id.isin(config.EXCLUDED_SENSORS)]
    jobs = []
    with ProcessPoolExecutor() as pool:
        for _, s in st.iterrows():
            neighbours = st[(st.city == s.city) & (st.sensor_id != s.sensor_id)].sensor_id.tolist()
            jobs.append(pool.submit(analyse, int(s.sensor_id), s["name"], s.city, neighbours, readings))
        parts = [j.result() for j in jobs]
    rows = pd.concat([p for p in parts if p is not None], ignore_index=True)
    storage.save_result("wind_directions.csv", rows.round(4))

    summary = []
    for (sid, name, city), g in rows.groupby(["sensor_id", "station", "city"], sort=False):
        g = g.reset_index(drop=True)
        loc, tot = g.local_chance_calm_night, g.total_pm25_calm_night
        summary.append({"station": name, "city": city, "hours": int(g.hours_total[0]),
                        "worst LOCAL direction": g.direction[loc.idxmax()],
                        "local chance there": f"{loc.max():.0%}", "local chance best dir": f"{loc.min():.0%}",
                        "worst TOTAL direction": g.direction[tot.idxmax()],
                        "PM2.5 there": round(tot.max(), 1), "PM2.5 best dir": round(tot.min(), 1),
                        "local model OOB acc": g.local_model_oob_accuracy[0], "total model OOB R2": g.total_model_oob_r2[0]})
    summary = pd.DataFrame(summary)
    storage.save_result("wind_directions_summary.csv", summary)
    pd.set_option("display.width", 220)
    print("Worst wind direction at every sensor (calm night: wind 1 m/s, 23:00; all other conditions as observed)\n")
    print(summary.to_string(index=False))
