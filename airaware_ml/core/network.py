"""The whole network as one table — every sensor, every hour — for ONE model.

Every sensor is compared with ITS OWN NORMAL: its median PM2.5 at the same hour of
the day over the previous 14 days (only past hours, so the same number exists live).
"Raised" and "high" use the usual rule against that normal (>= 1.3x and +3 ug/m3,
>= 2x and +8). Why not the other sensors of its city? Many sensors have no real
neighbour (7-11 km away, different valley and air); comparing with them mixed up
"a different place" with "something upwind". The Hijjawi model keeps its own,
city-based comparison and is not affected.

Why not give the model the raw wind direction? Because the dirty direction is
different at every sensor. One model can only learn one rule for everyone if the
wind is described RELATIVE TO THE SENSOR. So for the target hour's wind it gets
Part 1's pattern for that direction:
    pattern      how often this sensor was raised/high in this wind
    pattern_x    how much dirtier this wind is than other winds at the same time (Part 1)
    usual        how often it is raised/high in any wind
plus: ratio and level now, level 1 h before, humidity, temperature, wind speed and
time of day at the target hour, and what the rest of the network is doing now:
    network_now  median log(PM2.5 / own normal) over all sensors at the issue hour
    city_now     the same over the sensors of its own city
(Dirty spells are often seen at several sensors at once, so the others' state now
is a strong clue to the next hours.)

The EQA map of sites is NOT a model input: site positions are a reference, not a
cause, and the wind is a regional, modelled field.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import features, patterns
from airaware_ml.core.levels import level

NORMAL_DAYS, NORMAL_MIN_DAYS = 14, 5

BASE = ["ratio_now", "level_now", "level_prev", "humidity", "temperature", "speed", "hr_sin", "hr_cos"]
NOW = ["network_now", "city_now"]
NETWORK_FEATURES = BASE + NOW + ["pattern", "pattern_x", "usual"]   # sensors with history
NEW_SENSOR_FEATURES = BASE + NOW                                     # a sensor the model never saw
# Bigger leaves than the Hijjawi forest: many sensors, a regional target, and a test month
# (November) dirtier than the training months -> simpler trees generalise better.
NETWORK_FOREST = dict(config.FOREST, min_samples_leaf=50)


def stations() -> pd.DataFrame:
    s = pd.read_csv(config.DATA_DIR / "stations.csv")
    return s[~s["sensor_id"].isin(config.EXCLUDED_SENSORS)]


def distances_km(st: pd.DataFrame) -> pd.DataFrame:
    lat, lon = np.deg2rad(st.latitude.to_numpy()), np.deg2rad(st.longitude.to_numpy())
    a = (np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2)
    return pd.DataFrame(2 * 6371 * np.arcsin(np.sqrt(a)), index=st.sensor_id, columns=st.sensor_id)


def own_table(readings: pd.DataFrame, sensor_id: int) -> pd.DataFrame:
    """One row per hour for one sensor, compared with its own normal.

    pm, normal         PM2.5 and its median at this local hour over the previous 14 days
    ratio, excess      pm / normal and pm - normal;  logr = log(pm / normal)
    level              normal / raised / high (levels.py rule, against the own normal)
    wind_from, speed   hourly wind (vector mean), m/s
    """
    r = readings[(readings["sensor_id"] == sensor_id) & readings["pm25"].between(0, 500)]
    s = r.dropna(subset=["wind_direction", "wind_speed"]).copy()
    if s.empty:
        return pd.DataFrame()
    s["hour_utc"] = s["ts"].dt.tz_convert("UTC").dt.floor("1h")
    rad = np.deg2rad(s["wind_direction"])
    s["u"], s["v"] = np.sin(rad), np.cos(rad)
    h = s.groupby("hour_utc").agg(pm=("pm25", "mean"), n=("pm25", "size"), u=("u", "mean"), v=("v", "mean"),
                                  speed=("wind_speed", "mean"), humidity=("humidity", "mean"),
                                  temperature=("temperature", "mean"))
    h = h[h["n"] >= 2]

    full = h["pm"].reindex(pd.date_range(h.index.min(), h.index.max(), freq="1h"))
    local_hour = full.index.tz_convert(config.TIMEZONE).hour
    normal = pd.Series(np.nan, index=full.index)
    for k in range(24):
        x = full[local_hour == k]
        normal[x.index] = x.shift(1).rolling(NORMAL_DAYS, min_periods=NORMAL_MIN_DAYS).median()
    h["normal"] = normal.reindex(h.index)
    h = h.dropna(subset=["normal", "humidity", "temperature"])

    h["wind_from"] = np.rad2deg(np.arctan2(h["u"], h["v"])) % 360
    h["ratio"] = h["pm"] / h["normal"].clip(lower=1)
    h["excess"] = h["pm"] - h["normal"]
    h["logr"] = np.log(h["pm"].clip(lower=1) / h["normal"].clip(lower=1))
    h["level"] = level(h["ratio"], h["excess"])

    h["local"] = h.index.tz_convert(config.TIMEZONE)
    h["hour"] = h["local"].dt.hour
    h["night"] = ~h["hour"].between(8, 17)
    step = h.index.to_series().diff()
    h["prev_level"] = h["level"].shift(1).where(step == pd.Timedelta("1h"))
    h["prev_ratio"] = h["ratio"].shift(1).where(step == pd.Timedelta("1h"))
    return h.drop(columns=["u", "v", "n"])


def tables(readings: pd.DataFrame) -> dict:
    """Hourly own-normal table for every sensor that has enough data."""
    readings = readings[~readings["sensor_id"].isin(config.EXCLUDED_SENSORS)]
    out = {}
    for sid in stations().sensor_id:
        t = own_table(readings, sid)
        if len(t) >= 300:
            out[sid] = t
    return out


def source_pairs() -> pd.DataFrame:
    """EQA sites near each sensor — for reference on the page and in the report only."""
    return pd.read_csv(config.DATA_DIR / "source_station_pairs.csv")


def rows(tabs: dict, hours_ahead: int) -> pd.DataFrame:
    """Warning rows of every sensor stacked together, sorted by target time."""
    parts = [features.warning_rows(t, hours_ahead).assign(sensor_id=sid) for sid, t in tabs.items()]
    return add_network_now(pd.concat(parts).sort_values("target"), tabs, hours_ahead)


def add_network_now(r: pd.DataFrame, tabs: dict, hours_ahead: int) -> pd.DataFrame:
    """network_now / city_now at the hour the warning is issued (target - hours_ahead)."""
    city_of = stations().set_index("sensor_id")["city"]
    lr = pd.DataFrame({sid: t["logr"] for sid, t in tabs.items()})
    issued = r["target"] - pd.Timedelta(hours=hours_ahead)
    net = lr.median(axis=1).reindex(issued).to_numpy()
    city = np.full(len(r), np.nan)
    for c in city_of.unique():
        cols = [s for s in lr.columns if city_of.get(s) == c]
        mine = (r["sensor_id"].map(city_of) == c).to_numpy()
        if cols and mine.any():
            city[mine] = lr[cols].median(axis=1).reindex(issued[mine]).to_numpy()
    return r.assign(network_now=net, city_now=city)


def add_pattern(r: pd.DataFrame, look: pd.DataFrame) -> pd.DataFrame:
    """Attach Part 1's pattern for the target wind. Sensors without a pattern get neutral values."""
    key = pd.DataFrame({"sensor_id": r["sensor_id"].to_numpy(), "sector": patterns.sector(r["wind_from"])})
    m = key.merge(look, on=["sensor_id", "sector"], how="left")
    avg = look["usual"].mean() if len(look) else 0.0
    return r.assign(pattern=m["pattern"].fillna(avg).to_numpy(), pattern_x=m["pattern_x"].fillna(0.0).to_numpy(),
                    usual=m["usual"].fillna(avg).to_numpy())


def learn_pattern(tabs: dict, before=None) -> pd.DataFrame:
    """Part 1's lookup table, from hours before `before` only (None = all hours)."""
    return patterns.lookup({sid: patterns.rose(t if before is None else t[t.index < before])
                            for sid, t in tabs.items()})
