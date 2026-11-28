"""What happens INSIDE the hour, from the 15-minute readings (27 Nov 2026).

An hour that averages 33 often had 35+ inside it: in our data 73 % of the hours averaging
32-35 had a 15-minute reading of 35+, and 22 % had 30 minutes in a row of 35+.
So the warning now counts the air the way people breathe it:

  pm_half         the WORST HALF HOUR of the hour: the highest average of two readings in a
                  row (15 minutes apart). An hour is unhealthy when pm_half >= 35, i.e. when
                  there were 30 minutes of unhealthy air in it. (An hour averaging 35+ always
                  counts too: its worst half hour is at least its average.)

And the shape of the hour, in PERCENTAGES (new inputs for the models):
  last15_vs_hour  the last 15-minute reading / the hour's average   (1.3 = ending 30 % higher)
  max15_vs_hour   the highest 15-minute reading / the hour's average
  climb_in_hour   the last reading / the first reading of the hour  (is it climbing right now?)

UPDATES EVERY 15 MINUTES: hourly_detail and shifted_hourly take an OFFSET. With offset 15
the "hours" are 00:15-01:15, 01:15-02:15, ... — the last full hour as seen at :15 past.
"""
import numpy as np
import pandas as pd

from airaware_ml.core import factors

SHAPE = ["last15_vs_hour", "max15_vs_hour", "climb_in_hour"]


def shift(readings: pd.DataFrame, offset_min: int) -> pd.DataFrame:
    """Move the clock back by `offset_min`, so whole hours become the sliding hours ending at :offset."""
    return readings.assign(ts=readings["ts"] - pd.Timedelta(minutes=offset_min)) if offset_min else readings


def hourly_detail(readings: pd.DataFrame, sensor_ids: list, offset_min: int = 0) -> pd.DataFrame:
    """One row per sensor per (sliding) hour: pm_half and the shape inputs."""
    r = shift(readings, offset_min)
    r = r[r["sensor_id"].isin(sensor_ids) & r["pm25"].between(0, 500)].copy()
    r["hour_utc"] = r["ts"].dt.tz_convert("UTC").dt.floor("1h")
    r = r.sort_values(["sensor_id", "ts"])
    nxt = r.groupby(["sensor_id", "hour_utc"])["pm25"].shift(-1)          # the next reading, same hour
    r["pair"] = (r["pm25"] + nxt) / 2                                       # a half hour (2 readings)
    d = r.groupby(["sensor_id", "hour_utc"]).agg(mean=("pm25", "mean"), first=("pm25", "first"), last=("pm25", "last"),
                                                  top=("pm25", "max"), pm_half=("pair", "max"), n=("pm25", "size"))
    d = d[d["n"] >= 2].reset_index()
    d["pm_half"] = d["pm_half"].fillna(d["mean"]).clip(lower=d["mean"])
    mean = d["mean"].clip(lower=1)
    d["last15_vs_hour"] = d["last"] / mean
    d["max15_vs_hour"] = d["top"] / mean
    d["climb_in_hour"] = d["last"] / d["first"].clip(lower=1)
    return d[["sensor_id", "hour_utc", "pm_half"] + SHAPE]


def shifted_hourly(readings: pd.DataFrame, weather: pd.DataFrame, sensor_ids: list, offset_min: int) -> pd.DataFrame:
    """The pattern finder's hourly table, built on sliding hours ending at :offset, with the
    worst half hour and the shape inputs added. (Weather stays hourly; at most 45 minutes off.)"""
    h = factors.build(shift(readings, offset_min), weather, sensor_ids, start=None)
    return h.merge(hourly_detail(readings, sensor_ids, offset_min), on=["sensor_id", "hour_utc"], how="left")
