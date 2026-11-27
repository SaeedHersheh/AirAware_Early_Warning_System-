"""The predictor's table at a FINER time step (15 or 30 minutes) — same rules as the hourly one.

Why: the hourly table averages 4 readings into one number and hides the movement inside the
hour (18, 21, 27, 34 -> "25", which looks calm). At 15 minutes the model sees the climb start.

What stays the same as the hourly version (core/predictor_table.py):
  * the ANSWER: "will the average PM2.5 of the hour that ends 3 hours from now be 35+?"
    A one-reading spike (a passing truck) does not count as unhealthy air; only an hour does.
    (Same lead time as the hourly version: the target hour starts 2 h after "now" and ends 3 h after.)
  * the comparisons with usual, the other sensors, the sensor's card for the target hour,
    the daily rhythm.
What is new, from the finer readings:
  pm_now          the LAST reading (15 or 30 minutes), not an hourly average
  last_hour       the average of the last hour (what the hourly version calls "now")
  change_step     PM2.5 now / one step ago        (is it moving right now?)
  change_30m      PM2.5 now / 30 minutes ago
  climb_1h        PM2.5 now / the lowest reading of the last hour (has it started climbing?)

One row = one sensor at one moment; a new moment every step (every 15 or 30 minutes).
"""
import numpy as np
import pandas as pd

import config


def readings_at(readings: pd.DataFrame, sensor_ids: list, minutes: int) -> dict:
    """15-minute readings -> one PM2.5 value per sensor per step (a full clock, empty where missing)."""
    r = readings[readings["sensor_id"].isin(sensor_ids) & readings["pm25"].between(0, 500)].copy()
    r["slot"] = r["ts"].dt.tz_convert("UTC").dt.floor(f"{minutes}min")
    clocks = {}
    for sensor_id, g in r.groupby("sensor_id"):
        pm = g.groupby("slot")["pm25"].mean()
        clocks[sensor_id] = pm.reindex(pd.date_range(pm.index.min(), pm.index.max(), freq=f"{minutes}min"))
    return clocks


def build(readings: pd.DataFrame, hourly: pd.DataFrame, pushes: pd.DataFrame, minutes: int,
          start=None) -> pd.DataFrame:
    """readings: AirAware 15-minute readings. hourly + pushes: the pattern finder's hourly table
    and its pushes (the card for each hour). minutes: the step (60, 30 or 15)."""
    per_hour = 60 // minutes
    ahead = config.PREDICT_HOURS_AHEAD * per_hour
    clocks = readings_at(readings, hourly["sensor_id"].unique(), minutes)
    others = others_vs_usual(clocks, per_hour)
    cards = hourly[["sensor_id", "hour_utc"]].join(pushes[[f"push% {f}" for f in config.PREDICT_PUSHES]])

    rows = []
    for sensor_id, pm in clocks.items():
        r = pd.DataFrame(index=pm.index)                 # index = the START of the latest step
        r["sensor_id"] = sensor_id
        r["pm_now"] = pm
        r["last_hour"] = pm.rolling(per_hour, min_periods=max(1, per_hour // 2)).mean()
        avg_24h = pm.rolling(24 * per_hour, min_periods=12 * per_hour).mean()
        avg_3d = pm.rolling(72 * per_hour, min_periods=36 * per_hour).mean()
        r["now_vs_3d"] = pm / avg_3d.clip(lower=1)
        r["now_vs_24h"] = pm / avg_24h.clip(lower=1)
        r["change_step"] = pm / pm.shift(1).clip(lower=1)
        r["change_30m"] = pm / pm.shift(max(1, 30 // minutes)).clip(lower=1)
        r["change_1h"] = pm / pm.shift(per_hour).clip(lower=1)
        r["change_3h"] = pm / pm.shift(3 * per_hour).clip(lower=1)
        r["climb_1h"] = pm / pm.rolling(per_hour, min_periods=1).min().clip(lower=1)
        r["others_vs_usual"] = others[sensor_id].reindex(pm.index)

        # The answer: the average of the hour that ends 3 hours after "now".
        hour_mean = pm.rolling(per_hour, min_periods=max(1, per_hour // 2)).mean()
        r["pm_later"] = hour_mean.shift(-ahead)
        r["orange"] = r["pm_later"] >= config.ORANGE_LINE

        # "now" = the end of the latest step; the target hour = the clock hour it mostly falls in.
        issued = pm.index + pd.Timedelta(minutes=minutes)
        target_mid = issued + pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD) - pd.Timedelta(minutes=30)
        r["issued_utc"] = issued
        target_hour_utc = target_mid.floor("1h")
        card = cards[cards["sensor_id"] == sensor_id].set_index("hour_utc").reindex(target_hour_utc)
        for factor in config.PREDICT_PUSHES:
            r[f"card {factor}"] = card[f"push% {factor}"].to_numpy()
        r["card total"] = r[[f"card {f}" for f in config.PREDICT_PUSHES]].sum(axis=1, min_count=1)

        local_now = pd.DatetimeIndex(pm.index).tz_convert(config.TIMEZONE)
        local_target = target_mid.tz_convert(config.TIMEZONE)
        r["target_hour"] = local_target.hour
        r["now_tod"] = local_now.hour * 60 + local_now.minute                      # time of day, minutes
        r["target_tod"] = (local_now + pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)).hour * 60 \
            + (local_now + pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)).minute
        rows.append(r)

    table = pd.concat(rows).reset_index(drop=True)
    table["issued"] = table["issued_utc"].dt.tz_convert(config.TIMEZONE)
    if start is not None:
        table = table[table["issued"] >= pd.Timestamp(start, tz=config.TIMEZONE)]
    return table.dropna().reset_index(drop=True)


def others_vs_usual(clocks: dict, per_hour: int) -> pd.DataFrame:
    """For every step and sensor: the median, over the OTHER sensors, of PM2.5 / own 3-day average."""
    ratio = pd.DataFrame({sid: pm / pm.rolling(72 * per_hour, min_periods=36 * per_hour).mean().clip(lower=1)
                          for sid, pm in clocks.items()})
    return pd.DataFrame({sid: ratio.drop(columns=sid).median(axis=1) for sid in ratio.columns})


def inputs() -> list:
    """What the finer predictor reads."""
    return (["sensor_id", "pm_now", "last_hour", "now_vs_3d", "now_vs_24h", "change_step", "change_30m",
             "change_1h", "change_3h", "climb_1h", "others_vs_usual"]
            + [f"card {factor}" for factor in config.PREDICT_PUSHES]
            + ["card total", "hour_sin", "hour_cos", "rhythm_ratio", "rhythm_guess"])
