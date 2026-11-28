"""STEP 1 of the predictor — the table it learns from.

One row = one sensor at one moment ("now"), with:
  * everything KNOWN at that moment, and
  * what really HAPPENED 3 hours later (the answer it has to learn).

  what was known now
  ------------------
  pm_now, pm_1h_ago, pm_3h_ago   PM2.5 now, 1 hour ago, 3 hours ago
  avg_24h, avg_3d                average PM2.5 of the last 24 hours / 3 days
  others_now                     median PM2.5 of the OTHER sensors right now

  the same, as COMPARISONS ("compared with usual" — fix 2, 26 Nov 2026)
  ------------------------------------------------------------------------
  Fixed numbers like "the last 3 days averaged 15" mean nothing in a dirtier month the model
  never saw. Comparisons mean the same in every month, so a dirty November looks familiar:
  now_vs_3d                      PM2.5 now / its 3-day average     (1.5 = 50 % above usual)
  now_vs_24h                     PM2.5 now / its 24-hour average
  change_1h, change_3h           PM2.5 now / 1 hour ago, / 3 hours ago (is it climbing?)
  others_vs_usual                the OTHER sensors right now, each compared with its own
                                 3-day average (median): are the others above their usual?

  the sensor's card
  -----------------
  card <factor>                  the sensor's own patterns applied to the conditions of the
                                 TARGET hour: the pattern-finder push (%) for time of day,
                                 wind direction, wind speed and humidity in 3 hours
  card total                     those pushes added up
  target_hour                    the hour of the day it is warning about

  what happened 3 hours later
  ---------------------------
  pm_later                       PM2.5 at the target hour
  orange                         True if pm_later >= 35 (Unhealthy for Sensitive Groups)
  rise_pct                       how much PM2.5 changed from now, in %

The weather of the target hour is the weather that really happened, standing in for the
forecast (a little kinder to the model than a real forecast; tested with real forecasts later).
"""
import numpy as np
import pandas as pd

import config


def build(hourly: pd.DataFrame, pushes: pd.DataFrame, stations: pd.DataFrame = None,
          ahead: int = None, target: str = "pm") -> pd.DataFrame:
    """hourly: the pattern finder's hourly table (core/factors.py).
    pushes: the pattern finder's pushes for the same hours (model/pattern_finder.weigh).
    stations: sensor positions (sensor_id, latitude, longitude) — needed for the upwind clue.
    ahead: how many hours ahead the answer is (default: config.PREDICT_HOURS_AHEAD = 3).
           The quarter forecaster builds one table for each of 1..6 hours ahead.
    target: what the answer is — "pm" (the hour's average) or "pm_half" (its worst half hour,
            core/half_hour.py). The shape-of-the-hour inputs are copied when present."""
    ahead = ahead or config.PREDICT_HOURS_AHEAD
    data = hourly.join(pushes)
    clocks = {sid: full_clock(g) for sid, g in data.groupby("sensor_id")}
    others_pm, others_ratio = others_now(clocks)
    upwind = upwind_dirty(clocks, stations, ahead) if stations is not None else {}

    rows = []
    for sensor_id, g in clocks.items():
        pm = g["pm"]
        later = g.shift(-ahead)                      # the row of the target hour

        r = pd.DataFrame(index=g.index)
        r["sensor_id"] = sensor_id
        r["pm_now"] = pm
        r["pm_1h_ago"] = pm.shift(1)
        r["pm_3h_ago"] = pm.shift(3)
        r["avg_24h"] = average_24h(pm)
        r["avg_3d"] = average_3d(pm)
        r["others_now"] = others_pm[sensor_id].reindex(g.index)

        # the same information as comparisons (fix 2)
        r["now_vs_3d"] = pm / r["avg_3d"].clip(lower=1)
        r["now_vs_24h"] = pm / r["avg_24h"].clip(lower=1)
        r["change_1h"] = pm / r["pm_1h_ago"].clip(lower=1)
        r["change_3h"] = pm / r["pm_3h_ago"].clip(lower=1)
        r["others_vs_usual"] = others_ratio[sensor_id].reindex(g.index)
        # Has the evening build-up started? PM2.5 now / the average of the last 8 hours.
        # (27 Nov 2026, from the "dirty afternoon" check: at the same reading, a dirtier day did
        # NOT make the evening dirtier, but a reading ABOVE the day's own level did.)
        r["now_vs_day"] = pm / pm.rolling(8, min_periods=5).mean().clip(lower=1)

        # Mixing height: how high the air can rise and spread (m). At night it falls to
        # ~50-100 m and pollution is trapped near the ground. The target hour's value is
        # what the forecast gives; "change" says whether the lid is coming down.
        if "mixing_height" in g:
            r["mixing_later"] = later["mixing_height"]
            r["mixing_change"] = later["mixing_height"] / g["mixing_height"].clip(lower=10)

        # CAMS (the Copernicus air-quality model, ~40 km grid): sees regional haze and desert
        # dust coming. Its exact numbers are blurry for our streets, so we use its DIRECTION
        # (is the area getting dirtier by the target hour?) and the dust level then.
        if "cams_pm25" in g:
            r["cams_change"] = later["cams_pm25"] / g["cams_pm25"].clip(lower=1)
            r["cams_dust"] = later["cams_dust"]

        # PHYSICS CLUES (from the research, 27 Nov 2026) — signs of a night "lid" trapping air:
        #   calm_hours_6h  hours of calm (< 1.5 m/s) in the last 6 hours: pollution piles up
        #                  over TIME, not just in the current hour
        #   ventilation    wind speed x mixing height at the target hour (log): how fast the
        #                  air gets flushed out; small = stagnant
        #   temp_drop      how far the temperature fell from its peak of the last 12 hours:
        #                  a big, fast drop = a clear night and a strong lid forming
        #   inversion      temperature ~750 m up (925 hPa) minus at the ground, target hour:
        #                  positive = warm air on top of cold air = the lid itself
        r["calm_hours_6h"] = (g["speed"] < 1.5).astype(float).where(g["speed"].notna()).rolling(6, min_periods=3).sum()
        if "mixing_height" in g:
            r["ventilation"] = np.log(later["speed"].clip(lower=0.2) * later["mixing_height"].clip(lower=10))
        if "temperature" in g:
            r["temp_drop"] = g["temperature"].rolling(12, min_periods=6).max() - g["temperature"]
        if "temp_925" in g:
            r["inversion"] = later["temp_925"] - later["temperature"]
        if sensor_id in upwind:
            r["upwind_dirty"] = upwind[sensor_id]

        # The shape of the latest hour, from its 15-minute readings (core/half_hour.py).
        for col in ("last15_vs_hour", "max15_vs_hour", "climb_in_hour"):
            if col in g:
                r[col] = g[col]

        # Fog check: very damp air at the target hour can inflate the reading.
        if "humidity" in g:
            r["humidity_later"] = later["humidity"]

        for factor in config.PREDICT_PUSHES:
            r[f"card {factor}"] = later[f"push% {factor}"]
        r["card total"] = r[[f"card {f}" for f in config.PREDICT_PUSHES]].sum(axis=1, min_count=1)
        r["target_hour"] = later["hour"]

        r["pm_later"] = later[target]
        r["orange"] = r["pm_later"] >= config.ORANGE_LINE
        r["rise_pct"] = 100 * (r["pm_later"] / r["pm_now"].clip(lower=1) - 1)
        rows.append(r)

    table = pd.concat(rows).rename_axis("issued_utc").reset_index()
    table["issued"] = table["issued_utc"].dt.tz_convert(config.TIMEZONE)
    return table.dropna().reset_index(drop=True)      # only moments where everything is known


def full_clock(g: pd.DataFrame) -> pd.DataFrame:
    """One sensor's hours on a clock with every hour in it, so "3 hours later" is really
    3 hours later (an hour with no reading is simply empty instead of being skipped)."""
    return g.set_index("hour_utc").reindex(pd.date_range(g["hour_utc"].min(), g["hour_utc"].max(), freq="1h"))


def average_24h(pm: pd.Series) -> pd.Series:
    return pm.rolling(24, min_periods=12).mean()


def average_3d(pm: pd.Series) -> pd.Series:
    return pm.rolling(72, min_periods=36).mean()


def others_now(clocks: dict):
    """For every hour and every sensor, about the OTHER sensors at that hour:
       median PM2.5, and median 'PM2.5 now / own 3-day average'."""
    pm = pd.DataFrame({sid: g["pm"] for sid, g in clocks.items()})
    ratio = pd.DataFrame({sid: g["pm"] / average_3d(g["pm"]).clip(lower=1) for sid, g in clocks.items()})
    others_pm, others_ratio = pd.DataFrame(index=pm.index), pd.DataFrame(index=pm.index)
    for sid in pm.columns:
        others_pm[sid] = pm.drop(columns=sid).median(axis=1)
        others_ratio[sid] = ratio.drop(columns=sid).median(axis=1)
    return others_pm, others_ratio


def upwind_dirty(clocks: dict, stations: pd.DataFrame, ahead: int, max_km: float = 25.0) -> dict:
    """UPWIND NEIGHBOURS: for every sensor and hour — are the sensors the wind will blow FROM
    (at the target hour) dirtier than their usual right now? If the wind blows from Anabta
    towards Tulkarem and Anabta is getting dirty, Tulkarem may be next.

    For each neighbour within 25 km:
      weight = how directly the wind comes from it (1 = straight from it, 0 = sideways or
               from the other side) / its distance in km
      value  = log(its PM2.5 now / its 3-day average)   (above its usual = positive)
    The clue is the weighted average (0 when no neighbour is upwind)."""
    pos = stations.set_index("sensor_id")[["latitude", "longitude"]]
    ratio = {sid: np.log(g["pm"].clip(lower=1) / average_3d(g["pm"]).clip(lower=1)) for sid, g in clocks.items()}
    out = {}
    for sid, g in clocks.items():
        if sid not in pos.index:
            continue
        wind_later = g["wind_from"].shift(-ahead)                 # the forecast wind at the target hour
        total, weights = pd.Series(0.0, index=g.index), pd.Series(0.0, index=g.index)
        for other in clocks:
            if other == sid or other not in pos.index:
                continue
            lat1, lon1 = np.radians(pos.loc[sid])
            lat2, lon2 = np.radians(pos.loc[other])
            km = 6371 * np.hypot(lat2 - lat1, (lon2 - lon1) * np.cos((lat1 + lat2) / 2))
            if km > max_km or km < 0.1:
                continue
            bearing = np.degrees(np.arctan2((lon2 - lon1) * np.cos((lat1 + lat2) / 2), lat2 - lat1)) % 360
            facing = np.cos(np.radians(wind_later - bearing)).clip(lower=0)   # wind comes from it?
            w = (facing / km).fillna(0)
            value = ratio[other].reindex(g.index)
            has = value.notna()
            total += (w * value.fillna(0)).where(has, 0)
            weights += w.where(has, 0)
        out[sid] = (total / weights.where(weights > 0)).fillna(0.0)
    return out
