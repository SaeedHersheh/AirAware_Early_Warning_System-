"""The two warnings — AirAware's main system (28 Nov 2026).

Every hour, for every sensor, the quarter forecaster (model/quarter_forecaster.py) gives a
PM2.5 guess for each of the next 6 hours. This file turns those guesses into the two things
people are told:

  1. SPIKE WARNING      "Unhealthy air expected around 21:00"
     Question: will ANY of the NEXT 3 HOURS reach 35 ug/m3?
     - Only the 1, 2 and 3 hours-ahead guesses are used: they are the accurate ones
       (F1 for one exact hour: 0.69 one hour before, 0.55 three hours before; only 0.32 six
       hours before, too weak to tell people "unhealthy at 23:00").
     - The window ROLLS: at 22:00 it looks at 23:00, 00:00 and 01:00, across the quarter
       border. So every hour of the day is checked three times — 3, 2 and 1 hour before —
       each time with one more real reading.

  2. EXPOSURE WARNING   "This evening will stay polluted — limit time outside"
     Question: will THIS QUARTER's 6-hour AVERAGE be 30 ug/m3 or more?
     (quarters: 00-06, 06-12, 12-18, 18-24, local time)
     - Health reason: harm = how dirty x how long. 6 hours at 30 is far more than 1 hour
       at 35, and 30 is twice the WHO 24-hour guideline (15). In the November test, 94 %
       of the days with such a quarter broke the WHO daily guideline.
     - All the guesses are used here (up to 6 hours ahead): for an AVERAGE, a guess that is
       too high and one that is too low partly cancel out, so far guesses are still useful.
     - The hourly fix: hours that have already happened stop being guesses — their REAL
       reading goes into the average. At 20:00 in the evening quarter:
           average = (real 18:00 + real 19:00 + guesses for 20, 21, 22, 23) / 6
     - No agency sets a 6-hour PM2.5 limit; this is AirAware's own rule, between Canada's
       3-hour AQHI and the US EPA's 12-hour NowCast.

Inputs (from quarter_forecaster.QuarterForecaster.guesses):
    one row per (sensor, newest hour row "from_utc", hours ahead 1..6) with
    guess (ug/m3), pm_now (the newest hour's real PM2.5), pm_later (the real answer, only
    known when testing), target_utc (the hour being guessed).
"""
import numpy as np
import pandas as pd

import config

SPIKE_LINE = config.ORANGE_LINE      # 35 ug/m3: "unhealthy for sensitive groups" (US EPA levels)
SPIKE_HOURS = 3                      # the spike warning looks at the next 3 hours only
EXPOSURE_LINE = 30                   # ug/m3: a 6-hour quarter average of 30+ = a polluted quarter
QUARTER_HOURS = 6


def _local(t: pd.Series) -> pd.Series:
    return t.dt.tz_convert(config.TIMEZONE)


def spike(guesses: pd.DataFrame) -> pd.DataFrame:
    """One row per sensor per hourly check: the spike warning.

    For the check made right after the newest hour (made_at = newest hour + 1 hour) it takes
    the guesses for the next SPIKE_HOURS hours and asks: is any of them 35 or more?
    """
    g = guesses[guesses["ahead"] <= SPIKE_HOURS].copy()          # only the 1, 2, 3 hours-ahead guesses
    g["made_at"] = _local(g["from_utc"] + pd.Timedelta(hours=1))  # the newest hour is known 1 hour after it starts
    g["target"] = _local(g["target_utc"])
    keys = ["sensor_id", "made_at"]
    # The highest guess of the 3 hours, and WHICH hour it is (for the message "around 21:00").
    top = g.loc[g.groupby(keys)["guess"].idxmax(), keys + ["guess", "target"]].rename(
        columns={"guess": "spike_peak", "target": "spike_hour"})
    out = g.groupby(keys).agg(pm_now=("pm_now", "first"), hours=("ahead", "size"),
                              real_peak=("pm_later", "max")).reset_index().merge(top, on=keys)
    out = out[out["hours"] == SPIKE_HOURS]                       # all 3 hours must be there
    out["spike"] = out["spike_peak"] >= SPIKE_LINE               # THE SPIKE WARNING (yes / no)
    out["already_bad"] = out["pm_now"] >= SPIKE_LINE             # is the air bad right now?
    out["real_spike"] = out["real_peak"] >= SPIKE_LINE           # testing only: was it really?
    return out.drop(columns="hours")


def exposure(guesses: pd.DataFrame) -> pd.DataFrame:
    """One row per sensor per hourly check: the exposure warning for the CURRENT quarter.

    average = (real readings of the quarter's hours that already happened
               + guesses for the quarter's hours still to come) / 6
    """
    g = guesses.copy()
    g["made_at"] = _local(g["from_utc"] + pd.Timedelta(hours=1))
    g["target"] = _local(g["target_utc"])
    g["quarter"] = g["made_at"].dt.normalize() + pd.to_timedelta(g["made_at"].dt.hour // 6 * 6, unit="h")
    ahead_ = g[(g["target"] >= g["quarter"]) & (g["target"] < g["quarter"] + pd.Timedelta(hours=QUARTER_HOURS))]

    # The real reading of every hour (from the 1 hour-ahead rows: their answer IS that hour).
    real = guesses[guesses["ahead"] == 1].assign(hour=lambda x: _local(x["target_utc"]))
    real = real.drop_duplicates(["sensor_id", "hour"]).set_index(["sensor_id", "hour"])["pm_later"]
    # ... and the newest hour's own reading (pm_now of the row made from it).
    seen_now = guesses.assign(hour=lambda x: _local(x["from_utc"])).drop_duplicates(["sensor_id", "hour"]) \
        .set_index(["sensor_id", "hour"])["pm_now"]

    rows = []
    for (sensor_id, made_at, quarter), x in ahead_.groupby(["sensor_id", "made_at", "quarter"]):
        done = pd.date_range(quarter, made_at - pd.Timedelta(hours=1), freq="h") if made_at > quarter else []
        measured = [seen_now.get((sensor_id, h), np.nan) for h in done]       # hours already measured
        if len(done) + len(x) != QUARTER_HOURS or np.isnan(measured).any():
            continue                                                          # an hour is missing: skip
        estimate = (np.sum(measured) + x["guess"].sum()) / QUARTER_HOURS
        truth_hours = [real.get((sensor_id, quarter + pd.Timedelta(hours=k)), np.nan) for k in range(QUARTER_HOURS)]
        rows.append({"sensor_id": sensor_id, "made_at": made_at, "quarter": quarter,
                     "hours_measured": len(done),
                     "exposure_avg": estimate,                                 # the system's 6-hour average
                     "exposure": estimate >= EXPOSURE_LINE,                   # THE EXPOSURE WARNING
                     "copy_avg": (np.sum(measured) + x["pm_now"].iloc[0] * len(x)) / QUARTER_HOURS,
                     "real_avg": np.mean(truth_hours) if not np.isnan(truth_hours).any() else np.nan})
    out = pd.DataFrame(rows)
    out["real_exposure"] = out["real_avg"] >= EXPOSURE_LINE                   # testing only
    return out


def message(sensor: str, made_at: pd.Timestamp, spike_row=None, exposure_row=None) -> dict:
    """The text people get, in English and Arabic. Empty when there is nothing to say."""
    en, ar = [], []
    if exposure_row is not None and exposure_row["exposure"]:
        end = (exposure_row["quarter"] + pd.Timedelta(hours=QUARTER_HOURS)).strftime("%H:00")
        avg = int(round(exposure_row["exposure_avg"]))
        en.append(f"🟠 {sensor}: polluted air until {end} (about {avg} on average) — limit time outside")
        ar.append(f"🟠 {sensor}: هواء ملوث حتى {end} (المعدل حوالي {avg}) — قلّل وقتك في الخارج")
    if spike_row is not None and spike_row["spike"]:
        at = spike_row["spike_hour"].strftime("%H:00")
        peak = int(round(spike_row["spike_peak"]))
        if spike_row["already_bad"]:
            en.append(f"🔴 {sensor}: unhealthy air now, about {peak} expected around {at}")
            ar.append(f"🔴 {sensor}: الهواء غير صحي الآن، ومتوقع حوالي {peak} قرابة {at}")
        else:
            en.append(f"🔴 {sensor}: unhealthy air expected around {at} (about {peak})")
            ar.append(f"🔴 {sensor}: متوقع هواء غير صحي حوالي {at} (قرابة {peak})")
    return {"english": " | ".join(en), "arabic": " | ".join(ar)} if en else {}
