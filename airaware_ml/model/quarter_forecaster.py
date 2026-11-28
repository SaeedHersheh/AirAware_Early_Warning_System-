"""QuarterForecaster — "will this quarter of the day turn unhealthy?", updated every hour (27 Nov 2026).

The day is cut into 4 quarters (local time):
    00:00-05:59   06:00-11:59   12:00-17:59   18:00-23:59

HOW IT RUNS (like a cron job, once an hour)
  * At the start of a quarter (e.g. 18:00) it gives a guess for every hour of that quarter:
        "19:00 ~ 22, 20:00 ~ 30, 21:00 ~ 41 ... -> yes, unhealthy around 21:00"
  * Every hour after that it looks at the hour that has just ended (the newest reading) and
    guesses the hours that are LEFT in the quarter again. The models do not change (no new
    weights) — only the guesses, because the newest reading goes in.
  * Optional "nudge": it also checks how wrong it was about the hour that just ended and
    moves the remaining guesses part of that way ("I said 30, it was 45 -> I am too low
    tonight"). How much (NUDGE) is chosen on learning days, never on test days.

WHERE THE GUESSES COME FROM
  One WarningSystem (corrector + analog, model/warning_system.py) for each distance:
  1 hour ahead, 2 hours ahead, ... 6 hours ahead. A quarter has at most 6 hours left, so 6
  models cover every question. Each is the same system we already tested for 3 hours, just
  learned on "what happened N hours later".

TIME, EXACTLY
  An hour row "17:00" is the average of 17:00-17:59, so it is known at 18:00. At 18:00 the
  forecaster uses row 17:00 and guesses rows 18:00 (1 h ahead) ... 23:00 (6 h ahead).
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.model.warning_system import WarningSystem

HOURS_AHEAD = range(1, 7)          # a quarter has at most 6 hours left
EXTRA = ["now_vs_day"]             # has the build-up started? (from the "dirty afternoon" check)
NUDGES = [0.0, 0.25, 0.5, 0.75, 1.0]


def quarter_of(local: pd.Series) -> pd.Series:
    """The start of the quarter each local time falls in (00, 06, 12 or 18 o'clock)."""
    return local.dt.normalize() + pd.to_timedelta(local.dt.hour // 6 * 6, unit="h")


class QuarterForecaster:
    def __init__(self, extra: list = None):
        """extra: the corrector's extra inputs (default EXTRA; the 15-minute version adds the
        shape of the hour, core/half_hour.SHAPE)."""
        self.systems = {}                 # hours ahead -> WarningSystem
        self.extra = extra or EXTRA

    def fit(self, tables: dict, main_sensors: list) -> "QuarterForecaster":
        """tables: hours ahead -> learning table (core/predictor_table.build(..., ahead=N))."""
        for ahead, table in tables.items():
            self.systems[ahead] = WarningSystem(physics=True, extra=self.extra).fit(table, main_sensors)
            print(f"   learned the {ahead}-hour model on {len(table):,} moments", flush=True)
        return self

    def guesses(self, tables: dict) -> pd.DataFrame:
        """Every guess for every check moment and every distance, as one long list:
        sensor, the hour row it was made from, how far ahead, the target hour, guess, truth."""
        parts = []
        for ahead, table in tables.items():
            g = self.systems[ahead].predict(table)
            parts.append(pd.DataFrame({
                "sensor_id": table["sensor_id"].to_numpy(),
                "from_utc": table["issued_utc"].to_numpy(),       # the newest hour row used
                "pm_now": table["pm_now"].to_numpy(),
                "ahead": ahead,
                "guess": g["combined"].to_numpy(),                # corrector x analog, middle
                "corrector": g["corrector"].to_numpy(),           # the predictor: formula x learned correction
                "analog": g["analog"].to_numpy(),                 # the 25 most similar past evenings
                "formula": g["formula"].to_numpy(),               # the formula alone (before the correction)
                "card_dir": table["card wind direction"].to_numpy(),   # the card for the target hour (%)
                "card_speed": table["card wind speed"].to_numpy(),
                "card_hum": table["card humidity"].to_numpy(),
                "pm_later": table["pm_later"].to_numpy(),
            }))
        out = pd.concat(parts, ignore_index=True)
        out["from_utc"] = pd.to_datetime(out["from_utc"], utc=True)
        out["target_utc"] = out["from_utc"] + pd.to_timedelta(out["ahead"], unit="h")
        return out


def updates(guesses: pd.DataFrame, nudge: float = 0.0) -> tuple:
    """Turn the long list of guesses into what the cron job would have said each hour.

    Returns (hours, updates):
      hours    one row per (update, remaining hour): its guess, nudged if asked
      updates  one row per update = one sensor at one clock hour, about the rest of its quarter:
               made_at   local clock time of the update (newest row + 1 hour)
               quarter   start of the quarter it is about
               first     True for the update made at the start of the quarter
               clean_now True if the newest hour was under 35 (the update can still warn EARLY)
               guess_max the highest guess for the hours left  -> warn if >= 35
               truth_max the highest real PM2.5 in the hours left -> dirty if >= 35
    """
    g = guesses.copy()
    g["made_at"] = (g["from_utc"] + pd.Timedelta(hours=1)).dt.tz_convert(config.TIMEZONE)
    g["target"] = g["target_utc"].dt.tz_convert(config.TIMEZONE)
    g["quarter"] = quarter_of(g["made_at"])
    g = g[quarter_of(g["target"]) == g["quarter"]].copy()         # only the hours left in THIS quarter

    if nudge:
        # How wrong was the 1-hour guess about the hour that has just ended?
        one = guesses[guesses["ahead"] == 1]
        err = pd.Series(np.log(one["pm_later"].clip(lower=1) / one["guess"].clip(lower=1)).to_numpy(),
                        index=pd.MultiIndex.from_arrays([one["sensor_id"], one["target_utc"]]))
        just_ended = pd.MultiIndex.from_arrays([g["sensor_id"], g["from_utc"]])
        e = err.reindex(just_ended).fillna(0.0).to_numpy()
        g["guess"] = g["guess"] * np.exp(nudge * e)

    keys = ["sensor_id", "made_at", "quarter"]
    u = g.groupby(keys).agg(pm_now=("pm_now", "first"), hours_left=("ahead", "size"),
                            guess_max=("guess", "max"), truth_max=("pm_later", "max")).reset_index()
    u["first"] = u["made_at"] == u["quarter"]
    u["clean_now"] = u["pm_now"] < config.ORANGE_LINE
    u["warn"] = u["guess_max"] >= config.ORANGE_LINE
    u["dirty"] = u["truth_max"] >= config.ORANGE_LINE
    return g, u
