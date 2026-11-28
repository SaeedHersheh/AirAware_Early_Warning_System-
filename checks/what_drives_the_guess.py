"""How much does each kind of information weigh in the FINAL guess? (27 Nov 2026)

The same fair split as the pattern cards (Shapley values), but now for the final system
(corrector + analog). Its inputs are put in 5 groups:

  PM now          the latest hour's PM2.5
  past hours      how the PM2.5 got here: 1 and 3 hours ago, the last 24 hours, the last 3 days,
                  climbing or falling, now vs today's own level
  other sensors   the other sensors vs their usual, and the dirty sensors upwind
  weather + card  the sensor's card for the target hour, the night lid (mixing height,
                  ventilation, inversion, calm hours, temperature drop), humidity
  CAMS            regional haze and desert dust coming

"Switching a group off" = giving it an ORDINARY value instead (the learning-days median for
that sensor at that time of day). Every combination of groups on/off is asked (2^5 = 32) and
each group gets its fair share of the change. The shares add up exactly to
"final guess / ordinary guess".

Models learn once on days before 30 October; the shares are measured on 30 Oct - 26 Nov
(main 5 sensors), for 1, 3 and 6 hours ahead.
Run:  python checks/what_drives_the_guess.py
"""
import sys
from itertools import combinations
from math import factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.warning_system import WarningSystem
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.services import storage

CUT = pd.Timestamp("2026-10-30", tz=config.TIMEZONE)
END = pd.Timestamp("2026-11-27", tz=config.TIMEZONE)
GROUPS = {
    "PM now": ["pm_now"],
    "past hours": ["pm_1h_ago", "pm_3h_ago", "avg_24h", "avg_3d", "change_1h", "change_3h", "now_vs_3d",
                   "now_vs_24h", "now_vs_day"],
    "other sensors": ["others_now", "others_vs_usual", "upwind_dirty"],
    "weather + card": ["card wind direction", "card wind speed", "card humidity", "card time of day", "card total",
                       "mixing_later", "mixing_change", "calm_hours_6h", "ventilation", "temp_drop", "inversion",
                       "humidity_later"],
    "CAMS": ["cams_change", "cams_dust"],
}


def ordinary_values(learn: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """For each row: every input's learning-days median for the same sensor and hour of the day."""
    cols = [c for g in GROUPS.values() for c in g]
    med = learn.assign(h=learn["issued"].dt.hour).groupby(["sensor_id", "h"])[cols].median()
    key = pd.MultiIndex.from_arrays([rows["sensor_id"], rows["issued"].dt.hour])
    return pd.DataFrame(med.reindex(key).to_numpy(), columns=cols, index=rows.index)


def shapley(system: WarningSystem, rows: pd.DataFrame, ordinary: pd.DataFrame) -> pd.DataFrame:
    names = list(GROUPS)
    n = len(names)
    value = {}
    for k in range(n + 1):
        for on in combinations(names, k):
            x = rows.copy()
            for g in names:
                if g not in on:
                    for c in GROUPS[g]:
                        x[c] = ordinary[c].fillna(x[c])
            value[frozenset(on)] = np.log(system.predict(x)["combined"].clip(lower=1)).to_numpy()
    out = pd.DataFrame(index=rows.index)
    for g in names:
        others = [o for o in names if o != g]
        total = np.zeros(len(rows))
        for k in range(n):
            for s in combinations(others, k):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                total += w * (value[frozenset(s) | {g}] - value[frozenset(s)])
        out[g] = total
    out["ordinary guess"] = np.exp(value[frozenset()])
    out["final guess"] = np.exp(value[frozenset(names)])
    return out


def main() -> None:
    stations = storage.load_stations()
    hourly = with_outside_data(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                             ALL_SENSORS, start=None), stations.set_index("sensor_id"))
    hourly = hourly[hourly["local"] < END]
    pushes = PatternFinder().fit(hourly[hourly["local"] < CUT]).weigh(hourly)
    pd.set_option("display.width", 200)
    for ahead in [1, 3, 6]:
        t = predictor_table.build(hourly, pushes, stations, ahead=ahead)
        learn = t[t["issued"] + pd.Timedelta(hours=ahead) < CUT]
        rows = t[(t["issued"] >= CUT) & t["sensor_id"].isin(config.PATTERN_SENSORS)]
        system = WarningSystem(physics=True, extra=["now_vs_day"]).fit(learn, config.PATTERN_SENSORS)
        s = shapley(system, rows, ordinary_values(learn, rows))
        size = s[list(GROUPS)].abs()
        share = (100 * size.mean() / size.mean().sum()).round(0)
        print(f"\n===== {ahead} hour(s) ahead — {len(rows):,} test moments =====")
        print("share of all pushing (how much each group moves the guess, on average):")
        print(share.to_string())
        groups = {"turned bad (35+), air clean now": (rows["pm_later"] >= 35) & (rows["pm_now"] < 35),
                  "already bad now": rows["pm_now"] >= 35}
        for label, k in groups.items():
            push = 100 * (np.exp(s.loc[k.to_numpy(), list(GROUPS)].mean()) - 1)
            print(f"average push when {label} ({int(k.sum())} moments): "
                  + ", ".join(f"{g} {v:+.0f}%" for g, v in push.round(0).items())
                  + f"   | ordinary {s.loc[k.to_numpy(), 'ordinary guess'].median():.0f} -> final "
                  f"{s.loc[k.to_numpy(), 'final guess'].median():.0f}, real {rows.loc[k, 'pm_later'].median():.0f}")


if __name__ == "__main__":
    main()
