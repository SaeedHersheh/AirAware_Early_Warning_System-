"""quarter15-test — the quarter forecaster on 15-minute detail (27 Nov 2026). Three changes:

  1. UNHEALTHY = 30 MINUTES OF UNHEALTHY AIR. An hour counts when its worst half hour
     averages 35+ (core/half_hour.py), not only when the whole hour does. The models learn
     to guess that worst half hour.
  2. UPDATES EVERY 15 MINUTES. At 18:00, 18:15, 18:30, 18:45 ... the newest "hour" is the
     last 60 minutes (17:15-18:15 at 18:15), and the guesses are for the next 60-minute
     windows that start inside the quarter.
  3. THE SHAPE OF THE HOUR, in percentages: last reading vs the hour, highest reading vs the
     hour, last reading vs the first — is it climbing right now?

Same honest test as quarter-test: learn ONCE on everything before 30 October (models learn
on whole clock hours), then replay 30 October - 26 November every 15 minutes.

Compared on the SAME new definition of unhealthy:
  NEW every 15 min      the new system, all its answers
  NEW on the hour       only its answers at :00 (to compare like with like)
  OLD on the hour       the old quarter forecaster (hour averages, no shape), its saved
                        guesses, scored on the new definition
  stays as now / always yes

Writes results/quarter15_test.csv, results/quarter15_examples.txt.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import half_hour, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.quarter_forecaster import EXTRA, HOURS_AHEAD, QuarterForecaster, updates
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.pipelines.quarter_test import PARTS as OLD_PARTS, VERSION as OLD_VERSION, per_quarter, stories
from airaware_ml.pipelines.quarter_levels_test import score
from airaware_ml.services import storage

MAIN = config.PATTERN_SENSORS
PARTS = config.RESULTS_DIR / "quarter15_parts"
VERSION = "v1"
OFFSETS = [0, 15, 30, 45]                         # minutes past the hour
CUT = pd.Timestamp("2026-10-30", tz=config.TIMEZONE)   # same cut as quarter-test


def run() -> None:
    stations = storage.load_stations()
    names = stations.set_index("sensor_id")["name"]
    readings = storage.load_readings()
    weather = storage.load_outdoor_weather(ALL_SENSORS)
    by_id = stations.set_index("sensor_id")
    end = pd.Timestamp("2026-11-27", tz=config.TIMEZONE)

    guesses = test_guesses(readings, weather, by_id, stations, end)
    hours, u = updates(guesses)
    u["minute"] = u["made_at"].dt.minute

    # the OLD system's saved guesses, scored on the NEW definition (worst half hour of each clock hour)
    half = half_hour.hourly_detail(readings, MAIN, 0).set_index(["sensor_id", "hour_utc"])["pm_half"]
    old = pd.read_pickle(OLD_PARTS / f"{OLD_VERSION}_test.pkl")
    old["pm_later"] = half.reindex(pd.MultiIndex.from_arrays([old["sensor_id"], old["target_utc"]])).to_numpy()
    old = old.dropna(subset=["pm_later"])
    old_hours, old_u = updates(old)

    days = (end - CUT).days
    sensor_weeks = len(MAIN) * days / 7
    rows = []
    sets = {"NEW every 15 min": (u, hours), "NEW on the hour": (u[u["minute"] == 0], hours[hours["made_at"].dt.minute == 0]),
            "OLD on the hour": (old_u, old_hours)}
    for label, (uu, hh) in sets.items():
        ways = {"model": uu["warn"].to_numpy(bool), "stays as now": (uu["pm_now"] >= config.ORANGE_LINE).to_numpy(),
                "always yes": np.ones(len(uu), bool)}
        for way, warn in ways.items():
            for group, k in {"all answers": np.ones(len(uu), bool), "early (clean when asked)": uu["clean_now"].to_numpy(bool),
                             "quarter start": uu["first"].to_numpy(bool)}.items():
                rows.append({"system": label, "way": way, "group": group, **score(uu["dirty"].to_numpy(bool)[k], warn[k])})
        q = per_quarter(uu.assign(warn=uu["warn"]), hh, sensor_weeks)
        rows.append({"system": label, "way": "model", "group": "per dirty quarter", **q})
        for band, (lo, hi) in {"orange 35-55": (35, 55), "red 55+": (55, 1e9)}.items():
            k = ((uu["truth_max"] >= lo) & (uu["truth_max"] < hi)).to_numpy()
            e = k & uu["clean_now"].to_numpy(bool)
            w = uu["warn"].to_numpy(bool)
            rows.append({"system": label, "way": "model", "group": f"{band}", "answers": int(k.sum()),
                         "caught %": round(100 * w[k].mean()), "caught while clean %": round(100 * w[e].mean()) if e.any() else None})
    for sensor_id, part in u.groupby("sensor_id"):
        rows.append({"system": "NEW every 15 min", "way": "model", "group": f"sensor {names[sensor_id]}",
                     **score(part["dirty"].to_numpy(bool), part["warn"].to_numpy(bool))})
    scores = pd.DataFrame(rows)
    storage.save_result("quarter15_test.csv", scores)
    examples = stories(hours, u, names)
    (config.RESULTS_DIR / "quarter15_examples.txt").write_text(examples, encoding="utf-8")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for group in ["all answers", "early (clean when asked)", "quarter start"]:
        print(f"--- {group} ---")
        print(scores[scores["group"] == group][["system", "way", "answers", "dirty answers", "caught %", "right %", "F1", "TSS"]]
              .to_string(index=False))
    print("--- per dirty quarter (model) ---")
    q = scores[scores["group"] == "per dirty quarter"]
    print(q.drop(columns=[c for c in q.columns if q[c].isna().all()]).to_string(index=False))
    print("--- by how bad (model) ---")
    print(scores[scores["group"].isin(["orange 35-55", "red 55+"])][["system", "group", "answers", "caught %", "caught while clean %"]]
          .to_string(index=False))
    print("--- per sensor (NEW every 15 min) ---")
    print(scores[scores["group"].str.startswith("sensor")][["group", "dirty answers", "caught %", "right %", "F1"]].to_string(index=False))
    print("\n" + examples[:6000])


def test_guesses(readings, weather, by_id, stations, end) -> pd.DataFrame:
    """Learn before the cut on whole clock hours; guess the test weeks from every 15-minute moment. Saved."""
    path = PARTS / f"{VERSION}_test.pkl"
    if path.exists():
        print("already done, loading the saved guesses", flush=True)
        return pd.read_pickle(path)
    print(f"learn before {CUT:%d %b}, guess {CUT:%d %b} - {end:%d %b} every 15 minutes ...", flush=True)
    hourly = {o: with_outside_data(half_hour.shifted_hourly(readings, weather, ALL_SENSORS, o), by_id) for o in OFFSETS}
    hourly = {o: h[h["local"] < end].reset_index(drop=True) for o, h in hourly.items()}
    h0 = hourly[0]
    finder = PatternFinder().fit(h0[h0["local"] < CUT])
    cards = h0[["sensor_id", "hour_utc"]].join(finder.weigh(h0))          # the card pushes of each clock hour
    print("   cards weighed", flush=True)

    learn, parts = {}, []
    for o in OFFSETS:
        h = hourly[o]
        pushes = h[["sensor_id", "hour_utc"]].merge(cards, on=["sensor_id", "hour_utc"], how="left")
        pushes.index = h.index                    # sliding hour ending at :o uses the card of the clock hour it starts in
        check = {}
        for ahead in HOURS_AHEAD:
            t = predictor_table.build(h, pushes.drop(columns=["sensor_id", "hour_utc"]), stations, ahead=ahead, target="pm_half")
            if o == 0:
                learn[ahead] = t[t["issued"] + pd.Timedelta(hours=ahead) < CUT]
            made_at = t["issued"] + pd.Timedelta(hours=1, minutes=o)
            check[ahead] = t[(made_at >= CUT) & (made_at < end) & t["sensor_id"].isin(MAIN)]
        print(f"   tables for :{o:02d} built", flush=True)
        parts.append((o, check))
    forecaster = QuarterForecaster(extra=EXTRA + half_hour.SHAPE).fit(learn, MAIN)
    out = []
    for o, check in parts:
        g = forecaster.guesses(check)
        g["from_utc"] += pd.Timedelta(minutes=o)          # back to real clock time
        g["target_utc"] += pd.Timedelta(minutes=o)
        g["offset"] = o
        out.append(g)
    guesses = pd.concat(out, ignore_index=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(guesses, path)
    return guesses
