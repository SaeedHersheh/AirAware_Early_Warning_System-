"""final-test — the final warning system, tested on the last 20 % of the days.

The system (model/warning_system.py): the corrector (with mixing height and CAMS) and the
analog model, averaged, plus the recent error carried forward. Settings fixed BEFORE running.

The split (his choice): the first 80 % of the days are for learning, the last 20 % for testing.
Two ways to run the test days:
  A. learned once   learn everything before the cut, then guess all test days
  B. weekly         learn everything before each test week, then guess that week
                    (how it would really run: retrained every week)
Honest note: the last days (16-26 Nov) were already looked at in earlier tests.

Scores on the 5 main sensors: F1 for "the hour 3 hours ahead averages 35 or more", plus
caught %, right %, and early warnings. The parts are shown next to the final system, so you
can see what each piece adds: corrector alone, analog alone, the formula, "stays as now".

Writes results/final_test.csv and results/final_messages.csv (example warnings from the test).
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.warning_system import WarningSystem, carry_recent_error, message
from airaware_ml.pipelines.predictor_test import scorecard
from airaware_ml.services import storage
from airaware_ml.services.open_meteo import OpenMeteoService

ALL_SENSORS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
MAIN = config.PATTERN_SENSORS


def run() -> None:
    stations = storage.load_stations().set_index("sensor_id")
    names = stations["name"]
    hourly = with_cams(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                     ALL_SENSORS, start=None), stations)
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)

    # The cut: 80 % of the days of the main sensors are before it.
    main_days = hourly.loc[hourly["sensor_id"].isin(MAIN), "local"].dt.normalize()
    first, last = main_days.min(), main_days.max()
    cut = (first + config.LEARN_SHARE * (last - first)).normalize()
    print(f"Days {first:%d %b} - {last:%d %b}: learn before {cut:%d %b} (80 %), test from {cut:%d %b} (20 %)\n",
          flush=True)

    # ── A. learned once ────────────────────────────────────────────────────────
    print("A. learned once ...", flush=True)
    table = make_table(hourly, hourly[hourly["local"] < cut])
    check = table[(table["issued"] >= cut) & table["sensor_id"].isin(MAIN)]
    results = [("A. learned once", check, guess(table[table["issued"] + ahead < cut], check))]

    # ── B. weekly ──────────────────────────────────────────────────────────────
    checks, answers = [], []
    for start in pd.date_range(cut.tz_localize(None), last.tz_localize(None), freq="7D", tz=config.TIMEZONE):
        end = start + pd.Timedelta(days=7)
        print(f"B. weekly: learn before {start:%d %b}, guess {start:%d %b} - {end:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < end]
        table = make_table(known, known[known["local"] < start])
        week = table[(table["issued"] >= start) & (table["issued"] < end) & table["sensor_id"].isin(MAIN)]
        checks.append(week)
        answers.append(guess(table[table["issued"] + ahead < start], week))
    # The weeks are joined with fresh row numbers (each week's table numbered its rows from 0).
    results.append(("B. weekly (real use)", pd.concat(checks).reset_index(drop=True),
                    pd.concat(answers).reset_index(drop=True)))

    # ── scores ─────────────────────────────────────────────────────────────────
    rows, messages = [], []
    for label, check, answer in results:
        answer["final"] = carry_recent_error(check, answer["combined"])     # + recent error
        methods = {
            "FINAL (both models + recent error)": answer["final"] >= config.ORANGE_LINE,
            "both models, no recent error": answer["combined"] >= config.ORANGE_LINE,
            "corrector alone": answer["corrector"] >= config.ORANGE_LINE,
            "analog alone": answer["analog warn"].astype(bool),
            "formula alone": answer["formula"] >= config.ORANGE_LINE,
            "stays as now": check["pm_now"] >= config.ORANGE_LINE,
        }
        for method, warn in methods.items():
            warn = np.asarray(warn, dtype=bool)
            rows.append(scorecard(check, warn, label, method, "MAIN 5"))
            for sensor_id in MAIN:
                k = (check["sensor_id"] == sensor_id).to_numpy()
                rows.append(scorecard(check[k], warn[k], label, method, names[sensor_id]))
        miss = {m: (answer[c] - check["pm_later"]).abs().mean() for m, c in
                (("final", "final"), ("formula", "formula"))}
        print(f"\n{label}: average miss of the PM2.5 guess - final {miss['final']:.1f}, "
              f"formula {miss['formula']:.1f} ug/m3")
        if label.startswith("B"):
            for idx, row in check.assign(expected=answer["final"]).iterrows():
                m = message(row, names[row["sensor_id"]])
                if m:
                    messages.append({"issued": row["issued"].strftime("%d %b %H:%M"), "sensor": names[row["sensor_id"]],
                                     "guess": round(row["expected"]), "really": round(row["pm_later"]), **m})

    scores = pd.DataFrame(rows)
    storage.save_result("final_test.csv", scores)
    storage.save_result("final_messages.csv", pd.DataFrame(messages))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    show = ["test", "method", "orange moments", "caught %", "right %", "F1", "early warnings",
            "early warnings right %"]
    print(scores[scores["sensor"] == "MAIN 5"][show].to_string(index=False))
    final = scores[scores["method"].str.startswith("FINAL") & (scores["sensor"] != "MAIN 5")]
    print("\nFINAL per sensor:")
    print(final[["test", "sensor", "orange moments", "caught %", "right %", "F1"]].to_string(index=False))
    if messages:
        print("\nExample warnings (weekly test):")
        print(pd.DataFrame(messages).tail(6)[["issued", "guess", "really", "english"]].to_string(index=False))


def with_cams(hourly: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Add CAMS PM2.5 and desert dust for every sensor and hour (from Open-Meteo, cached)."""
    start, end = hourly["local"].min(), hourly["local"].max()
    frames = []
    for sensor_id in hourly["sensor_id"].unique():
        s = stations.loc[sensor_id]
        cams = OpenMeteoService(s["latitude"], s["longitude"]).cams_history(start, end)
        frames.append(cams.assign(sensor_id=sensor_id))
    return hourly.merge(pd.concat(frames), on=["sensor_id", "hour_utc"], how="left")


def make_table(hourly: pd.DataFrame, finder_hours: pd.DataFrame) -> pd.DataFrame:
    """The pattern finder learns only from `finder_hours`; then the predictor's rows for every hour."""
    finder = PatternFinder().fit(finder_hours)
    return predictor_table.build(hourly, finder.weigh(hourly))


def guess(learn: pd.DataFrame, check: pd.DataFrame) -> pd.DataFrame:
    system = WarningSystem().fit(learn, MAIN)
    answer = system.predict(check)
    answer["analog warn"] = system.analog.predict(check)["warn"]
    print(f"   learned on {len(learn):,} moments; corrector uses {system.corrector.hold_back:.0%} of its "
          f"correction; analog warns from a {system.analog.line:.0%} chance", flush=True)
    return answer
