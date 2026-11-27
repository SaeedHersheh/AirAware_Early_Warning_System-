"""final-test — the final warning system, tested on the last 20 % of the days.

The system (model/warning_system.py): the corrector and the analog model, averaged.
Round 2 (27 Nov 2026) adds the PHYSICS CLUES to the corrector — calm hours in the last 6 h,
ventilation, temperature drop since the afternoon, inversion (temperature ~750 m up minus at
the ground) and upwind neighbours — and compares it with the system as it was (round 1:
weekly F1 0.49). The recent-error nudge is switched off (it added nothing in round 1).

The split (his choice): the first 80 % of the days are for learning, the last 20 % for testing.
  A. learned once   learn everything before the cut, then guess all test days
  B. weekly         learn everything before each test week, then guess that week (real use)
Each part is SAVED when it finishes (results/final_test_parts/), so a crash later does not
lose it and a rerun skips the parts already done.
Honest note: the last days (16-26 Nov) were already looked at in earlier tests.

Scores on the 5 main sensors: F1 for "the hour 3 hours ahead averages 35 or more", caught %,
right %, early warnings, and the average miss of the PM2.5 guess (ug/m3).

Writes results/final_test.csv and results/final_messages.csv (example warnings).
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.warning_system import WarningSystem, message
from airaware_ml.pipelines.predictor_test import scorecard
from airaware_ml.services import storage
from airaware_ml.services.open_meteo import OpenMeteoService

ALL_SENSORS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
MAIN = config.PATTERN_SENSORS
PARTS = config.RESULTS_DIR / "final_test_parts"
VERSION = "round2"                    # change this when the system changes, so old saved parts are not reused


def run() -> None:
    stations = storage.load_stations()
    names = stations.set_index("sensor_id")["name"]
    hourly = with_outside_data(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                             ALL_SENSORS, start=None), stations.set_index("sensor_id"))
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)

    # The cut: 80 % of the days of the main sensors are before it.
    main_days = hourly.loc[hourly["sensor_id"].isin(MAIN), "local"].dt.normalize()
    first, last = main_days.min(), main_days.max()
    cut = (first + config.LEARN_SHARE * (last - first)).normalize()
    print(f"Days {first:%d %b} - {last:%d %b}: learn before {cut:%d %b} (80 %), test from {cut:%d %b} (20 %)\n",
          flush=True)

    def part(name, learn_until, test_from, test_until):
        """Learn from everything before `learn_until`, guess [test_from, test_until). Saved."""
        path = PARTS / f"{VERSION}_{name}.pkl"
        if path.exists():
            print(f"{name}: already done, loading the saved result", flush=True)
            return pd.read_pickle(path)
        print(f"{name}: learn before {learn_until:%d %b}, guess {test_from:%d %b} - {test_until:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < test_until]
        table = predictor_table.build(known, PatternFinder().fit(known[known["local"] < learn_until]).weigh(known),
                                      stations)
        check = table[(table["issued"] >= test_from) & (table["issued"] < test_until) & table["sensor_id"].isin(MAIN)]
        result = (check.reset_index(drop=True), guess(table[table["issued"] + ahead < learn_until], check))
        PARTS.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(result, path)
        return result

    end = last + pd.Timedelta(days=1)
    results = [("A. learned once",) + part("A", cut, cut, end)]
    weeks = [part(f"B{i}", start, start, min(start + pd.Timedelta(days=7), end))
             for i, start in enumerate(pd.date_range(cut.tz_localize(None), last.tz_localize(None),
                                                     freq="7D", tz=config.TIMEZONE))]
    results.append(("B. weekly (real use)", pd.concat([c for c, _ in weeks], ignore_index=True),
                    pd.concat([a for _, a in weeks], ignore_index=True)))

    # ── scores ─────────────────────────────────────────────────────────────────
    rows, messages = [], []
    for label, check, answer in results:
        methods = {
            "FINAL + physics clues (NEW)": answer["combined_physics"],
            "FINAL as before (round 1)": answer["combined"],
            "corrector + physics alone": answer["corrector_physics"],
            "corrector alone": answer["corrector"],
            "analog alone": None,
            "formula alone": answer["formula"],
            "stays as now": check["pm_now"],
        }
        for method, guess_pm in methods.items():
            warn = answer["analog warn"].to_numpy(bool) if guess_pm is None else \
                (np.asarray(guess_pm) >= config.ORANGE_LINE)
            row = scorecard(check, warn, label, method, "MAIN 5")
            row["average miss ug/m3"] = None if guess_pm is None else \
                round(float(np.abs(np.asarray(guess_pm) - check["pm_later"].to_numpy()).mean()), 2)
            rows.append(row)
            for sensor_id in MAIN:
                k = (check["sensor_id"] == sensor_id).to_numpy()
                rows.append(scorecard(check[k], warn[k], label, method, names[sensor_id]))
        if label.startswith("B"):
            for _, row in check.assign(expected=answer["combined_physics"].to_numpy()).iterrows():
                m = message(row, names[row["sensor_id"]])
                if m:
                    messages.append({"issued": row["issued"].strftime("%d %b %H:%M"), "sensor": names[row["sensor_id"]],
                                     "guess": round(row["expected"]), "really": round(row["pm_later"]), **m})

    scores = pd.DataFrame(rows)
    storage.save_result("final_test.csv", scores)
    storage.save_result("final_messages.csv", pd.DataFrame(messages))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    show = ["test", "method", "orange moments", "caught %", "right %", "F1", "average miss ug/m3",
            "early warnings", "early warnings right %"]
    print(scores[scores["sensor"] == "MAIN 5"][show].to_string(index=False))
    per = scores[(scores["sensor"] != "MAIN 5") & scores["method"].isin(
        ["FINAL + physics clues (NEW)", "FINAL as before (round 1)"])]
    print("\nF1 per sensor:")
    print(per.pivot_table(index="sensor", columns=["test", "method"], values="F1").to_string())


def with_outside_data(hourly: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Add CAMS (PM2.5, desert dust) and the temperature ~750 m up, for every sensor and hour
    (from Open-Meteo, cached after the first download)."""
    start, end = hourly["local"].min(), hourly["local"].max()
    frames = []
    for sensor_id in hourly["sensor_id"].unique():
        s = stations.loc[sensor_id]
        service = OpenMeteoService(s["latitude"], s["longitude"])
        both = service.cams_history(start, end).merge(service.upper_air_history(start, end), on="hour_utc", how="outer")
        frames.append(both.assign(sensor_id=sensor_id))
    return hourly.merge(pd.concat(frames), on=["sensor_id", "hour_utc"], how="left")


def guess(learn: pd.DataFrame, check: pd.DataFrame) -> pd.DataFrame:
    """Both versions of the system learn on the same moments and guess the same check rows."""
    new = WarningSystem(physics=True).fit(learn, MAIN)
    old = WarningSystem(physics=False).fit(learn, MAIN)
    a_new, a_old = new.predict(check), old.predict(check)
    answer = pd.DataFrame({
        "combined_physics": a_new["combined"], "corrector_physics": a_new["corrector"],
        "combined": a_old["combined"], "corrector": a_old["corrector"],
        "formula": a_old["formula"], "analog warn": old.analog.predict(check)["warn"],
    }).reset_index(drop=True)
    print(f"   learned on {len(learn):,} moments", flush=True)
    return answer
