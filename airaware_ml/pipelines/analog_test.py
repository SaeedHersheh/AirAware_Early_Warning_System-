"""analog-test — the analog model ("most similar past evenings") against the formula.

The same honest splits as formula-model-test, on the 5 main sensors:
  a. weekly         for each week 26 Oct - 15 Nov: learn from everything before, guess the week
  b. dirty nights   nights before 16 Nov; 30 % of dirty and 30 % of clean nights hidden, the
                    12 hours on either side of each hidden night not learned from
  c. last weeks     16 - 26 Nov (learn before each week). These weeks were opened once in
                    round 1 of formula-model-test, so they are not brand new; shown anyway.
The analog model's settings (25 analogs, +-1 hour, card weights) were fixed before running.

Compared with the formula alone ("PM2.5 now x the usual change by that hour") and
"stays as now". Score: F1 for "the hour 3 hours ahead averages 35 or more", hour by hour.
For reference, the corrector with mixing height scored 0.55 (weekly) and 0.50 (dirty nights)
on the same validation splits.

Writes results/analog_test.csv.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.analog import AnalogModel
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.pipelines.predictor_test import scorecard
from airaware_ml.services import storage

SENSORS = config.PATTERN_SENSORS
VALIDATION_WEEKS = ["2026-10-26", "2026-11-02", "2026-11-09"]
LAST_WEEKS = ["2026-11-16", "2026-11-23"]
DIRTY_NIGHTS_BEFORE = "2026-11-16"


def run() -> None:
    names = storage.load_stations().set_index("sensor_id")["name"]
    hourly = factors.build(storage.load_readings(), storage.load_outdoor_weather(SENSORS), SENSORS, start=None)
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)
    results = [weeks(hourly, VALIDATION_WEEKS, ahead, "a. weekly"),
               dirty_nights(hourly, ahead),
               weeks(hourly, LAST_WEEKS, ahead, "c. last weeks (seen in round 1)")]

    rows = []
    for label, check, answer in results:
        main = check["sensor_id"].isin(SENSORS).to_numpy()
        for method, column in (("analog", "warn"), ("formula alone", "warn formula"),
                               ("stays as now", "warn as now")):
            warn = answer[column].to_numpy(bool)
            rows.append(scorecard(check[main], warn[main], label, method, "MAIN 5"))
            for sensor_id in SENSORS:
                k = (check["sensor_id"] == sensor_id).to_numpy()
                rows.append(scorecard(check[k], warn[k], label, method, names[sensor_id]))
    scores = pd.DataFrame(rows)
    storage.save_result("analog_test.csv", scores)

    pd.set_option("display.width", 250)
    show = ["test", "method", "orange moments", "caught %", "right %", "F1", "early warnings",
            "early warnings right %"]
    print(scores[scores["sensor"] == "MAIN 5"][show].to_string(index=False))
    print("\nF1 per sensor:")
    per = scores[scores["sensor"] != "MAIN 5"]
    print(per.pivot_table(index="sensor", columns=["test", "method"], values="F1").round(2).to_string())


def guess(learn: pd.DataFrame, check: pd.DataFrame) -> pd.DataFrame:
    model = AnalogModel().fit(learn)
    answer = model.predict(check)
    # The formula, learned from the same learning moments.
    usual = learn.groupby([learn["sensor_id"], learn["issued"].dt.hour])["pm_now"].median().clip(lower=1)
    now = usual.reindex(pd.MultiIndex.from_arrays([check["sensor_id"], check["issued"].dt.hour])).to_numpy()
    later = usual.reindex(pd.MultiIndex.from_arrays([check["sensor_id"], check["target_hour"].astype(int)])).to_numpy()
    ratio = np.where(np.isfinite(later / now), later / now, 1.0)
    answer["warn formula"] = check["pm_now"].to_numpy() * ratio >= config.ORANGE_LINE
    answer["warn as now"] = (check["pm_now"] >= config.ORANGE_LINE).to_numpy()
    print(f"   learned {len(learn):,} moments; warn line: chance >= {model.line} "
          f"(learning F1 {model.learning_f1})", flush=True)
    return answer


def weeks(hourly, starts, ahead, label):
    checks, answers = [], []
    for week in starts:
        start = pd.Timestamp(week, tz=config.TIMEZONE)
        end = start + pd.Timedelta(days=7)
        print(f"{label}: learn before {start:%d %b}, guess {start:%d %b} - {end:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < end]
        table = predictor_table.build(known, PatternFinder().fit(known[known["local"] < start]).weigh(known))
        check = table[(table["issued"] >= start) & (table["issued"] < end)]
        checks.append(check)
        answers.append(guess(table[table["issued"] + ahead < start], check))
    return label, pd.concat(checks), pd.concat(answers)


def dirty_nights(hourly, ahead):
    before = hourly[hourly["local"] < pd.Timestamp(DIRTY_NIGHTS_BEFORE, tz=config.TIMEZONE)]
    night = (before["local"] - pd.Timedelta(hours=12)).dt.normalize()          # noon-to-noon nights
    dirty = sorted(set(night[before["pm"] >= config.ORANGE_LINE]))
    clean = sorted(set(night) - set(dirty))
    rng = np.random.default_rng(0)
    pick_dirty = rng.choice(len(dirty), round(0.3 * len(dirty)), replace=False)
    pick_clean = rng.choice(len(clean), round(0.3 * len(clean)), replace=False)
    starts = pd.DatetimeIndex(sorted([dirty[i] for i in pick_dirty] + [clean[i] for i in pick_clean])) \
        + pd.Timedelta(hours=12)

    def within(times: pd.Series, before_h: int, after_h: int) -> np.ndarray:
        out = np.zeros(len(times), bool)
        for s in starts:
            out |= ((times >= s - pd.Timedelta(hours=before_h)) &
                    (times < s + pd.Timedelta(hours=24 + after_h))).to_numpy()
        return out

    print(f"b. dirty nights: {len(dirty)} dirty + {len(clean)} clean nights; hidden {len(starts)}", flush=True)
    table = predictor_table.build(before, PatternFinder().fit(before[~within(before["local"], 12, 12)]).weigh(before))
    learn = table[~within(table["issued"], 12, 12) & ~within(table["issued"] + ahead, 12, 12)]
    check = table[within(table["issued"], 0, 0)]
    return "b. dirty nights", check, guess(learn, check)
