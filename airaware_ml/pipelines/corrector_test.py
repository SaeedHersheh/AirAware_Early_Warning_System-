"""corrector-test — is "formula x correction" better than the formula alone? Two tests.

Learning uses EVERY sensor (fix 4); scores are shown for all sensors, for the 5 main ones,
and for each main sensor. Compared with the formula alone and with "stays as now".

1. DIRTY-NIGHTS TEST  (his idea: make sure both learning and test get bad nights)
   * Days run from noon to noon, so a whole night (evening + early morning) stays together.
   * A "dirty night" = any main sensor had an hour at 35+ in it.
   * 30 % of the dirty nights AND 30 % of the clean nights are picked at random for the test;
     the rest is for learning. Whole nights only, never single hours.
   * A gap: the night before and after each test night is not used for learning either,
     so the weather of a test night cannot leak in.
   * The pattern finder is retrained on the learning nights only (the cards see no test night).
2. WEEKLY TEST  (copies real use): for every week from 26 Oct, learn from everything before
   it, then guess it.

Writes results/corrector_test.csv.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.corrector import Corrector
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.pipelines.predictor_test import WEEKLY_FROM, scorecard
from airaware_ml.services import storage

ALL_SENSORS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]     # every sensor except 15 (Ramallah)
TEST_SHARE = 0.30


def night_of(times: pd.Series) -> pd.Series:
    """The 'night' a moment belongs to: days run from noon to noon (18:00 and 03:00 the
    next morning belong to the same night)."""
    return (times - pd.Timedelta(hours=12)).dt.date


def run() -> None:
    names = storage.load_stations().set_index("sensor_id")["name"]
    readings = storage.load_readings()
    hourly = factors.build(readings, storage.load_outdoor_weather(ALL_SENSORS), ALL_SENSORS, start=None)
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)
    results = []

    # ── 1. dirty-nights test ───────────────────────────────────────────────────
    nights = night_of(hourly["local"])
    main = hourly["sensor_id"].isin(config.PATTERN_SENSORS)
    dirty = set(nights[main & (hourly["pm"] >= config.ORANGE_LINE)])
    every = sorted(set(nights))
    clean = [n for n in every if n not in dirty]
    rng = np.random.default_rng(0)
    test_nights = set(rng.choice(sorted(dirty), round(TEST_SHARE * len(dirty)), replace=False)) | \
        set(rng.choice(clean, round(TEST_SHARE * len(clean)), replace=False))
    gap = {n + pd.Timedelta(days=d) for n in test_nights for d in (-1, 1)}
    learn_nights = set(every) - test_nights - gap
    print(f"1. dirty-nights test: {len(dirty)} dirty nights, {len(clean)} clean; "
          f"test {len(test_nights)} nights ({len(test_nights & dirty)} dirty), "
          f"learning {len(learn_nights)} nights, gap {len(gap - test_nights)}", flush=True)

    finder = PatternFinder().fit(hourly[nights.isin(learn_nights)])
    table = predictor_table.build(hourly, finder.weigh(hourly))
    issued_night, target_night = night_of(table["issued"]), night_of(table["issued"] + ahead)
    learn = table[issued_night.isin(learn_nights) & target_night.isin(learn_nights)]
    check = table[issued_night.isin(test_nights)]
    results.append(("1. dirty nights", check) + guess(learn, check))

    # ── 2. weekly test ─────────────────────────────────────────────────────────
    checks, answers = [], []
    for start in pd.date_range(WEEKLY_FROM, hourly["local"].max().tz_localize(None), freq="7D", tz=config.TIMEZONE):
        end = start + pd.Timedelta(days=7)
        print(f"2. weekly test: learn before {start:%d %b}, guess {start:%d %b} - {end:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < end]
        table = predictor_table.build(known, PatternFinder().fit(known[known["local"] < start]).weigh(known))
        week_check = table[(table["issued"] >= start) & (table["issued"] < end)]
        answer, _ = guess(table[table["issued"] + ahead < start], week_check)
        checks.append(week_check), answers.append(answer)
    results.append(("2. weekly", pd.concat(checks), pd.concat(answers), None))

    # ── report ─────────────────────────────────────────────────────────────────
    rows = []
    for label, check, answer, _ in results:
        for method, warn in (("corrector", answer["warn"]), ("formula alone", answer["warn formula"]),
                             ("stays as now", check["pm_now"] >= config.ORANGE_LINE)):
            warn = np.asarray(warn, dtype=bool)
            rows.append(scorecard(check, warn, label, method, "ALL 14"))
            main = check["sensor_id"].isin(config.PATTERN_SENSORS).to_numpy()
            rows.append(scorecard(check[main], warn[main], label, method, "MAIN 5"))
            for sensor_id in config.PATTERN_SENSORS:
                k = (check["sensor_id"] == sensor_id).to_numpy()
                rows.append(scorecard(check[k], warn[k], label, method, names[sensor_id]))
        miss_c = (answer["expected"] - check["pm_later"]).abs().mean()
        miss_f = (answer["formula"] - check["pm_later"]).abs().mean()
        print(f"\n{label}: average miss of the PM2.5 guess - corrector {miss_c:.1f}, formula {miss_f:.1f} ug/m3")
    scores = pd.DataFrame(rows)
    storage.save_result("corrector_test.csv", scores)

    pd.set_option("display.width", 250)
    show = ["test", "method", "sensor", "orange moments", "caught %", "right %", "F1",
            "early warnings", "early warnings right %"]
    print(scores[scores["sensor"].isin(["ALL 14", "MAIN 5"])][show].to_string(index=False))
    print("\nF1 per main sensor:")
    per = scores[~scores["sensor"].isin(["ALL 14", "MAIN 5"])]
    print(per.pivot_table(index="sensor", columns=["test", "method"], values="F1").round(2).to_string())


def guess(learn: pd.DataFrame, check: pd.DataFrame):
    corrector = Corrector().fit(learn)
    print(f"   learned on {len(learn):,} moments ({int(learn['orange'].sum())} dirty); "
          f"correction used: {corrector.hold_back:.0%} (learning F1 by hold-back: {corrector.learning_f1})",
          flush=True)
    return corrector.predict(check), corrector
