"""formula-model-test — choose the best "formula x correction" version HONESTLY, then test it once.

Rules decided BEFORE running (27 Nov 2026):
  * The last two weeks (16 - 26 Nov) are SEALED: nothing is chosen on them.
  * Versions are compared only on the earlier data (validation), two ways:
      a. weekly      for each week from 26 Oct to 15 Nov: learn from everything before it,
                     then guess it (copies real use)
      b. dirty nights  nights before 16 Nov; 30 % of the dirty nights and 30 % of the clean
                     nights are hidden; the 12 hours before and after each hidden night are
                     not used for learning (so its weather cannot leak in); everything else
                     is learned (about two thirds of the nights)
  * The chosen version = the best average F1 of (a) and (b) on the 5 main sensors.
  * Then the sealed weeks are opened once (learn before each week, guess it) and the chosen
    version's score there is THE result. The other versions are shown for openness only.
  * Score: F1 for "the hour 3 hours ahead averages 35 or more", hour by hour, warning at 35.

Versions (model/corrector.py):
  as tested          the corrector from the last test
  unbiased           + the unbiased back-conversion (guesses were coming out too low)
  unbiased + line    + hours near the 35 line count more while learning
  unbiased + line + bags   + the average of 5 models learned on resampled days
compared with the formula alone and "stays as now".

Writes results/formula_model_test.csv.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.corrector import Corrector
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.pipelines.predictor_test import scorecard
from airaware_ml.services import storage

ALL_SENSORS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
VALIDATION_WEEKS = ["2026-10-26", "2026-11-02", "2026-11-09"]
SEALED_WEEKS = ["2026-11-16", "2026-11-23"]
SEALED_FROM = "2026-11-16"
# Round 1 (27 Nov 2026) compared "as tested", "unbiased", "unbiased + line" and
# "unbiased + line + bags"; the last one was chosen (validation 0.52) and scored 0.27 on the
# sealed weeks (formula 0.22). Round 2 asks one question: does the MIXING HEIGHT help?
# Honest note: the sealed weeks were opened once in round 1, so they are no longer brand
# new; the choice is still made on validation only, before they are looked at again.
VERSIONS = {
    "chosen (no mixing height)": dict(unbiased=True, near_line=True, bags=5),
    "chosen + mixing height": dict(unbiased=True, near_line=True, bags=5, mixing=True),
}


def run() -> None:
    names = storage.load_stations().set_index("sensor_id")["name"]
    hourly = factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS), ALL_SENSORS,
                           start=None)
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)
    sealed_from = pd.Timestamp(SEALED_FROM, tz=config.TIMEZONE)

    # ── a. validation weeks ────────────────────────────────────────────────────
    weekly = run_weeks(hourly, VALIDATION_WEEKS, ahead, "a. weekly")

    # ── b. validation dirty nights (all before the sealed weeks) ───────────────
    before = hourly[hourly["local"] < sealed_from]
    night = (before["local"] - pd.Timedelta(hours=12)).dt.normalize()          # noon-to-noon nights
    main = before["sensor_id"].isin(config.PATTERN_SENSORS)
    dirty = sorted(set(night[main & (before["pm"] >= config.ORANGE_LINE)]))
    clean = sorted(set(night) - set(dirty))
    rng = np.random.default_rng(0)
    pick_dirty = rng.choice(len(dirty), round(0.3 * len(dirty)), replace=False)
    pick_clean = rng.choice(len(clean), round(0.3 * len(clean)), replace=False)
    hidden = sorted([dirty[i] for i in pick_dirty] + [clean[i] for i in pick_clean])
    starts = pd.DatetimeIndex(hidden) + pd.Timedelta(hours=12)                # each night: noon to noon
    blocked = [(s - pd.Timedelta(hours=12), s + pd.Timedelta(hours=36)) for s in starts]   # night + 12 h each side

    def touches(times: pd.Series) -> np.ndarray:
        """True for moments inside a hidden night or the 12 hours on either side of it."""
        out = np.zeros(len(times), bool)
        for a, b in blocked:
            out |= ((times >= a) & (times < b)).to_numpy()
        return out

    def inside_night(times: pd.Series) -> np.ndarray:
        """True for moments inside a hidden night (noon to noon)."""
        out = np.zeros(len(times), bool)
        for s in starts:
            out |= ((times >= s) & (times < s + pd.Timedelta(hours=24))).to_numpy()
        return out

    learn_hours = before[~touches(before["local"])]
    print(f"b. dirty nights: {len(dirty)} dirty + {len(clean)} clean nights before 16 Nov; hidden "
          f"{len(hidden)} ({sum(n in set(dirty) for n in hidden)} dirty); learning on "
          f"{learn_hours['local'].dt.normalize().nunique()} days of hours", flush=True)
    table = predictor_table.build(before, PatternFinder().fit(learn_hours).weigh(before))
    learn = table[~touches(table["issued"]) & ~touches(table["issued"] + ahead)]
    check = table[inside_night(table["issued"])]
    nights = [("b. dirty nights", check, guess_all(learn, check))]

    # ── choose on validation only ──────────────────────────────────────────────
    validation = [weekly] + nights
    score = {}
    for version in list(VERSIONS) + ["formula alone"]:
        f1s = [main_f1(check, answers[version]) for _, check, answers in validation]
        score[version] = float(np.mean(f1s))
        print(f"   validation F1 (main 5) {version:24s} weekly {f1s[0]:.3f}  dirty nights {f1s[1]:.3f}  "
              f"average {score[version]:.3f}", flush=True)
    chosen = max(VERSIONS, key=score.get)
    print(f"\nCHOSEN on validation: {chosen}\n", flush=True)

    # ── open the sealed weeks once ─────────────────────────────────────────────
    sealed = run_weeks(hourly, SEALED_WEEKS, ahead, "c. SEALED final weeks")

    rows = []
    for label, check, answers in validation + [sealed]:
        for method, warn in methods(check, answers, chosen):
            main = check["sensor_id"].isin(config.PATTERN_SENSORS).to_numpy()
            rows.append(scorecard(check[main], warn[main], label, method, "MAIN 5"))
            rows.append(scorecard(check, warn, label, method, "ALL 14"))
            for sensor_id in config.PATTERN_SENSORS:
                k = (check["sensor_id"] == sensor_id).to_numpy()
                rows.append(scorecard(check[k], warn[k], label, method, names[sensor_id]))
    scores = pd.DataFrame(rows)
    scores.insert(0, "chosen version", chosen)
    storage.save_result("formula_model_test.csv", scores)

    pd.set_option("display.width", 250)
    show = ["test", "method", "orange moments", "caught %", "right %", "F1", "early warnings",
            "early warnings right %"]
    print(scores[scores["sensor"] == "MAIN 5"][show].to_string(index=False))
    final = scores[(scores["test"] == "c. SEALED final weeks") & (scores["method"] == f"{chosen} (chosen)")]
    print("\nTHE RESULT (sealed weeks, chosen version), per sensor:")
    print(final[["sensor", "orange moments", "caught %", "right %", "F1", "early warnings right %"]].to_string(index=False))


def run_weeks(hourly, weeks, ahead, label):
    checks, answers = [], {}
    for week in weeks:
        start = pd.Timestamp(week, tz=config.TIMEZONE)
        end = start + pd.Timedelta(days=7)
        print(f"{label}: learn before {start:%d %b}, guess {start:%d %b} - {end:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < end]
        table = predictor_table.build(known, PatternFinder().fit(known[known["local"] < start]).weigh(known))
        check = table[(table["issued"] >= start) & (table["issued"] < end)]
        week_answers = guess_all(table[table["issued"] + ahead < start], check)
        checks.append(check)
        for k, v in week_answers.items():
            answers.setdefault(k, []).append(v)
    return label, pd.concat(checks), {k: pd.concat(v) for k, v in answers.items()}


def guess_all(learn, check) -> dict:
    """Every version's answer for the check rows (learned on `learn`)."""
    answers = {}
    for version, options in VERSIONS.items():
        corrector = Corrector(**options).fit(learn)
        answers[version] = corrector.predict(check)
        print(f"   {version:24s} correction used {corrector.hold_back:.0%}, unbiased x{corrector.smear:.2f}",
              flush=True)
    first = next(iter(VERSIONS))
    answers["formula alone"] = answers[first].assign(warn=answers[first]["warn formula"])
    return answers


def methods(check, answers, chosen):
    yield f"{chosen} (chosen)", answers[chosen]["warn"].to_numpy(bool)
    for version in VERSIONS:
        if version != chosen:
            yield f"{version} (not chosen)", answers[version]["warn"].to_numpy(bool)
    yield "formula alone", answers["formula alone"]["warn"].to_numpy(bool)
    yield "stays as now", (check["pm_now"] >= config.ORANGE_LINE).to_numpy()


def main_f1(check, answer) -> float:
    k = check["sensor_id"].isin(config.PATTERN_SENSORS).to_numpy()
    return scorecard(check[k], answer["warn"].to_numpy(bool)[k], "", "", "")["F1"]
