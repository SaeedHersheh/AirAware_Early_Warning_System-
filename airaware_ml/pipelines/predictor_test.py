"""predictor-test — STEP 3 of the predictor: the honest test on moments it never saw.

Three tests:
  a. 21 hidden days   the same 7 random whole days per month as the pattern finder's test.
                      The pattern finder is retrained WITHOUT them first, so the cards the
                      predictor reads contain nothing from the test days either.
  b. last weeks       learn once before 9 Nov, then guess 9-26 Nov without updating.
                      Harsher than real use (no retraining for 2.5 weeks).
  c. weekly retrain   copies real use: for every week from 26 Oct on, learn from EVERYTHING
                      before that week (pattern finder and predictor), then guess that week.

The predictor is compared with two simple rules:
  stays as now        warn if PM2.5 is orange (35+) right now
  now + daily rhythm  take PM2.5 now and scale it by the sensor's usual change between this
                      hour and the target hour (learned from the learning days); warn if 35+

Scores (orange = 35+ three hours later):
  caught %            of the moments that turned orange, how many were warned about
  right %             of the warnings, how many turned orange
  F1                  one number for both (1 = perfect, 0 = useless) — the main score
  false alarms/week   warnings that did not turn orange, per sensor per week
  new orange caught % orange moments that were NOT orange yet at warning time, and were
                      still warned about. "Stays as now" can never do this.
  early warnings      warnings sent while the air was NOT orange yet
  early warnings right %  how many of those really turned orange 3 hours later
Also:
  does the chance tell the truth?  for each chance range, how often it really was orange
  PM2.5 error         average miss of the expected PM2.5 in 3 h, vs "stays as now"

Writes results/predictor_test.csv and results/predictor_chances.csv.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.predictor import Predictor
from airaware_ml.pipelines.pattern_finder import held_out_days
from airaware_ml.services import storage

LAST_WEEKS_FROM = "2026-11-09"
WEEKLY_FROM = "2026-10-26"          # a Monday; every week from here on is guessed in test c


def run() -> None:
    names = storage.load_stations().set_index("sensor_id")["name"]
    hourly = factors.build(storage.load_readings(), storage.load_outdoor_weather(config.PREDICT_SENSORS),
                           config.PREDICT_SENSORS, start=config.PREDICT_START)
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)
    results = []

    # ── a. 21 hidden days ──────────────────────────────────────────────────────
    hidden = held_out_days(hourly)
    print("a. 21 hidden days ...", flush=True)
    table = make_table(hourly, hourly[~hourly["local"].dt.date.isin(hidden)])
    is_test = table["issued"].dt.date.isin(hidden)
    is_learn = ~is_test & ~(table["issued"] + ahead).dt.date.isin(hidden)   # nothing touching a hidden day
    results.append(("a. 21 hidden days",) + guess(table[is_learn], table[is_test]))

    # ── b. last weeks, learned once ────────────────────────────────────────────
    cut = pd.Timestamp(LAST_WEEKS_FROM, tz=config.TIMEZONE)
    print("b. last weeks (learn once before 9 Nov) ...", flush=True)
    table = make_table(hourly, hourly[hourly["local"] < cut])
    results.append(("b. last weeks",) + guess(table[table["issued"] + ahead < cut], table[table["issued"] >= cut]))

    # ── c. weekly retrain ──────────────────────────────────────────────────────
    checks, answers = [], []
    for start in pd.date_range(WEEKLY_FROM, hourly["local"].max().tz_localize(None), freq="7D", tz=config.TIMEZONE):
        end = start + pd.Timedelta(days=7)
        print(f"c. weekly retrain: learn before {start:%d %b}, guess {start:%d %b} - {end:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < end]                 # no need to weigh hours after the week
        table = make_table(known, known[known["local"] < start])
        check, answer = guess(table[table["issued"] + ahead < start],
                              table[(table["issued"] >= start) & (table["issued"] < end)])
        checks.append(check), answers.append(answer)
    results.append(("c. weekly retrain", pd.concat(checks), pd.concat(answers)))

    # ── report ─────────────────────────────────────────────────────────────────
    scores, chances = [], []
    pd.set_option("display.width", 250)
    for label, check, answer in results:
        s, c, misses = report(check, answer, label, names)
        scores.append(s), chances.append(c)
        print(f"\n{label} - all 5 sensors together ({len(check)} moments, {int(check['orange'].sum())} orange):")
        print(s[s["sensor"].isin(["ALL", "FIRST 5"])].drop(columns="test").to_string(index=False))
        print("per sensor (predictor vs stays as now):")
        per = s[(s["sensor"] != "ALL") & s["method"].isin(["predictor", "stays as now"])]
        print(per.drop(columns="test").to_string(index=False))
        print("does the chance tell the truth?\n" + c.drop(columns="test").to_string(index=False))
        print(f"expected PM2.5 in 3 h, average miss: predictor {misses[0]:.1f} ug/m3, stays as now {misses[1]:.1f} ug/m3")
    storage.save_result("predictor_test.csv", pd.concat(scores, ignore_index=True))
    storage.save_result("predictor_chances.csv", pd.concat(chances, ignore_index=True))


def make_table(hourly: pd.DataFrame, finder_hours: pd.DataFrame) -> pd.DataFrame:
    """Train the pattern finder on `finder_hours` only, weigh every hour, build the rows."""
    finder = PatternFinder().fit(finder_hours)
    return predictor_table.build(hourly, finder.weigh(hourly))


def guess(learn: pd.DataFrame, check: pd.DataFrame):
    """Learn on `learn`, then give every row of `check` the predictor's answer and the two
    simple rules' warnings."""
    predictor = Predictor().fit(learn)
    answer = predictor.predict(check)
    line = config.ORANGE_LINE

    # "now + daily rhythm": the usual PM2.5 for each sensor and hour of the day (learning rows)
    usual = learn.assign(hour=learn["issued"].dt.hour).groupby(["sensor_id", "hour"])["pm_now"].median()
    now_hour = usual.reindex(pd.MultiIndex.from_arrays([check["sensor_id"], check["issued"].dt.hour])).to_numpy()
    later_hour = usual.reindex(pd.MultiIndex.from_arrays([check["sensor_id"], check["target_hour"]])).to_numpy()

    answer["warn stays as now"] = (check["pm_now"] >= line).to_numpy()
    answer["warn now + daily rhythm"] = check["pm_now"].to_numpy() * later_hour / now_hour >= line
    print(f"   learned on {len(learn)} moments; line chosen: expected PM2.5 >= {predictor.lines['expected PM2.5']}",
          flush=True)
    return check, answer


def report(check: pd.DataFrame, answer: pd.DataFrame, label: str, names: pd.Series):
    methods = {"predictor": "warn", "stays as now": "warn stays as now",
               "now + daily rhythm": "warn now + daily rhythm"}
    rows = []
    for method, column in methods.items():
        warn = answer[column].to_numpy(dtype=bool)
        rows.append(scorecard(check, warn, label, method, "ALL"))
        first5 = check["sensor_id"].isin(config.PATTERN_SENSORS).to_numpy()   # to compare with before
        rows.append(scorecard(check[first5], warn[first5], label, method, "FIRST 5"))
        for sensor_id in config.PREDICT_SENSORS:
            k = (check["sensor_id"] == sensor_id).to_numpy()
            if k.any():
                rows.append(scorecard(check[k], warn[k], label, method, names[sensor_id]))

    edges = [0, 0.05, 0.15, 0.30, 0.50, 0.70, 1.01]
    band = pd.cut(answer["chance"], edges, right=False)
    truth = check["orange"].groupby(band, observed=False).agg(["size", "mean"])
    chances = pd.DataFrame({"test": label, "chance range": [f"{a.left:.0%}-{a.right:.0%}" for a in truth.index],
                            "moments": truth["size"].to_numpy(),
                            "really orange %": (100 * truth["mean"]).round(0).to_numpy()})
    misses = (float((answer["expected"] - check["pm_later"]).abs().mean()),
              float((check["pm_now"] - check["pm_later"]).abs().mean()))
    return pd.DataFrame(rows), chances, misses


def scorecard(check: pd.DataFrame, warn: np.ndarray, label: str, method: str, sensor: str) -> dict:
    orange = check["orange"].to_numpy(dtype=bool)
    clean_now = (check["pm_now"] < config.ORANGE_LINE).to_numpy()         # not orange at warning time
    new = orange & clean_now                                               # orange came later
    early = warn & clean_now                                               # EARLY warnings: sent while
    early_right = orange[early].mean() if early.any() else np.nan          # the air was still not orange
    sensor_weeks = len(check) / 168                                        # one row per sensor per hour
    caught = warn[orange].mean() if orange.any() else np.nan
    right = orange[warn].mean() if warn.any() else np.nan
    f1 = 2 * caught * right / (caught + right) if caught and right and caught + right else 0.0
    return {"test": label, "method": method, "sensor": sensor, "orange moments": int(orange.sum()),
            "caught %": None if np.isnan(caught) else round(100 * caught),
            "right %": None if np.isnan(right) else round(100 * right),
            "F1": round(f1, 2),
            "false alarms/week": round(((~orange) & warn).sum() / sensor_weeks, 1),
            "new orange caught %": round(100 * warn[new].mean()) if new.any() else None,
            "early warnings": int(early.sum()),
            "early warnings right %": None if np.isnan(early_right) else round(100 * early_right)}
