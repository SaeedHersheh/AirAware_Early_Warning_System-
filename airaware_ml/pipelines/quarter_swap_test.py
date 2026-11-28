"""quarter-swap-test — the same quarter forecaster, tested on a DIFFERENT month (27 Nov 2026).

The normal test (quarter-test) learns July-October and tests November.
This one swaps it: it tests OCTOBER and learns from everything else (July-September AND
November). Same models, same settings, same scoring.

Why: one test month can be lucky or unlucky. If October scores about the same as November,
the result is not just November's luck.

Honest notes:
  * Here the models learn from November, i.e. from the FUTURE of the test month. In real use
    that can never happen, so this is a check of how steady the scores are, not a promise.
  * A gap of 3 days is kept on both sides of October (28-30 Sep and 1-3 Nov are not learned
    from), because the 3-day averages would otherwise carry test days into learning.

Writes results/quarter_swap_test.csv and results/quarter_swap_examples.txt.
"""
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.quarter_forecaster import HOURS_AHEAD, QuarterForecaster, updates
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.pipelines.quarter_test import per_quarter, score, score_table, stories
from airaware_ml.services import storage

MAIN = config.PATTERN_SENSORS
PARTS = config.RESULTS_DIR / "quarter_test_parts"
TEST_FROM = pd.Timestamp("2026-10-01", tz=config.TIMEZONE)
TEST_UNTIL = pd.Timestamp("2026-11-01", tz=config.TIMEZONE)
GAP = pd.Timedelta(days=3)


def run() -> None:
    stations = storage.load_stations()
    names = stations.set_index("sensor_id")["name"]
    path = PARTS / "swap_october.pkl"
    if path.exists():
        print("already done, loading the saved guesses", flush=True)
        guesses = pd.read_pickle(path)
    else:
        hourly = with_outside_data(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                                 ALL_SENSORS, start=None), stations.set_index("sensor_id"))
        outside = (hourly["local"] < TEST_FROM - GAP) | (hourly["local"] >= TEST_UNTIL + GAP)
        print(f"learn on everything except {TEST_FROM - GAP:%d %b} - {TEST_UNTIL + GAP:%d %b}; "
              f"test {TEST_FROM:%d %b} - {TEST_UNTIL:%d %b}", flush=True)
        pushes = PatternFinder().fit(hourly[outside]).weigh(hourly)
        learn, check = {}, {}
        for ahead in HOURS_AHEAD:
            t = predictor_table.build(hourly, pushes, stations, ahead=ahead)
            first, last = t["issued"] - pd.Timedelta(hours=72), t["issued"] + pd.Timedelta(hours=ahead)
            clear = (last < TEST_FROM - GAP) | (first >= TEST_UNTIL + GAP)   # no test day inside its inputs or answer
            learn[ahead] = t[clear]
            made_at = t["issued"] + pd.Timedelta(hours=1)
            check[ahead] = t[(made_at >= TEST_FROM) & (made_at < TEST_UNTIL) & t["sensor_id"].isin(MAIN)]
        guesses = QuarterForecaster().fit(learn, MAIN).guesses(check)
        PARTS.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(guesses, path)

    hours, u = updates(guesses)
    sensor_weeks = len(MAIN) * (TEST_UNTIL - TEST_FROM).days / 7
    scores = pd.DataFrame(score_table(u, hours, "TEST OCTOBER (learned on Jul-Sep + Nov)", names, sensor_weeks))
    storage.save_result("quarter_swap_test.csv", scores)
    examples = stories(hours, u, names)
    (config.RESULTS_DIR / "quarter_swap_examples.txt").write_text(examples, encoding="utf-8")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["group", "method", "answers", "dirty answers", "caught %", "right %", "F1", "TSS"]
    print(scores[(scores["sensor"] == "MAIN 5") & scores["group"].isin(
        ["all updates", "early updates (clean when asked)", "quarter-start updates only"])][show].to_string(index=False))
    print(scores[scores["group"].str.startswith("single hour")][["group", "method", "dirty answers", "F1"]].to_string(index=False))
    q = scores[scores["group"] == "per dirty quarter"]
    print(q.drop(columns=[c for c in q.columns if q[c].isna().all()]).to_string(index=False))
    print(scores[(scores["sensor"] != "MAIN 5")][["sensor", "dirty answers", "caught %", "right %", "F1"]].to_string(index=False))
    print("\n" + examples[:4000])
