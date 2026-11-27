"""fine-test — does seeing INSIDE the hour (30 or 15 minutes) make the warnings better?

The same weekly test as predictor-test (it copies real use): for every week from 26 Oct on,
learn from everything before that week, then guess that week. Done three times, with a new
moment every 60, 30 and 15 minutes (core/fine_table.py). Everything else is the same: the
5 main sensors from their first day, the same pattern finder, the same answer
("will the hour ending 3 hours from now average 35+?").

Scored twice, so the finer versions cannot look better just because they have more rows:
  on the hour     only the moments at :00, one decision per hour, like the hourly version
  every step      every moment (every 15 / 30 minutes), as it would run live
Each against the two simple rules at the same step ("stays as now", "now + daily rhythm").

Writes results/fine_test.csv.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, fine_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.predictor import Predictor, time_keys
from airaware_ml.pipelines.predictor_test import WEEKLY_FROM, scorecard
from airaware_ml.services import storage

STEPS = [60, 30, 15]            # minutes


def run() -> None:
    names = storage.load_stations().set_index("sensor_id")["name"]
    readings = storage.load_readings()
    hourly = factors.build(readings, storage.load_outdoor_weather(config.PREDICT_SENSORS),
                           config.PREDICT_SENSORS, start=config.PREDICT_START)
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)
    collected = {m: ([], []) for m in STEPS}

    for start in pd.date_range(WEEKLY_FROM, hourly["local"].max().tz_localize(None), freq="7D", tz=config.TIMEZONE):
        end = start + pd.Timedelta(days=7)
        print(f"week {start:%d %b} - {end:%d %b}: pattern finder learns before {start:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < end]
        pushes = PatternFinder().fit(known[known["local"] < start]).weigh(known)
        upto = readings[readings["ts"] < end]
        for minutes in STEPS:
            table = fine_table.build(upto, known, pushes, minutes)
            learn = table[table["issued"] + ahead < start]
            check = table[(table["issued"] >= start) & (table["issued"] < end)]
            answer = guess(learn, check)
            collected[minutes][0].append(check), collected[minutes][1].append(answer)
            print(f"   every {minutes} min: learned on {len(learn):,} moments, guessed {len(check):,}", flush=True)

    rows = []
    for minutes, (checks, answers) in collected.items():
        check, answer = pd.concat(checks), pd.concat(answers)
        on_hour = (check["issued"].dt.minute == 0).to_numpy()
        for scoring, keep in (("on the hour", on_hour), ("every step", np.ones(len(check), bool))):
            c, a = check[keep], answer[keep]
            for method, column in (("predictor", "warn"), ("stays as now", "warn stays as now"),
                                   ("now + daily rhythm", "warn now + daily rhythm")):
                warn = a[column].to_numpy(dtype=bool)
                label = f"every {minutes} min, scored {scoring}"
                rows.append(scorecard(c, warn, label, method, "ALL"))
                for sensor_id in config.PREDICT_SENSORS:
                    k = (c["sensor_id"] == sensor_id).to_numpy()
                    rows.append(scorecard(c[k], warn[k], label, method, names[sensor_id]))
    scores = pd.DataFrame(rows)
    storage.save_result("fine_test.csv", scores)

    pd.set_option("display.width", 250)
    show = ["test", "method", "orange moments", "caught %", "right %", "F1", "new orange caught %",
            "early warnings", "early warnings right %"]
    print("\nAll 5 sensors together:")
    print(scores[scores["sensor"] == "ALL"][show].to_string(index=False))
    print("\nF1 per sensor, scored on the hour:")
    per = scores[(scores["sensor"] != "ALL") & scores["test"].str.endswith("on the hour")]
    print(per.pivot_table(index="sensor", columns=["test", "method"], values="F1").round(2).to_string())


def guess(learn: pd.DataFrame, check: pd.DataFrame) -> pd.DataFrame:
    predictor = Predictor(columns=fine_table.inputs()).fit(learn)
    answer = predictor.predict(check)
    line = config.ORANGE_LINE
    now_key, later_key = time_keys(check)
    usual = learn.groupby([learn["sensor_id"].to_numpy(), time_keys(learn)[0]])["pm_now"].median()
    now = usual.reindex(pd.MultiIndex.from_arrays([check["sensor_id"], now_key])).to_numpy()
    later = usual.reindex(pd.MultiIndex.from_arrays([check["sensor_id"], later_key])).to_numpy()
    answer["warn stays as now"] = (check["pm_now"] >= line).to_numpy()
    answer["warn now + daily rhythm"] = check["pm_now"].to_numpy() * later / now >= line
    return answer
