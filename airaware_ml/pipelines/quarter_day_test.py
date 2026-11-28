"""quarter-day-test — replay ONE day with the quarter forecaster, exactly as real use (27 Nov 2026).

    python run.py quarter-day-test 2026-11-27

  learn   everything BEFORE that day (all sensors, all history) — like the live system would
          have been retrained the night before
  replay  every hour of the day: at 00:00, 01:00 ... 23:00 the quarter answer for each of the
          5 main sensors, with the guesses for the hours left
  score   the day's answers against what really happened, next to "stays as now"

Needs the day's readings (run.py fetch) and weather (run.py update-weather) first.
Writes results/day_<date>.txt (every quarter, hour by hour) and results/day_<date>.csv.
"""
import sys

import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.quarter_forecaster import HOURS_AHEAD, QuarterForecaster, updates
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.pipelines.quarter_levels_test import score
from airaware_ml.services import storage

MAIN = config.PATTERN_SENSORS


def run() -> None:
    day = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else pd.Timestamp.now().date() - pd.Timedelta(days=1),
                       tz=config.TIMEZONE).normalize()
    end = day + pd.Timedelta(days=1)
    stations = storage.load_stations()
    names = stations.set_index("sensor_id")["name"]
    hourly = with_outside_data(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                             ALL_SENSORS, start=None), stations.set_index("sensor_id"))
    hourly = hourly[hourly["local"] < end + pd.Timedelta(hours=6)]
    have = hourly.loc[hourly["sensor_id"].isin(MAIN) & (hourly["local"] >= day), "local"]
    print(f"Day {day:%d %b %Y}: readings for {have.dt.floor('h').nunique()} hours of it "
          f"(last {have.max():%d %b %H:%M})" if len(have) else "No readings for that day yet", flush=True)

    pushes = PatternFinder().fit(hourly[hourly["local"] < day]).weigh(hourly)
    learn, check = {}, {}
    for ahead in HOURS_AHEAD:
        t = predictor_table.build(hourly, pushes, stations, ahead=ahead)
        learn[ahead] = t[t["issued"] + pd.Timedelta(hours=ahead) < day]
        made_at = t["issued"] + pd.Timedelta(hours=1)
        check[ahead] = t[(made_at >= day) & (made_at < end) & t["sensor_id"].isin(MAIN)]
    guesses = QuarterForecaster().fit(learn, MAIN).guesses(check)
    parts = config.RESULTS_DIR / "day_parts"                    # keep every guess (for the two warnings)
    parts.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(guesses, parts / f"day_{day:%Y-%m-%d}.pkl")
    hours, u = updates(guesses)

    rows = []
    for group, k in {"all answers": np.ones(len(u), bool), "early (clean when asked)": u["clean_now"].to_numpy(bool)}.items():
        for way, warn in {"model": u["warn"].to_numpy(bool),
                          "stays as now": (u["pm_now"] >= config.ORANGE_LINE).to_numpy()}.items():
            rows.append({"group": group, "way": way, **score(u["dirty"].to_numpy(bool)[k], warn[k])})
    scores = pd.DataFrame(rows)
    tag = f"{day:%Y-%m-%d}"
    storage.save_result(f"day_{tag}.csv", scores)

    lines = [f"AirAware quarter forecaster — {day:%A %d %B %Y}, learned on everything before it\n"]
    for sensor_id in MAIN:
        for q, steps in u[u["sensor_id"] == sensor_id].groupby("quarter"):
            h = hours[(hours["sensor_id"] == sensor_id) & (hours["quarter"] == q)]
            real = h[h["ahead"] == 1].set_index("target")["pm_later"]
            worst = real.max() if len(real) else np.nan
            lines.append(f"{names[sensor_id]}, {q:%H}:00-{q + pd.Timedelta(hours=6):%H}:00"
                         f"  (worst real hour {worst:.0f})")
            for _, r in steps.sort_values("made_at").iterrows():
                g = h[h["made_at"] == r["made_at"]].sort_values("target")
                plan = ", ".join(f"{t:%H}h {v:.0f}" for t, v in zip(g["target"], g["guess"]))
                lines.append(f"  {r['made_at']:%H:%M}  last hour {r['pm_now']:5.0f}  "
                             f"{'WARN ' if r['warn'] else '     '} {plan}")
                # how the highest guess was made: the three parts of the system
                p = g.loc[g["guess"].idxmax()]
                lines.append(f"         peak {p['target']:%H}h: card (wind dir {p['card_dir']:+.0f}%, speed {p['card_speed']:+.0f}%,"
                             f" humidity {p['card_hum']:+.0f}%) -> formula {p['formula']:.0f}"
                             f" -> PREDICTOR (corrector) {p['corrector']:.0f}, ANALOG {p['analog']:.0f}"
                             f" -> final {p['guess']:.0f}")
            lines.append("  really: " + ", ".join(f"{t:%H}h {v:.0f}" for t, v in real.items()) + "\n")
    text = "\n".join(lines)
    (config.RESULTS_DIR / f"day_{tag}.txt").write_text(text, encoding="utf-8")

    pd.set_option("display.width", 200)
    print(scores.to_string(index=False))
    dirty_q = u.groupby(["sensor_id", "quarter"]).agg(dirty=("dirty", "max"), warned=("warn", "any"))
    print(f"\nQuarters that turned unhealthy: {int(dirty_q['dirty'].sum())}, warned: "
          f"{int((dirty_q['dirty'] & dirty_q['warned']).sum())}; false-alarm quarters: "
          f"{int((~dirty_q['dirty'] & dirty_q['warned']).sum())}\n")
    print(text)
