"""quarter-levels-test — the quarter forecaster WITHOUT the hard 35 line (27 Nov 2026).

Uses the guesses already saved by quarter-test (no models are learned again):
  tuning weeks  16-29 Oct  guessed by models learned before 16 Oct
  test weeks    30 Oct-26 Nov  guessed by models learned before 30 Oct

Step 1  learn the chances, the watch line and the warning line on the TUNING weeks only
        (warning line: the lowest chance whose early warnings were right 6 in 10 there).
Step 2  apply them to the TEST weeks, hour by hour, with calm switching.
Step 3  compare with the hard line (guess >= 35) on exactly the same answers.

Writes results/quarter_levels_test.csv and results/quarter_levels_examples.txt.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.model.quarter_forecaster import updates
from airaware_ml.model.warning_levels import WarningLevels
from airaware_ml.pipelines.quarter_test import PARTS, VERSION, per_quarter
from airaware_ml.services import storage

EARLY_RIGHT = 0.6     # his choice (27 Nov 2026): few false alarms — early warnings right 6 times in 10
                      # on the tuning weeks; the warning line is the lowest chance that does that


def run() -> None:
    names = storage.load_stations().set_index("sensor_id")["name"]
    tune_h, tune_u = updates(pd.read_pickle(PARTS / f"{VERSION}_tune.pkl"))
    test_h, test_u = updates(pd.read_pickle(PARTS / f"{VERSION}_test.pkl"))

    lv = WarningLevels(early_right=EARLY_RIGHT).fit(tune_h, tune_u)
    print(f"Chosen on the tuning weeks: watch at chance >= {lv.watch_line:.0%}, "
          f"warning at chance >= {lv.warning_line:.0%}  {lv.tuning_scores}\n")
    calm = lv.levels(test_h, test_u, calm=True)
    raw = lv.levels(test_h, test_u, calm=False)
    rng = lv.peak_range(test_h, test_u)

    days = (test_u["made_at"].max() - test_u["made_at"].min()).days + 1
    sensor_weeks = len(config.PATTERN_SENSORS) * days / 7
    ways = {
        "BEFORE: guess >= 35 (hard line)": test_u["warn"].to_numpy(bool),
        "NEW: warning level (chance + calm switching)": calm["level_num"].to_numpy() == 2,
        "NEW: warning level, no calm switching": raw["level_num"].to_numpy() == 2,
        "NEW: watch or warning (any message)": calm["level_num"].to_numpy() >= 1,
        "stays as now": (test_u["pm_now"] >= config.ORANGE_LINE).to_numpy(),
    }
    groups = {"all answers": np.ones(len(test_u), bool), "early (clean when asked)": test_u["clean_now"].to_numpy(bool),
              "quarter start": test_u["first"].to_numpy(bool)}
    rows = []
    for way, warn in ways.items():
        for group, k in groups.items():
            rows.append({"way": way, "group": group, **score(test_u["dirty"].to_numpy(bool)[k], warn[k])})
        q = per_quarter(test_u.assign(warn=warn), test_h, sensor_weeks)
        rows.append({"way": way, "group": "per dirty quarter", **q})
        for band, (lo, hi) in {"orange 35-55": (35, 55), "red 55+": (55, 1e9)}.items():
            k = (test_u["truth_max"] >= lo).to_numpy() & (test_u["truth_max"] < hi).to_numpy()
            e = k & test_u["clean_now"].to_numpy(bool)
            rows.append({"way": way, "group": f"{band} answers", "answers": int(k.sum()),
                         "caught %": round(100 * warn[k].mean()), "caught while clean %": round(100 * warn[e].mean()) if e.any() else None})
    inside = ((test_u["truth_max"] >= rng["low"]) & (test_u["truth_max"] <= rng["high"])).mean()
    rows.append({"way": "range 10-90 %", "group": "real peak inside the range", "caught %": round(100 * inside)})
    scores = pd.DataFrame(rows)
    storage.save_result("quarter_levels_test.csv", scores)
    examples = stories(test_h, calm.assign(low=rng["low"].to_numpy(), high=rng["high"].to_numpy(), peak=rng["guess"].to_numpy()),
                       names)
    (config.RESULTS_DIR / "quarter_levels_examples.txt").write_text(examples, encoding="utf-8")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for group in ["all answers", "early (clean when asked)", "quarter start"]:
        print(f"--- {group} ---")
        print(scores[scores["group"] == group][["way", "answers", "dirty answers", "caught %", "right %", "F1", "TSS"]]
              .to_string(index=False))
    print("--- per dirty quarter ---")
    q = scores[scores["group"] == "per dirty quarter"]
    print(q.drop(columns=[c for c in q.columns if q[c].isna().all()]).to_string(index=False))
    print("--- by how bad it got ---")
    print(scores[scores["group"].str.contains("answers") & scores["group"].str.contains("orange|red")]
          [["way", "group", "answers", "caught %", "caught while clean %"]].to_string(index=False))
    print(f"\nReal peak inside the 10-90 % range: {inside:.0%}\n")
    print(examples[:5000])


def score(dirty: np.ndarray, warn: np.ndarray) -> dict:
    hits, misses, false = (warn & dirty).sum(), (~warn & dirty).sum(), (warn & ~dirty).sum()
    caught = hits / max(hits + misses, 1)
    return {"answers": len(dirty), "dirty answers": int(dirty.sum()), "caught %": round(100 * caught),
            "right %": round(100 * hits / (hits + false)) if hits + false else None,
            "F1": round(2 * hits / max(2 * hits + misses + false, 1), 2),
            "TSS": round(caught - false / max((~dirty).sum(), 1), 2)}


def stories(hours, u, names) -> str:
    """Hour-by-hour: chance, level, and the range given in the message."""
    out = []
    picks = [(1, "2026-11-15 18:00"), (10, "2026-11-17 18:00"), (5, "2026-11-13 18:00"), (1, "2026-11-13 18:00"),
             (5, "2026-11-20 12:00")]
    for sensor_id, q in picks:
        qt = pd.Timestamp(q, tz=config.TIMEZONE)
        steps = u[(u["sensor_id"] == sensor_id) & (u["quarter"] == qt)].sort_values("made_at")
        if steps.empty:
            continue
        real = hours[(hours["sensor_id"] == sensor_id) & (hours["quarter"] == qt) & (hours["ahead"] == 1)]
        out.append(f"\n{names[sensor_id]}, {qt:%d %b} {qt:%H}:00-{qt + pd.Timedelta(hours=6):%H}:00")
        for _, r in steps.iterrows():
            out.append(f"  {r['made_at']:%H:%M}  last hour {r['pm_now']:5.0f}  chance {r['chance']:4.0%}  "
                       f"{r['level'].upper():8s} peak about {r['peak']:3.0f} ({r['low']:.0f}-{r['high']:.0f})")
        out.append("  really: " + ", ".join(f"{t:%H}h {v:.0f}" for t, v in zip(real["target"], real["pm_later"])))
    return "\n".join(out)
