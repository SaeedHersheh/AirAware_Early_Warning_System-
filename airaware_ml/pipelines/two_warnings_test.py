"""two-warnings-test — score the two warnings (spike + exposure) on two months (28 Nov 2026).

No models are learned here: it reads the guesses already saved by the honest tests
  November  results/quarter_test_parts/v1_test.pkl       learned before 30 Oct, test 30 Oct - 26 Nov
  October   results/quarter_test_parts/swap_october.pkl  learned on everything except Oct (3-day gaps)
and runs model/two_warnings.py on them, hour by hour, as the live system would.

Scores
  SPIKE      every hourly answer "any of the next 3 hours 35+?" vs reality;
             also only the answers given while the air was still clean (early warnings);
             and per unhealthy hour: was it warned 3, 2 or 1 hour before?
  EXPOSURE   "this quarter's 6-hour average 30+?" at each check (0..5 hours into the quarter)
  TOGETHER   per bad quarter (any hour 35+ or average 30+): did people get EITHER warning
             before its first unhealthy hour?
Each next to "copy the current reading". Writes results/two_warnings_test.csv and
results/two_warnings_messages.csv (the messages of the November test).
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.model import two_warnings
from airaware_ml.services import storage

MONTHS = {"November": "v1_test.pkl", "October": "swap_october.pkl"}
NAMES = {5: "Hijjawi", 10: "Beit Iba", 1: "Tulkarem Municipality", 13: "Anabta", 11: "Ya'bad"}


def score(truth, said) -> dict:
    truth, said = np.asarray(truth, bool), np.asarray(said, bool)
    hits, misses, false = (truth & said).sum(), (truth & ~said).sum(), (~truth & said).sum()
    return {"answers": len(truth), "really bad": int(truth.sum()),
            "caught %": round(100 * hits / max(hits + misses, 1)),
            "right %": round(100 * hits / (hits + false)) if hits + false else None,
            "F1": round(2 * hits / max(2 * hits + misses + false, 1), 2)}


def run() -> None:
    rows, messages = [], []
    for month, file in MONTHS.items():
        guesses = pd.read_pickle(config.RESULTS_DIR / "quarter_test_parts" / file)
        sp = two_warnings.spike(guesses)
        ex = two_warnings.exposure(guesses).dropna(subset=["real_avg"])      # only quarters fully measured
        weeks = len(NAMES) * (sp["made_at"].max() - sp["made_at"].min()).days / 7

        # ── SPIKE ──
        for group, k in {"all answers": np.ones(len(sp), bool), "early (air still clean)": ~sp["already_bad"].to_numpy()}.items():
            x = sp[k]
            rows.append({"month": month, "warning": "SPIKE (next 3 h)", "group": group, "who": "system",
                         **score(x["real_spike"], x["spike"])})
            rows.append({"month": month, "warning": "SPIKE (next 3 h)", "group": group, "who": "copy the reading",
                         **score(x["real_spike"], x["already_bad"])})
        spells = (sp.sort_values(["sensor_id", "made_at"]).groupby("sensor_id")["spike"]
                  .apply(lambda s: int((s.astype(int).diff() == 1).sum() + s.iloc[0])).sum())
        rows.append({"month": month, "warning": "SPIKE (next 3 h)", "group": "warnings switched on per sensor-week",
                     "who": "system", "answers": round(spells / weeks, 1)})
        # every real unhealthy hour: warned 3 / 2 / 1 hour before?
        g = guesses.assign(made_at=lambda x: x["from_utc"] + pd.Timedelta(hours=1))
        lead = g[g["ahead"] <= 3].merge(sp[["sensor_id", "made_at", "spike"]].assign(
            made_at=lambda x: x["made_at"].dt.tz_convert("UTC")), on=["sensor_id", "made_at"])
        bad_hours = lead[lead["pm_later"] >= two_warnings.SPIKE_LINE]
        for a in [3, 2, 1]:
            y = bad_hours[bad_hours["ahead"] == a]
            rows.append({"month": month, "warning": "SPIKE (next 3 h)",
                         "group": f"unhealthy hours already warned {a} h before", "who": "system",
                         "answers": len(y), "caught %": round(100 * y["spike"].mean())})

        # ── EXPOSURE ──
        for k in range(6):
            x = ex[ex["hours_measured"] == k]
            rows.append({"month": month, "warning": "EXPOSURE (6-h avg 30+)", "group": f"{k} h into the quarter",
                         "who": "system", **score(x["real_exposure"], x["exposure"]),
                         "avg miss": round(float((x["exposure_avg"] - x["real_avg"]).abs().mean()), 1)})
            rows.append({"month": month, "warning": "EXPOSURE (6-h avg 30+)", "group": f"{k} h into the quarter",
                         "who": "copy the reading", **score(x["real_exposure"], x["copy_avg"] >= two_warnings.EXPOSURE_LINE),
                         "avg miss": round(float((x["copy_avg"] - x["real_avg"]).abs().mean()), 1)})

        # ── TOGETHER: per bad quarter, did people get either warning before the first unhealthy hour? ──
        real_hours = guesses[guesses["ahead"] == 1].assign(hour=lambda x: x["target_utc"].dt.tz_convert(config.TIMEZONE))
        real_hours["quarter"] = real_hours["hour"].dt.normalize() + pd.to_timedelta(real_hours["hour"].dt.hour // 6 * 6, unit="h")
        q = real_hours.groupby(["sensor_id", "quarter"]).agg(n=("pm_later", "size"), avg=("pm_later", "mean"),
                                                             top=("pm_later", "max")).reset_index()
        q = q[(q["n"] == 6) & ((q["top"] >= 35) | (q["avg"] >= 30))]
        first_bad = real_hours[real_hours["pm_later"] >= 35].groupby(["sensor_id", "quarter"])["hour"].min()
        got = {"either": 0, "spike only": 0, "exposure only": 0}
        early = 0
        for _, r in q.iterrows():
            fb = first_bad.get((r["sensor_id"], r["quarter"]), r["quarter"] + pd.Timedelta(hours=6))
            w_sp = sp[(sp["sensor_id"] == r["sensor_id"]) & (sp["made_at"] >= r["quarter"] - pd.Timedelta(hours=3))
                      & (sp["made_at"] <= fb) & sp["spike"] & ~sp["already_bad"]]
            w_ex = ex[(ex["sensor_id"] == r["sensor_id"]) & (ex["quarter"] == r["quarter"]) & (ex["made_at"] <= fb) & ex["exposure"]]
            if len(w_sp) or len(w_ex):
                early += 1
        rows.append({"month": month, "warning": "TOGETHER", "group": "bad quarters (any hour 35+ or average 30+)",
                     "who": "system", "answers": len(q),
                     "caught %": round(100 * early / max(len(q), 1))})

        if month == "November":
            ex_idx = ex.set_index(["sensor_id", "made_at"])
            for _, r in sp.iterrows():
                e = ex_idx.loc[(r["sensor_id"], r["made_at"])] if (r["sensor_id"], r["made_at"]) in ex_idx.index else None
                m = two_warnings.message(NAMES[r["sensor_id"]], r["made_at"], r, e)
                if m:
                    messages.append({"time": r["made_at"].strftime("%d %b %H:%M"), "sensor": NAMES[r["sensor_id"]],
                                     "really next 3 h (worst)": round(r["real_peak"]), **m})

    scores = pd.DataFrame(rows)
    storage.save_result("two_warnings_test.csv", scores)
    storage.save_result("two_warnings_messages.csv", pd.DataFrame(messages))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print(scores.fillna("").to_string(index=False))
    print(f"\n{len(messages)} messages in November; first ones:")
    print(pd.DataFrame(messages).head(8).to_string(index=False))
