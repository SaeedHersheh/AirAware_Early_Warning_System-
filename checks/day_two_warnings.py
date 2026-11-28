"""One day, the two warnings: the 1-2-3 hour spike guesses and the quarter exposure (28 Nov 2026).

    python checks/day_two_warnings.py 2026-11-27

Reads the guesses saved by `run.py quarter-day-test <day>` (results/day_parts/day_<day>.pkl:
models learned on all days before it) and writes results/day_<day>_two_warnings.xlsx:
  How to read
  Spike 1-2-3 h   per sensor: how close the 1, 2 and 3 hours-ahead guesses were, and the spike
                  warning (any of the next 3 hours 35+) scored against reality
  Exposure        per sensor and quarter: the real 6-hour average and the system's estimate at
                  every hourly check (measured hours + guesses)
  Every hour      per sensor and hour: the guess made 3, 2 and 1 hour before, and the real value
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config
from airaware_ml.model import two_warnings

NAMES = {5: "Hijjawi", 10: "Beit Iba", 1: "Tulkarem Municipality", 13: "Anabta", 11: "Ya'bad"}


def f1(truth, said):
    truth, said = np.asarray(truth, bool), np.asarray(said, bool)
    h, m, f = (truth & said).sum(), (truth & ~said).sum(), (~truth & said).sum()
    return round(2 * h / max(2 * h + m + f, 1), 2), int(h), int(m), int(f)


def main() -> None:
    day = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-11-27", tz=config.TIMEZONE)
    g_all = pd.read_pickle(config.RESULTS_DIR / "day_parts" / f"day_{day:%Y-%m-%d}.pkl")
    g_all["target"] = g_all["target_utc"].dt.tz_convert(config.TIMEZONE)
    g = g_all[(g_all["target"] >= day) & (g_all["target"] < day + pd.Timedelta(days=1))]   # hours of the day

    # ── 1-2-3 hours ahead, every hour of the day ──
    near = g[g["ahead"] <= 3].copy()
    hourly = near.pivot_table(index=["sensor_id", "target"], columns="ahead", values="guess").reset_index()
    real = g[g["ahead"] == 1].set_index(["sensor_id", "target"])["pm_later"]
    copy = near.pivot_table(index=["sensor_id", "target"], columns="ahead", values="pm_now")
    hourly["Really"] = real.reindex(pd.MultiIndex.from_frame(hourly[["sensor_id", "target"]])).to_numpy()
    every = pd.DataFrame({"Sensor": hourly["sensor_id"].map(NAMES), "Hour": hourly["target"].dt.strftime("%H:00"),
                          "Guess 3 h before": hourly.get(3).round(0), "Guess 2 h before": hourly.get(2).round(0),
                          "Guess 1 h before": hourly.get(1).round(0), "Really": hourly["Really"].round(0)})
    rows = []
    for s, name in NAMES.items():
        x = near[near["sensor_id"] == s]
        r = {"Sensor": name}
        for a in [1, 2, 3]:
            y = x[x["ahead"] == a]
            r[f"Avg miss {a} h before"] = round((y["guess"] - y["pm_later"]).abs().mean(), 1)
            r[f"Copy-reading miss {a} h"] = round((y["pm_now"] - y["pm_later"]).abs().mean(), 1)
        rows.append(r)
    sp = two_warnings.spike(g_all)          # all guesses: the 3-hour window may reach past midnight
    sp = sp[(sp["made_at"] >= day) & (sp["made_at"] < day + pd.Timedelta(days=1))]
    spike_rows = []
    for s, name in list(NAMES.items()) + [(None, "ALL 5")]:
        y = sp if s is None else sp[sp["sensor_id"] == s]
        sc, h, m, f = f1(y["real_spike"], y["spike"])
        cp, *_ = f1(y["real_spike"], y["already_bad"])
        clean = y[~y["already_bad"]]
        e, eh, em, ef = f1(clean["real_spike"], clean["spike"])
        spike_rows.append({"Sensor": name, "Hourly checks": len(y), "Next 3 h really had a 35+ hour": int(y["real_spike"].sum()),
                           "Spike F1": sc, "Copy-reading F1": cp, "Caught": h, "Missed": m, "False alarms": f,
                           "Early (air clean) caught": eh, "Early missed": em, "Early false": ef})
    spike_tab = pd.DataFrame(spike_rows)
    miss_tab = pd.DataFrame(rows)

    # ── exposure per quarter ──
    ex = two_warnings.exposure(g_all)
    ex = ex[(ex["quarter"] >= day) & (ex["quarter"] < day + pd.Timedelta(days=1))]
    ex_tab = ex.assign(Sensor=ex["sensor_id"].map(NAMES), Quarter=ex["quarter"].dt.strftime("%H:00"),
                       Check=ex["made_at"].dt.strftime("%H:00"))[
        ["Sensor", "Quarter", "Check", "hours_measured", "exposure_avg", "copy_avg", "real_avg", "exposure", "real_exposure"]] \
        .rename(columns={"hours_measured": "Hours already measured", "exposure_avg": "System 6-h average",
                         "copy_avg": "Copy-reading 6-h average", "real_avg": "Real 6-h average",
                         "exposure": "Warns (30+)?", "real_exposure": "Really 30+?"}).round(1)
    ex_score = []
    for k in range(6):
        y = ex[ex["hours_measured"] == k].dropna(subset=["real_avg"])
        sc, h, m, f = f1(y["real_exposure"], y["exposure"])
        ex_score.append({"Check": f"{k} h into the quarter", "Quarters": len(y), "Really 30+": int(y["real_exposure"].sum()),
                         "F1": sc, "Caught": h, "Missed": m, "False": f,
                         "Avg miss": round((y["exposure_avg"] - y["real_avg"]).abs().mean(), 1)})
    ex_score = pd.DataFrame(ex_score)

    how = pd.DataFrame({"Sheet / column": ["Spike 1-2-3 h", "Avg miss N h before", "Spike F1", "Early",
                                           "Exposure", "System 6-h average", "Every hour"],
                        "Meaning": [
        "The spike warning: every hour, any of the next 3 hours guessed 35+ -> warn. Scored against what really happened.",
        "How far off (ug/m3, up or down) the guesses were when made N hours before the hour; next to 'copy the current reading'.",
        "0 = useless, 1 = perfect: catches the bad 3-hour windows AND is usually right.",
        "Only the checks made while the air was still under 35: warning BEFORE it turns bad.",
        "The exposure warning: the quarter's 6-hour average 30+ (quarters 00-06, 06-12, 12-18, 18-24).",
        "(hours of the quarter already measured + guesses for the rest) / 6, at each hourly check.",
        "Each hour of the day: the guesses made 3, 2 and 1 hour before it, and the real value."]})
    out = config.RESULTS_DIR / f"day_{day:%Y-%m-%d}_two_warnings.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        how.to_excel(xl, sheet_name="How to read", index=False)
        spike_tab.to_excel(xl, sheet_name="Spike 1-2-3 h", index=False)
        miss_tab.to_excel(xl, sheet_name="Spike 1-2-3 h", index=False, startrow=len(spike_tab) + 3)
        ex_score.to_excel(xl, sheet_name="Exposure", index=False)
        ex_tab.to_excel(xl, sheet_name="Exposure", index=False, startrow=len(ex_score) + 3)
        every.to_excel(xl, sheet_name="Every hour", index=False)
        for ws in xl.book.worksheets:
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(9, w + 2), 70)
    pd.set_option("display.width", 220)
    print(spike_tab.to_string(index=False), "\n")
    print(miss_tab.to_string(index=False), "\n")
    print(ex_score.to_string(index=False), "\n")
    q = ex[ex["hours_measured"] == 0][["sensor_id", "quarter", "exposure_avg", "real_avg"]]
    print(q.assign(s=q["sensor_id"].map(NAMES)).round(1).to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
