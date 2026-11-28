"""How accurate was every hourly guess on one day? -> an Excel sheet (28 Nov 2026).

Reads the replay log of quarter-day-test (results/day_<date>.log) and writes
results/day_<date>_accuracy.xlsx with:
  How to read   what every column means
  Summary       per sensor: average miss by how many hours ahead, vs "copy the reading",
                share of guesses within 5 and 10 ug/m3, dirty quarters warned, false alarms
  one sheet per sensor: every hour of the day, the guess made at each check before it,
                the real value, and how far off each guess was
Run:  python checks/day_accuracy_sheet.py 2026-11-27
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAY = sys.argv[1] if len(sys.argv) > 1 else "2026-11-27"
LOG = ROOT / "results" / f"day_{DAY}.log"
OUT = ROOT / "results" / f"day_{DAY}_accuracy.xlsx"


def parse(text: str) -> pd.DataFrame:
    """One row per (sensor, check time, target hour): guess, last hour, warned, real."""
    rows, real = [], {}
    sensor = quarter = None
    for line in text.splitlines():
        m = re.match(r"^(\S.*?), (\d\d):00-\d\d:00  \(worst real hour", line)
        if m:
            sensor, quarter = m.group(1), int(m.group(2))
            continue
        m = re.match(r"^  (\d\d):00  last hour\s+([\d.]+)\s+(WARN)?\s+(.*)$", line)
        if m and sensor:
            made, last, warn, plan = int(m.group(1)), float(m.group(2)), bool(m.group(3)), m.group(4)
            for h, g in re.findall(r"(\d\d)h (\d+)", plan):
                rows.append({"sensor": sensor, "quarter": quarter, "check": made, "hour": int(h), "guess": float(g),
                             "last_hour": last, "warned": warn})
            continue
        m = re.match(r"^  really: (.*)$", line)
        if m and sensor:
            for h, v in re.findall(r"(\d\d)h (\d+)", m.group(1)):
                real[(sensor, int(h))] = float(v)
    d = pd.DataFrame(rows)
    d["real"] = [real.get((s, h), np.nan) for s, h in zip(d["sensor"], d["hour"])]
    d["ahead"] = d["hour"] - d["check"] + 1                 # 1 = the very next hour
    d["miss"] = d["guess"] - d["real"]
    d["copy_miss"] = d["last_hour"] - d["real"]             # "copy the current reading"
    return d.dropna(subset=["real"])


def main() -> None:
    d = parse(LOG.read_text(encoding="utf-8"))
    sensors = list(dict.fromkeys(d["sensor"]))

    # ── summary ───────────────────────────────────────────────────────────────
    summ = []
    for s in sensors:
        x = d[d["sensor"] == s]
        row = {"Sensor": s, "Guesses checked": len(x)}
        for a in [1, 2, 3, 6]:
            y = x[x["ahead"] == a]
            row[f"Avg miss {a} h ahead"] = round(y["miss"].abs().mean(), 1) if len(y) else None
            row[f"Copy-reading miss {a} h ahead"] = round(y["copy_miss"].abs().mean(), 1) if len(y) else None
        fresh = x[x["ahead"] == 1]
        row["Freshest guess within ±5 (%)"] = round(100 * (fresh["miss"].abs() <= 5).mean())
        row["Freshest guess within ±10 (%)"] = round(100 * (fresh["miss"].abs() <= 10).mean())
        q = x.groupby("quarter").agg(dirty=("real", lambda v: (v >= 35).any()), warned=("warned", "any"))
        row["Dirty quarters"] = int(q["dirty"].sum())
        row["Dirty quarters warned"] = int((q["dirty"] & q["warned"]).sum())
        row["False-alarm quarters"] = int((~q["dirty"] & q["warned"]).sum())
        summ.append(row)
    total = {"Sensor": "ALL 5"}
    total["Guesses checked"] = len(d)
    for a in [1, 2, 3, 6]:
        y = d[d["ahead"] == a]
        total[f"Avg miss {a} h ahead"] = round(y["miss"].abs().mean(), 1)
        total[f"Copy-reading miss {a} h ahead"] = round(y["copy_miss"].abs().mean(), 1)
    fresh = d[d["ahead"] == 1]
    total["Freshest guess within ±5 (%)"] = round(100 * (fresh["miss"].abs() <= 5).mean())
    total["Freshest guess within ±10 (%)"] = round(100 * (fresh["miss"].abs() <= 10).mean())
    for k in ["Dirty quarters", "Dirty quarters warned", "False-alarm quarters"]:
        total[k] = sum(r[k] for r in summ)
    summary = pd.DataFrame(summ + [total])

    # ── per sensor: hour x check grid ─────────────────────────────────────────
    grids = {}
    for s in sensors:
        x = d[d["sensor"] == s]
        g = x.pivot_table(index="hour", columns="check", values="guess", aggfunc="first")
        g.columns = [f"Guess made at {c:02d}:00" for c in g.columns]
        real = x.groupby("hour")["real"].first()
        fresh = x[x["ahead"] == 1].set_index("hour")
        out = pd.DataFrame({"Hour": [f"{h:02d}:00" for h in g.index]})
        out = pd.concat([out, g.reset_index(drop=True)], axis=1)
        out["Really"] = real.reindex(g.index).to_numpy()
        out["Freshest guess"] = fresh["guess"].reindex(g.index).to_numpy()
        out["Freshest miss (guess - real)"] = fresh["miss"].reindex(g.index).to_numpy()
        out["Unhealthy (35+)?"] = np.where(out["Really"] >= 35, "yes", "")
        grids[s] = out

    how = pd.DataFrame({"Column": [
        "Hour", "Guess made at HH:00", "Really", "Freshest guess", "Freshest miss", "Unhealthy (35+)?",
        "Avg miss N h ahead", "Copy-reading miss N h ahead", "Freshest guess within ±5 / ±10",
        "Dirty quarters / warned / false alarms"],
        "Meaning": [
        "One hour of the day (18:00 = the average of 18:00-18:59).",
        "The system's guess for that hour, made at that check. Every hour it checks again with the newest reading; a blank cell = that check was not about this hour (a different quarter, or the hour had passed).",
        "What the sensor really measured that hour (ug/m3).",
        "The last guess made before that hour started (made 1 hour before it).",
        "Freshest guess minus real. Minus = the guess was too low, plus = too high.",
        "yes = the hour really reached 35 or more.",
        "Average size of the miss (up or down) of guesses made N hours before the hour.",
        "The same for the do-nothing rule 'it stays what it is now'. Lower is better; the system should beat it.",
        "Share of the freshest guesses that were within 5 / 10 ug/m3 of reality.",
        "Quarters (6-hour blocks) that really had a 35+ hour; how many got a warning; how many got a warning but stayed clean."]})

    with pd.ExcelWriter(OUT, engine="openpyxl") as xl:
        how.to_excel(xl, sheet_name="How to read", index=False)
        summary.to_excel(xl, sheet_name="Summary", index=False)
        for s, g in grids.items():
            g.to_excel(xl, sheet_name=s[:31].replace("'", ""), index=False)
        for ws in xl.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)
            for c in ws[1]:
                c.font = c.font.copy(bold=True)
            ws.freeze_panes = "B2"
    print(summary.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
