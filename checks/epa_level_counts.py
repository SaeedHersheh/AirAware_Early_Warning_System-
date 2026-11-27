"""How often did each sensor reach each US EPA AQI level (2024 PM2.5 breakpoints)?

Plain counting, no model. One hour = the mean of that clock hour's readings (>= 2 of 4).
Levels (ug/m3):  Good 0-9 | Moderate 9-35 | Unhealthy for Sensitive Groups 35-55 |
                 Unhealthy 55-125 | Very Unhealthy 125-225 | Hazardous 225+  (US EPA AQI 2024, rounded)
Day = 09:00-17:59, night = the rest.

Also counted for the notification line (35 and above):
  days      how many different days had at least one such hour
  spells    how many separate runs of such hours (a gap of 3+ hours starts a new spell)
  24 h avg  hours where the running 24-hour average was 35+ (the official EPA way)

Writes checks/epa_level_counts.xlsx.

    python checks/epa_level_counts.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SENSORS = {5: "Hijjawi", 10: "Beit Iba", 1: "Tulkarem Municipality", 13: "Anabta", 11: "Ya'bad"}
LEVELS = [0, 9, 35, 55, 125, 225, 1e9]   # a level starts AT its number
NAMES = ["Good", "Moderate", "Unhealthy for Sensitive", "Unhealthy", "Very Unhealthy", "Hazardous"]
LINE = 35

r = pd.read_csv(ROOT / "data" / "readings.csv")
r["ts"] = pd.to_datetime(r["ts"], utc=True)
r = r[r.sensor_id.isin(SENSORS) & r.pm25.between(0, 1000)]
r["hour"] = r.ts.dt.floor("1h")
h = r.groupby(["sensor_id", "hour"]).agg(pm=("pm25", "mean"), n=("pm25", "size")).reset_index()
h = h[h.n >= 2].copy()
h["local"] = h.hour.dt.tz_convert("Asia/Hebron")
h["part"] = np.where(h.local.dt.hour.between(9, 17), "day", "night")
h["level"] = pd.cut(h.pm, LEVELS, labels=NAMES, right=False)
h["month"] = h.local.dt.strftime("%m %b")

levels, months, line = [], [], []
for sid, name in SENSORS.items():
    g = h[h.sensor_id == sid].sort_values("hour")
    for part in ("all", "day", "night"):
        x = g if part == "all" else g[g.part == part]
        row = {"sensor": name, "hours": part, "total": len(x)}
        for lv in NAMES:
            k = int((x.level == lv).sum())
            row[lv] = k
            row[f"{lv} %"] = round(100 * k / len(x), 1)
        levels.append(row)

    above = g[g.pm >= LINE]
    gaps = above.hour.diff() > pd.Timedelta(hours=3)
    rolling = g.set_index("hour").pm.rolling("24h", min_periods=12).mean()
    line.append({"sensor": name, "hours 35+": len(above),
                 "% of hours": round(100 * len(above) / len(g), 1),
                 "night share of them %": round(100 * (above.part == "night").mean()) if len(above) else None,
                 "days with any": above.local.dt.date.nunique(),
                 "spells": int(gaps.sum() + (1 if len(above) else 0)),
                 "longest spell h": int(above.groupby(gaps.cumsum()).size().max()) if len(above) else 0,
                 "hours 24h-avg 35+": int((rolling >= LINE).sum()),
                 "highest hour": round(g.pm.max(), 1)})
    m = g.groupby("month").agg(hours=("pm", "size"), above=("pm", lambda v: int((v >= LINE).sum())))
    months.append(m.rename(columns={"hours": f"{name} hours", "above": f"{name} 35+"}))

out = ROOT / "checks" / "epa_level_counts.xlsx"
lv, ln, mo = pd.DataFrame(levels), pd.DataFrame(line), pd.concat(months, axis=1).fillna(0).astype(int)
with pd.ExcelWriter(out) as xw:
    ln.to_excel(xw, sheet_name="notification line 35", index=False)
    lv.to_excel(xw, sheet_name="hours per level", index=False)
    mo.to_excel(xw, sheet_name="35+ per month")
pd.set_option("display.width", 250)
print(ln.to_string(index=False))
print("\n" + lv[["sensor", "hours", "total"] + NAMES].to_string(index=False))
print("\n" + mo.to_string())
print("\nwritten", out)
