"""Plain check, no model: Tulkarem wind hours and PM2.5 for each wind direction.

From data/readings.csv (the AirAware readings, 15-minute rows) only:
  * one hour = the mean of that sensor's readings in that clock hour (needs >= 2 of 4)
  * wind direction = where the wind blows FROM (Open-Meteo value stored by AirAware)
    averaged as a vector over the hour, then put into one of 16 directions
  * day = 08:00-17:59 local time, night = the rest
Writes checks/tulkarem_wind_hours.xlsx (one sheet per sensor + a summary sheet).

    python checks/tulkarem_wind_hours.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SENSORS = {1: "Tulkarem Municipality", 3: "PTUK (Kadoorie)", 6: "Kufr Soor", 7: "Attil", 13: "Anabta"}
NAMES = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

r = pd.read_csv(ROOT / "data" / "readings.csv", parse_dates=["ts"])
r["ts"] = pd.to_datetime(r["ts"], utc=True)
r = r[r.sensor_id.isin(SENSORS) & r.pm25.between(0, 500)].dropna(subset=["wind_direction"])
r["hour"] = r.ts.dt.floor("1h")
rad = np.deg2rad(r.wind_direction)
r["u"], r["v"] = np.sin(rad), np.cos(rad)

h = r.groupby(["sensor_id", "hour"]).agg(pm25=("pm25", "mean"), n=("pm25", "size"),
                                         u=("u", "mean"), v=("v", "mean"), speed=("wind_speed", "mean")).reset_index()
h = h[h.n >= 2]
h["wind_from_deg"] = np.rad2deg(np.arctan2(h.u, h.v)) % 360
h["direction"] = [NAMES[i] for i in ((h.wind_from_deg + 11.25) % 360 // 22.5).astype(int)]
h["local"] = h.hour.dt.tz_convert("Asia/Hebron")
h["day"] = np.where(h.local.dt.hour.between(8, 17), "day", "night")

sheets, summary = {}, []
for sid, name in SENSORS.items():
    g = h[h.sensor_id == sid]
    t = pd.DataFrame(index=pd.Index(NAMES, name="wind from"))
    t["hours"] = g.groupby("direction").size()
    t["share of hours %"] = (100 * t["hours"] / len(g)).round(1)
    t["median PM2.5"] = g.groupby("direction").pm25.median().round(1)
    t["mean PM2.5"] = g.groupby("direction").pm25.mean().round(1)
    for part in ("day", "night"):
        gp = g[g.day == part]
        t[f"{part} hours"] = gp.groupby("direction").size()
        t[f"{part} median PM2.5"] = gp.groupby("direction").pm25.median().round(1)
    t["median wind m/s"] = g.groupby("direction").speed.median().round(1)
    t = t.fillna(0).astype({c: int for c in ["hours", "day hours", "night hours"]})
    sheets[name[:31]] = t
    summary.append({"sensor": name, "hours": len(g), "from": f"{g.local.min():%d %b %Y}", "to": f"{g.local.max():%d %b %Y}",
                    "median PM2.5": round(g.pm25.median(), 1), "day median": round(g[g.day == 'day'].pm25.median(), 1),
                    "night median": round(g[g.day == 'night'].pm25.median(), 1)})

out = ROOT / "checks" / "tulkarem_wind_hours.xlsx"
with pd.ExcelWriter(out) as xw:
    pd.DataFrame(summary).to_excel(xw, sheet_name="summary", index=False)
    for name, t in sheets.items():
        t.to_excel(xw, sheet_name=name)
pd.set_option("display.width", 250)
print(pd.DataFrame(summary).to_string(index=False))
for name, t in sheets.items():
    print(f"\n{name}\n{t.to_string()}")
print("\nwritten", out)
