"""Plain check, no model: Tulkarem hours with EAST wind, day vs night, with their PM2.5.

East wind = blowing FROM E, ESE or SE (78.75 - 146.25 deg). West wind (W, WNW, NW) is shown
next to it for comparison. Day = 09:00-17:59 local time, night = 18:00-08:59.
Same hourly rules as tulkarem_wind_hours.py (mean of the clock hour, >= 2 of 4 readings,
wind averaged as a vector).
Writes checks/tulkarem_east_day_night.xlsx: a summary sheet and every east-wind hour as a row.

    python checks/tulkarem_east_day_night.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SENSORS = {1: "Tulkarem Municipality", 3: "PTUK (Kadoorie)", 6: "Kufr Soor", 7: "Attil", 13: "Anabta"}
NAMES = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
EAST, WEST = {"E", "ESE", "SE"}, {"W", "WNW", "NW"}

r = pd.read_csv(ROOT / "data" / "readings.csv")
r["ts"] = pd.to_datetime(r["ts"], utc=True)
r = r[r.sensor_id.isin(SENSORS) & r.pm25.between(0, 500)].dropna(subset=["wind_direction"])
r["hour"] = r.ts.dt.floor("1h")
rad = np.deg2rad(r.wind_direction)
r["u"], r["v"] = np.sin(rad), np.cos(rad)
h = r.groupby(["sensor_id", "hour"]).agg(pm25=("pm25", "mean"), n=("pm25", "size"), u=("u", "mean"),
                                         v=("v", "mean"), speed=("wind_speed", "mean")).reset_index()
h = h[h.n >= 2]
h["wind_from_deg"] = (np.rad2deg(np.arctan2(h.u, h.v)) % 360).round()
h["direction"] = [NAMES[i] for i in ((h.wind_from_deg + 11.25) % 360 // 22.5).astype(int)]
h["local time"] = h.hour.dt.tz_convert("Asia/Hebron").dt.tz_localize(None)
h["day/night"] = np.where(h["local time"].dt.hour.between(9, 17), "day", "night")
h["sensor"] = h.sensor_id.map(SENSORS)
h["side"] = np.where(h.direction.isin(EAST), "east", np.where(h.direction.isin(WEST), "west", "other"))

rows = []
for sid, name in SENSORS.items():
    g = h[h.sensor_id == sid]
    row = {"sensor": name}
    for side in ("east", "west"):
        for part in ("day", "night"):
            x = g[(g.side == side) & (g["day/night"] == part)]
            row[f"{side} {part} hours"] = len(x)
            row[f"{side} {part} median PM2.5"] = round(x.pm25.median(), 1) if len(x) else None
    rows.append(row)
summary = pd.DataFrame(rows)

east = h[h.side == "east"].sort_values(["sensor_id", "hour"])
east = east[["sensor", "local time", "day/night", "direction", "wind_from_deg", "speed", "pm25"]].rename(
    columns={"wind_from_deg": "wind from (deg)", "speed": "wind m/s", "pm25": "PM2.5"})
east["wind m/s"] = east["wind m/s"].round(1); east["PM2.5"] = east["PM2.5"].round(1)

out = ROOT / "checks" / "tulkarem_east_day_night.xlsx"
with pd.ExcelWriter(out) as xw:
    summary.to_excel(xw, sheet_name="summary", index=False)
    east[east["day/night"] == "day"].to_excel(xw, sheet_name="east wind - day", index=False)
    east[east["day/night"] == "night"].to_excel(xw, sheet_name="east wind - night", index=False)
pd.set_option("display.width", 250)
print(summary.to_string(index=False))
d = east[east["day/night"] == "day"]
print("\nEast-wind DAY hours by local hour (count / median PM2.5):")
print(d.assign(hr=d["local time"].dt.hour).groupby("hr")["PM2.5"].agg(["size", "median"]).round(1).T.to_string())
print("\nwritten", out)
