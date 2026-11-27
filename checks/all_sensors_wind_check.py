"""Full wind check for EVERY sensor — raw numbers first, then the fair comparison.

Only data/readings.csv is used. No model.

Hours:  one hour = mean of the sensor's readings in that clock hour (needs >= 2 of 4);
        wind = where it blows FROM, averaged as a vector over the hour; 16 directions.
Day   = 09:00-17:59 local time.  Night = 18:00-08:59.  Wind speed in m/s (Open-Meteo);
        "slow-wind %" = share of hours with wind <= 2 m/s.
East  = E, ESE, SE.   West = W, WNW, NW.

Sheets in checks/all_sensors_wind_check.xlsx
  summary          one row per sensor: data period, medians, east/west by day/night,
                   and the directions that passed the fair test (all hours, day, night)
  raw by direction every sensor x 16 directions: hours and median PM2.5, all / day / night
  east vs west     every sensor: east and west wind, day and night, hours and median PM2.5
  fair all/day/night
                   every sensor x 16 directions: PM2.5 with this wind vs OTHER winds, only
                   comparing hours in the same 3-hour block of the day and the same
                   half-month (core/patterns.py). x other winds, ug/m3 difference, hours
                   compared, p (500 day-shift luck tests), q (corrected for 16 directions),
                   clear = q < 0.05 and >= +2 ug/m3 and >= 30 hours compared.

    python checks/all_sensors_wind_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from airaware_ml.core import patterns  # noqa: E402

NAMES = patterns.NAMES
EAST, WEST = {"E", "ESE", "SE"}, {"W", "WNW", "NW"}
st = pd.read_csv(ROOT / "data" / "stations.csv")
st = st[st.sensor_id != 15].set_index("sensor_id")

r = pd.read_csv(ROOT / "data" / "readings.csv")
r["ts"] = pd.to_datetime(r["ts"], utc=True)
# Unit fix: AirAware stored wind speed in km/h up to 8 Sep 2026 13:00 UTC and in m/s from
# 13:15 UTC on (checked against Open-Meteo's historical forecast: before 8.6 stored vs 8.3 km/h,
# after 2.1 stored vs 2.2 m/s). Convert the early part to m/s.
KMH_UNTIL = pd.Timestamp("2026-09-08 13:00", tz="UTC")
r.loc[r.ts <= KMH_UNTIL, "wind_speed"] /= 3.6
r = r[r.sensor_id.isin(st.index) & r.pm25.between(0, 500)].dropna(subset=["wind_direction"])
r["hour"] = r.ts.dt.floor("1h")
rad = np.deg2rad(r.wind_direction)
r["u"], r["v"] = np.sin(rad), np.cos(rad)
H = r.groupby(["sensor_id", "hour"]).agg(pm=("pm25", "mean"), n=("pm25", "size"), u=("u", "mean"),
                                         v=("v", "mean"), speed=("wind_speed", "mean")).reset_index()
H = H[H.n >= 2]
H["wind_from"] = np.rad2deg(np.arctan2(H.u, H.v)) % 360
H["direction"] = [NAMES[i] for i in patterns.sector(H.wind_from)]
H["local"] = H.hour.dt.tz_convert("Asia/Hebron")
H["part"] = np.where(H.local.dt.hour.between(9, 17), "day", "night")
H["side"] = np.where(H.direction.isin(EAST), "east", np.where(H.direction.isin(WEST), "west", "other"))


def med(x):
    return round(float(x.median()), 1) if len(x) else None


def avg(x):
    return round(float(x.mean()), 1) if len(x) else None


def slow(x):
    return round(100 * float((x <= patterns_slow).mean())) if len(x) else None


patterns_slow = 2.0      # m/s: "slow wind"


raw, ew, fair, summary = [], [], {"all": [], "day": [], "night": []}, []
for sid, s in st.iterrows():
    g = H[H.sensor_id == sid]
    if len(g) < 300:
        continue
    name = s["name"]
    for d in NAMES:
        x = g[g.direction == d]
        raw.append({"sensor": name, "city": s.city, "wind from": d, "hours": len(x), "median PM2.5": med(x.pm),
                    "day hours": int((x.part == "day").sum()), "day median": med(x.pm[x.part == "day"]),
                    "night hours": int((x.part == "night").sum()), "night median": med(x.pm[x.part == "night"]),
                    "avg wind m/s": avg(x.speed), "day avg wind m/s": avg(x.speed[x.part == "day"]),
                    "night avg wind m/s": avg(x.speed[x.part == "night"])})
    row = {"sensor": name, "city": s.city}
    for side in ("east", "west"):
        for part in ("day", "night"):
            x = g[(g.side == side) & (g.part == part)]
            row[f"{side} {part} hours"] = len(x)
            row[f"{side} {part} median"] = med(x.pm)
            row[f"{side} {part} avg wind m/s"] = avg(x.speed)
    ew.append(row)

    table = g.set_index("hour")[["pm", "wind_from", "local", "part"]].assign(level=0)
    found = {}
    for part, t in (("all", table), ("day", table[table.part == "day"]), ("night", table[table.part == "night"])):
        res = patterns.significance(t)
        clear = patterns.clearly_dirtier(res)
        for k, x in res.iterrows():
            fair[part].append({"sensor": name, "city": s.city, "wind from": NAMES[k], "hours": int(x.hours),
                               "hours compared": int(x.paired),
                               "x other winds": None if pd.isna(x.times_other) else round(float(x.times_other), 2),
                               "ug/m3 vs other winds": None if pd.isna(x.excess) else round(float(x.excess), 1),
                               "p": None if pd.isna(x.p) else round(float(x.p), 3),
                               "q": None if pd.isna(x.q) else round(float(x.q), 3), "clear": bool(clear[k])})
        found[part] = ", ".join(f"{NAMES[k]} +{res.loc[k, 'excess']:.1f}" for k in res.index[clear]) or "-"
    summary.append({"sensor": name, "city": s.city, "hours": len(g),
                    "from": f"{g.local.min():%d %b}", "to": f"{g.local.max():%d %b}",
                    "median PM2.5": med(g.pm), "day median": med(g.pm[g.part == "day"]),
                    "night median": med(g.pm[g.part == "night"]),
                    "day avg wind m/s": avg(g.speed[g.part == "day"]), "night avg wind m/s": avg(g.speed[g.part == "night"]),
                    "day slow-wind %": slow(g.speed[g.part == "day"]), "night slow-wind %": slow(g.speed[g.part == "night"]),
                    "clear (all hours)": found["all"], "clear (day)": found["day"], "clear (night)": found["night"]})
    print(f"{name:24s} all: {found['all']:30s} day: {found['day']:25s} night: {found['night']}", flush=True)

out = ROOT / "checks" / "all_sensors_wind_check.xlsx"
with pd.ExcelWriter(out) as xw:
    pd.DataFrame(summary).to_excel(xw, sheet_name="summary", index=False)
    pd.DataFrame(raw).to_excel(xw, sheet_name="raw by direction", index=False)
    pd.DataFrame(ew).to_excel(xw, sheet_name="east vs west", index=False)
    for part, rows in fair.items():
        pd.DataFrame(rows).to_excel(xw, sheet_name=f"fair {part}", index=False)
pd.set_option("display.width", 250)
print("\n" + pd.DataFrame(summary).drop(columns=["clear (all hours)", "clear (day)", "clear (night)"]).to_string(index=False))
print("\n" + pd.DataFrame(ew).to_string(index=False))
print("\nwritten", out)
