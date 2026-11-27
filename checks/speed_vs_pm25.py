"""How much does PM2.5 rise when the wind slows down? Every sensor. No warning model.

Same hours as all_sensors_wind_check.py (clock-hour means, >= 2 of 4 readings, wind speed
converted to m/s for data before 8 Sep 2026 13:00 UTC). Speeds below 0.3 m/s are set to 0.3.

1. Plain table: median PM2.5 in speed bands (0-1, 1-2, 2-3, 3-5, 5+ m/s), day and night.
2. The link as one number per sensor — the "elasticity" b in  log(PM2.5) = a + b * log(speed):
   a 1% drop in wind speed goes with about -b % more PM2.5, and when the wind HALVES,
   PM2.5 changes by 2^(-b) - 1. Three versions, from plain to fair:
     raw          all hours together (mixes night/day and season with speed)
     same time    only compared inside the same 3-hour block of the day and half-month
     same time + direction   also inside the same wind direction (16 directions)
   "same time + direction" is the fairest: it is the speed effect with time of day, season
   and direction held fixed. 90% ranges from 400 bootstrap resamples of whole days.
   Also "same time" for day hours only and night hours only.
Writes checks/speed_vs_pm25.xlsx.

    python checks/speed_vs_pm25.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from airaware_ml.core import patterns  # noqa: E402

KMH_UNTIL = pd.Timestamp("2026-09-08 13:00", tz="UTC")
BANDS = [0, 1, 2, 3, 5, 99]
BAND_NAMES = ["0-1 m/s", "1-2 m/s", "2-3 m/s", "3-5 m/s", "5+ m/s"]
BOOT = 400

st = pd.read_csv(ROOT / "data" / "stations.csv")
st = st[st.sensor_id != 15].set_index("sensor_id")
r = pd.read_csv(ROOT / "data" / "readings.csv")
r["ts"] = pd.to_datetime(r["ts"], utc=True)
r.loc[r.ts <= KMH_UNTIL, "wind_speed"] /= 3.6
r = r[r.sensor_id.isin(st.index) & r.pm25.between(0, 500)].dropna(subset=["wind_direction", "wind_speed"])
r["hour"] = r.ts.dt.floor("1h")
rad = np.deg2rad(r.wind_direction)
r["u"], r["v"] = np.sin(rad), np.cos(rad)
H = r.groupby(["sensor_id", "hour"]).agg(pm=("pm25", "mean"), n=("pm25", "size"), u=("u", "mean"),
                                         v=("v", "mean"), speed=("wind_speed", "mean")).reset_index()
H = H[H.n >= 2].copy()
H["wind_from"] = np.rad2deg(np.arctan2(H.u, H.v)) % 360
H["sector"] = patterns.sector(H.wind_from)
H["local"] = H.hour.dt.tz_convert("Asia/Hebron")
H["part"] = np.where(H.local.dt.hour.between(9, 17), "day", "night")
H["slot"] = patterns.slots(H["local"])
H["day_id"] = H.local.dt.normalize()
H["y"] = np.log(H.pm.clip(lower=1))
H["x"] = np.log(H.speed.clip(lower=0.3))


def demean(v: np.ndarray, groups: list) -> np.ndarray:
    """Remove group means (alternating projections; exact for one group, converges for two)."""
    v = v.astype(float).copy()
    for _ in range(1 if len(groups) == 1 else 30):
        for g in groups:
            v -= pd.Series(v).groupby(g).transform("mean").to_numpy()
    return v


def slope(d: pd.DataFrame, by: list) -> float:
    if len(d) < 50:
        return np.nan
    groups = [d[c].to_numpy() for c in by]
    y, x = (demean(d.y.to_numpy(), groups), demean(d.x.to_numpy(), groups)) if by else \
           (d.y.to_numpy() - d.y.mean(), d.x.to_numpy() - d.x.mean())
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else np.nan


def with_range(d: pd.DataFrame, by: list, seed=0):
    b = slope(d, by)
    idx = d.groupby("day_id").indices          # resample whole days (hours within a day are linked)
    days = list(idx)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(days), len(days))
        rows = np.concatenate([idx[days[p]] for p in pick])
        boots.append(slope(d.iloc[rows], by))
    lo, hi = np.nanpercentile(boots, [5, 95])
    return b, lo, hi


def half(b):
    return None if pd.isna(b) else round(100 * (2 ** (-b) - 1))


bands, links = [], []
for sid, s in st.iterrows():
    g = H[H.sensor_id == sid]
    if len(g) < 300:
        continue
    name = s["name"]
    for part in ("all", "day", "night"):
        x = g if part == "all" else g[g.part == part]
        cut = pd.cut(x.speed, BANDS, labels=BAND_NAMES, right=False)
        row = {"sensor": name, "city": s.city, "hours": part}
        for b in BAND_NAMES:
            v = x.pm[cut == b]
            row[f"{b} hours"] = len(v)
            row[f"{b} median PM2.5"] = round(float(v.median()), 1) if len(v) >= 10 else None
        bands.append(row)

    b_raw = slope(g, [])
    b_t, lo_t, hi_t = with_range(g, ["slot"])
    b_td, lo_td, hi_td = with_range(g, ["slot", "sector"])
    b_day = slope(g[g.part == "day"], ["slot"])
    b_night = slope(g[g.part == "night"], ["slot"])
    links.append({
        "sensor": name, "city": s.city, "hours": len(g),
        "raw b": round(b_raw, 2), "raw: wind halves -> PM2.5 %": half(b_raw),
        "same time b": round(b_t, 2), "same time 90% range": f"{lo_t:.2f} to {hi_t:.2f}",
        "same time: wind halves -> PM2.5 %": half(b_t),
        "same time+direction b": round(b_td, 2), "same time+direction 90% range": f"{lo_td:.2f} to {hi_td:.2f}",
        "same time+direction: wind halves -> PM2.5 %": half(b_td),
        "+% per 1% slower (same time+direction)": round(-b_td, 2),
        "day only b": round(b_day, 2), "day: wind halves -> %": half(b_day),
        "night only b": round(b_night, 2), "night: wind halves -> %": half(b_night),
    })
    print(f"{name:24s} raw {half(b_raw):+4d}%   same time {half(b_t):+4d}%   same time+dir {half(b_td):+4d}% "
          f"({lo_td:.2f}..{hi_td:.2f})   day {half(b_day)}%  night {half(b_night)}%", flush=True)

out = ROOT / "checks" / "speed_vs_pm25.xlsx"
with pd.ExcelWriter(out) as xw:
    pd.DataFrame(links).to_excel(xw, sheet_name="speed link", index=False)
    pd.DataFrame(bands).to_excel(xw, sheet_name="speed bands", index=False)
pd.set_option("display.width", 250)
bd = pd.DataFrame(bands)
print("\n" + bd[bd.hours == "night"][["sensor"] + [f"{b} {k}" for b in BAND_NAMES for k in ("hours", "median PM2.5")]].to_string(index=False))
print("\n" + bd[bd.hours == "day"][["sensor"] + [f"{b} {k}" for b in BAND_NAMES for k in ("hours", "median PM2.5")]].to_string(index=False))
print("\nwritten", out)
