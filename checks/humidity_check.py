"""Humidity check — could damp air be making the PM2.5 readings go up? Every sensor.

Why: low-cost optical PM2.5 sensors count particles by light scattering. In damp air the
particles take up water and swell, so the sensor reads more "PM2.5" than is really there
(hygroscopic growth; e.g. Crilley et al. 2018, Barkjohn et al. 2021). Nights here are calm
AND damp, so part of the night-time "pollution" could be water.

Two humidity numbers per hour:
  device RH / T   measured by the AirAware device itself (stored in readings.csv). If the
                  device sits in a box warmed by its electronics or the sun, this is the
                  air INSIDE the box — warmer and drier than outside.
  outdoor RH / T  Open-Meteo's historical forecast at the sensor (data/openmeteo_weather/),
                  the air outside. Downloaded 26 Nov 2026.

Sheets in checks/humidity_check.xlsx
  device vs outdoor   per sensor, day and night: device T and RH, outdoor T and RH, gaps
  humidity            per sensor, day and night: outdoor RH, share of hours >= 80 / 90 %
  PM by RH band       median PM2.5 in outdoor-RH bands, all / day / night (plain numbers)
  fair RH link        PM2.5 in each RH band compared with the 40-60 % band, holding fixed the
                      time slot (3-hour block of the day x half-month), wind direction (16) and
                      wind-speed band — so night, season and wind are not counted as humidity.
                      Shown for outdoor RH and device RH, every sensor and the whole network.
  swelling curves     what PM2.5 would do from water alone (kappa-Koehler, Crilley 2018) for
                      kappa 0.1 / 0.2 / 0.4, relative to 50 % RH — to compare with the fair link.

    python checks/humidity_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from airaware_ml.core import patterns  # noqa: E402

KMH_UNTIL = pd.Timestamp("2026-09-08 13:00", tz="UTC")
RH_BANDS = [0, 40, 60, 70, 80, 85, 90, 101]
RH_NAMES = ["<40", "40-60", "60-70", "70-80", "80-85", "85-90", "90+"]
REF = "40-60"
SPEED_BANDS = [0, 1, 2, 3, 5, 99]

st = pd.read_csv(ROOT / "data" / "stations.csv")
st = st[st.sensor_id != 15].set_index("sensor_id")

r = pd.read_csv(ROOT / "data" / "readings.csv")
r["ts"] = pd.to_datetime(r["ts"], utc=True)
r.loc[r.ts <= KMH_UNTIL, "wind_speed"] /= 3.6
r = r[r.sensor_id.isin(st.index) & r.pm25.between(0, 500)].dropna(subset=["wind_direction", "wind_speed"])
r["hour"] = r.ts.dt.floor("1h")
rad = np.deg2rad(r.wind_direction)
r["u"], r["v"] = np.sin(rad), np.cos(rad)
H = r.groupby(["sensor_id", "hour"]).agg(pm=("pm25", "mean"), n=("pm25", "size"), u=("u", "mean"), v=("v", "mean"),
                                         speed=("wind_speed", "mean"), dev_rh=("humidity", "mean"),
                                         dev_t=("temperature", "mean")).reset_index()
H = H[H.n >= 2]

om = []
for sid in st.index:
    j = json.loads((ROOT / "data" / "openmeteo_weather" / f"sensor_{sid}.json").read_text())
    w = pd.DataFrame(j["hourly"])
    w["hour"] = pd.to_datetime(w.pop("time"), utc=True)
    om.append(w.assign(sensor_id=sid))
om = pd.concat(om).rename(columns={"relative_humidity_2m": "out_rh", "temperature_2m": "out_t",
                                   "dew_point_2m": "out_dew", "boundary_layer_height": "blh"})
H = H.merge(om[["sensor_id", "hour", "out_rh", "out_t", "out_dew", "blh"]], on=["sensor_id", "hour"], how="left")
H["wind_from"] = np.rad2deg(np.arctan2(H.u, H.v)) % 360
H["sector"] = patterns.sector(H.wind_from)
H["local"] = H.hour.dt.tz_convert("Asia/Hebron")
H["part"] = np.where(H.local.dt.hour.between(9, 17), "day", "night")
H["slot"] = patterns.slots(H["local"])
H["speed_band"] = pd.cut(H.speed, SPEED_BANDS, labels=False, right=False)
H["y"] = np.log(H.pm.clip(lower=1))
H["name"] = H.sensor_id.map(st["name"])
H = H.dropna(subset=["out_rh", "dev_rh"])


def r1(v):
    return None if pd.isna(v) else round(float(v), 1)


def demean(v, groups):
    v = v.astype(float).copy()
    for _ in range(30):
        for g in groups:
            v -= pd.Series(v).groupby(g).transform("mean").to_numpy()
    return v


def fair_bands(d: pd.DataFrame, rh_col: str) -> dict:
    """PM2.5 in each RH band vs the 40-60 % band, same slot / direction / speed band.
    Done by regressing log PM on RH-band dummies with those three fixed effects."""
    d = d.dropna(subset=[rh_col]).copy()
    d["band"] = pd.cut(d[rh_col], RH_BANDS, labels=RH_NAMES, right=False).astype(str)
    groups = [d[c].to_numpy() for c in ("slot", "sector", "speed_band")]
    if "sensor_id" in d and d.sensor_id.nunique() > 1:
        groups = [(d.sensor_id.astype(str) + "_" + d[c].astype(str)).to_numpy() for c in ("slot", "sector", "speed_band")]
    names = [b for b in RH_NAMES if b != REF and (d.band == b).sum() >= 20]
    if (d.band == REF).sum() < 20 or not names:
        return {}
    X = np.column_stack([demean((d.band == b).to_numpy(float), groups) for b in names])
    y = demean(d.y.to_numpy(), groups)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    out = {f"{b}": round(100 * (np.exp(c) - 1)) for b, c in zip(names, coef)}
    out.update({f"{b} hours": int((d.band == b).sum()) for b in RH_NAMES})
    return out


def swelling(rh, kappa):
    a = np.asarray(rh, float) / 100
    return 1 + (kappa / 1.65) / (1 / a - 1)


cmp, hum, bands, fair = [], [], [], []
for sid, s in st.iterrows():
    g = H[H.sensor_id == sid]
    if len(g) < 300:
        continue
    for part in ("all", "day", "night"):
        x = g if part == "all" else g[g.part == part]
        cmp.append({"sensor": s["name"], "city": s.city, "hours": part, "n": len(x),
                    "device T": r1(x.dev_t.mean()), "outdoor T": r1(x.out_t.mean()),
                    "device - outdoor T": r1((x.dev_t - x.out_t).mean()),
                    "device RH": r1(x.dev_rh.mean()), "outdoor RH": r1(x.out_rh.mean()),
                    "device - outdoor RH": r1((x.dev_rh - x.out_rh).mean()),
                    "RH correlation": round(float(x.dev_rh.corr(x.out_rh)), 2)})
        hum.append({"sensor": s["name"], "city": s.city, "hours": part, "n": len(x),
                    "outdoor RH mean": r1(x.out_rh.mean()), "outdoor RH >= 80 %": round(100 * (x.out_rh >= 80).mean()),
                    "outdoor RH >= 90 %": round(100 * (x.out_rh >= 90).mean()),
                    "device RH mean": r1(x.dev_rh.mean()), "device RH >= 80 %": round(100 * (x.dev_rh >= 80).mean())})
        cut = pd.cut(x.out_rh, RH_BANDS, labels=RH_NAMES, right=False)
        row = {"sensor": s["name"], "city": s.city, "hours": part}
        for b in RH_NAMES:
            v = x.pm[cut == b]
            row[f"{b} hours"] = len(v)
            row[f"{b} median PM2.5"] = r1(v.median()) if len(v) >= 10 else None
        bands.append(row)
    for col, label in (("out_rh", "outdoor RH"), ("dev_rh", "device RH")):
        fair.append({"sensor": s["name"], "city": s.city, "humidity used": label, **fair_bands(g, col)})
for col, label in (("out_rh", "outdoor RH"), ("dev_rh", "device RH")):
    fair.append({"sensor": "WHOLE NETWORK", "city": "", "humidity used": label, **fair_bands(H, col)})

curves = pd.DataFrame({"RH %": [30, 50, 60, 70, 80, 85, 90, 95]})
for k in (0.1, 0.2, 0.4):
    curves[f"kappa {k}: % vs 50 % RH"] = np.round(100 * (swelling(curves["RH %"], k) / swelling(50, k) - 1)).astype(int)

out = ROOT / "checks" / "humidity_check.xlsx"
fair_df = pd.DataFrame(fair)
cols = ["sensor", "city", "humidity used"] + [b for b in RH_NAMES if b != REF] + [f"{b} hours" for b in RH_NAMES]
fair_df = fair_df.reindex(columns=cols)
with pd.ExcelWriter(out) as xw:
    pd.DataFrame(cmp).to_excel(xw, sheet_name="device vs outdoor", index=False)
    pd.DataFrame(hum).to_excel(xw, sheet_name="humidity", index=False)
    pd.DataFrame(bands).to_excel(xw, sheet_name="PM by RH band", index=False)
    fair_df.to_excel(xw, sheet_name="fair RH link", index=False)
    curves.to_excel(xw, sheet_name="swelling curves", index=False)

pd.set_option("display.width", 260)
c = pd.DataFrame(cmp)
print(c[c.hours != "all"].to_string(index=False))
h = pd.DataFrame(hum)
print("\n" + h[h.hours != "all"].to_string(index=False))
b = pd.DataFrame(bands)
print("\n" + b[b.hours == "all"].to_string(index=False))
print("\nFAIR: % more PM2.5 than at 40-60 % RH (same slot, direction, speed band)")
print(fair_df[["sensor", "humidity used"] + [x for x in RH_NAMES if x != REF] + [f"{x} hours" for x in ("80-85", "85-90", "90+")]].to_string(index=False))
print("\n" + curves.to_string(index=False))
print("\nwritten", out)
