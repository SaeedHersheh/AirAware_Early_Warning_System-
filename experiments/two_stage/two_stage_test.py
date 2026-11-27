"""Two-stage test on 5 sensors: a PATTERN FINDER tells a PREDICTOR what each sensor is heavy on.

Sensors: Hijjawi (5), Beit Iba (10), Tulkarem Municipality (1), Anabta (13), Ya'bad (11).
Data: the main AirAware readings only (PM2.5, wind direction, wind speed, device humidity and
temperature). Clock-hour means (>= 2 of 4 readings). Wind speed stored in km/h before
8 Sep 2026 13:00 UTC is converted to m/s.

STAGE 1 — pattern finder (one model for the 5 sensors, sensor is an input)
  log PM2.5 of an hour  <-  sensor + 6 factor groups of that same hour:
      time of day (sin/cos of hour) | season (day of year) | wind direction (sin/cos) |
      wind speed | humidity | temperature
  No PM2.5 history goes in, so the model can only explain PM2.5 by the factors.
  Gradient-boosted trees (scikit-learn HistGradientBoostingRegressor).
  Weighing the factors: EXACT Shapley values over the 6 groups (all 64 combinations;
  a factor "absent" = filled in from 40 random hours of the same sensor). For every hour
  this splits the model's PM2.5 (ug/m3) into: the sensor's average + how much each
  factor pushed it up or down. Per sensor, the average size of each push = its PROFILE.

STAGE 2 — predictor, 3 hours ahead
  PM2.5 at t+3  <-  sensor, PM2.5 now and 1 h before, how far "now" is from what the
  weather explains (now - stage-1 expectation), and stage 1's 6 pushes + expectation for
  the weather at t+3. The pushes are in ug/m3 and specific to the sensor, so a sensor whose
  profile is heavy on wind gets big wind pushes — the predictor works on what matters there.
  (Weather at t+3 is the actual weather, standing in for a forecast: slightly optimistic.)

Honesty: train before 24 Oct 2026, test 24 Oct - 26 Nov (never seen). Stage-1 inputs to
stage 2's TRAINING rows come from stage-1 models that did not see those weeks (4 blocks),
so stage 2 does not learn to over-trust stage 1.

Compared on the test weeks with:
  as now        PM2.5 at t+3 = PM2.5 now
  direct        same trees, PM2.5 now / before + the raw weather at t+3 (no stage 1)
  two-stage     this
Scores: average error (MAE, ug/m3) and F1 for "PM2.5 >= 25 ug/m3 at t+3".

    python experiments/two_stage/two_stage_test.py
"""
import itertools
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SENSORS = {5: "Hijjawi", 10: "Beit Iba", 1: "Tulkarem Municipality", 13: "Anabta", 11: "Ya'bad"}
KMH_UNTIL = pd.Timestamp("2026-09-08 13:00", tz="UTC")
CUT = pd.Timestamp("2026-10-24", tz="Asia/Hebron")
AHEAD, HIGH, BG = 3, 25.0, 40
GROUPS = {"time of day": ["hr_sin", "hr_cos"], "season": ["doy"], "wind direction": ["wd_sin", "wd_cos"],
          "wind speed": ["speed"], "humidity": ["rh"], "temperature": ["temp"]}
FACTORS = [c for cols in GROUPS.values() for c in cols]
X1 = ["sensor"] + FACTORS
GB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0,
          categorical_features=[0], random_state=0)


def load() -> pd.DataFrame:
    r = pd.read_csv(ROOT / "data" / "readings.csv")
    r["ts"] = pd.to_datetime(r["ts"], utc=True)
    r.loc[r.ts <= KMH_UNTIL, "wind_speed"] /= 3.6
    r = r[r.sensor_id.isin(SENSORS) & r.pm25.between(0, 500)].dropna(
        subset=["wind_direction", "wind_speed", "humidity", "temperature"])
    r["hour"] = r.ts.dt.floor("1h")
    rad = np.deg2rad(r.wind_direction)
    r["u"], r["v"] = np.sin(rad), np.cos(rad)
    h = r.groupby(["sensor_id", "hour"]).agg(pm=("pm25", "mean"), n=("pm25", "size"), u=("u", "mean"), v=("v", "mean"),
                                             speed=("wind_speed", "mean"), rh=("humidity", "mean"),
                                             temp=("temperature", "mean")).reset_index()
    h = h[h.n >= 2].copy()
    wd = np.arctan2(h.u, h.v)
    h["wd_sin"], h["wd_cos"] = np.sin(wd), np.cos(wd)
    loc = h.hour.dt.tz_convert("Asia/Hebron")
    h["local"] = loc
    h["hr_sin"], h["hr_cos"] = np.sin(2 * np.pi * loc.dt.hour / 24), np.cos(2 * np.pi * loc.dt.hour / 24)
    h["doy"] = loc.dt.dayofyear
    h["sensor"] = h.sensor_id
    h["y"] = np.log(h.pm.clip(lower=1))
    return h.drop(columns=["u", "v", "n"]).reset_index(drop=True)


def fit1(d):
    return HistGradientBoostingRegressor(**GB).fit(d[X1], d["y"])


def shapley(model, rows: pd.DataFrame, background: pd.DataFrame, seed=0) -> pd.DataFrame:
    """Exact Shapley values of the 6 factor groups for every row, in ug/m3 of the model's output."""
    names = list(GROUPS)
    G = len(names)
    rng = np.random.default_rng(seed)
    bg = background.sample(min(BG, len(background)), random_state=int(rng.integers(1e9)))[FACTORS].to_numpy()
    x = rows[FACTORS].to_numpy()
    n, B = len(x), len(bg)
    cols = {g: [FACTORS.index(c) for c in GROUPS[g]] for g in names}
    sensor = np.repeat(rows["sensor"].to_numpy(), B)
    value = {}
    for mask in range(2 ** G):
        m = np.repeat(bg[None, :, :], n, axis=0).reshape(n * B, -1).copy()
        xi = np.repeat(x, B, axis=0)
        for k, g in enumerate(names):
            if mask >> k & 1:
                m[:, cols[g]] = xi[:, cols[g]]
        frame = pd.DataFrame(np.column_stack([sensor, m]), columns=X1)
        value[mask] = np.exp(model.predict(frame)).reshape(n, B).mean(1)
    phi = np.zeros((n, G))
    for k in range(G):
        for mask in range(2 ** G):
            if mask >> k & 1:
                continue
            s = bin(mask).count("1")
            w = math.factorial(s) * math.factorial(G - s - 1) / math.factorial(G)
            phi[:, k] += w * (value[mask | 1 << k] - value[mask])
    out = pd.DataFrame(phi, columns=[f"push {g}" for g in names], index=rows.index)
    out["expected"] = value[2 ** G - 1]
    out["base"] = value[0]
    return out


def stage1_features(h: pd.DataFrame) -> pd.DataFrame:
    """Stage-1 pushes for every hour: out-of-block for training hours, train-model for test hours."""
    train = h[h.local < CUT]
    parts = []
    blocks = np.array_split(np.sort(train.local.dt.normalize().unique()), 4)
    for i, days in enumerate(blocks):
        inside = train.local.dt.normalize().isin(days)
        m = fit1(train[~inside])
        for sid in SENSORS:
            rows = train[inside & (train.sensor_id == sid)]
            bg = train[~inside & (train.sensor_id == sid)]
            if len(rows):     # a sensor that only starts in this block: its own hours as the reference
                parts.append(shapley(m, rows, bg if len(bg) >= BG else rows, seed=i))
        print(f"  stage 1 block {i + 1}/4 done", flush=True)
    m_all = fit1(train)
    test = h[h.local >= CUT]
    for sid in SENSORS:
        rows = test[test.sensor_id == sid]
        if len(rows):
            parts.append(shapley(m_all, rows, train[train.sensor_id == sid], seed=9))
    print("  stage 1 test hours done", flush=True)
    return pd.concat(parts).sort_index(), m_all


def profile(h, pushes) -> pd.DataFrame:
    """Per sensor (training hours): average size of each push in ug/m3 and as a share."""
    t = h[h.local < CUT].join(pushes)
    rows = []
    for sid, name in SENSORS.items():
        g = t[t.sensor_id == sid]
        size = {k.replace("push ", ""): g[k].abs().mean() for k in pushes.columns if k.startswith("push ")}
        total = sum(size.values())
        row = {"sensor": name, "hours": len(g), "average PM2.5": round(g.pm.mean(), 1)}
        row.update({f"{k} ug/m3": round(v, 2) for k, v in size.items()})
        row.update({f"{k} %": round(100 * v / total) for k, v in size.items()})
        row["heaviest"] = max(size, key=size.get)
        rows.append(row)
    return pd.DataFrame(rows)


def ahead_rows(h: pd.DataFrame, pushes: pd.DataFrame) -> pd.DataFrame:
    h = h.join(pushes)
    out = []
    for sid, g in h.groupby("sensor_id"):
        g = g.set_index("hour").sort_index()
        full = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="1h"))
        tgt = full.shift(-AHEAD)
        prev = full.shift(1)
        d = pd.DataFrame({"sensor": sid, "local": full["local"], "pm_now": full["pm"], "pm_prev": prev["pm"],
                          "gap_now": full["pm"] - full["expected"], "pm_target": tgt["pm"], "local_target": tgt["local"]})
        for c in list(GROUPS):
            d[f"t {c}"] = tgt[f"push {c}"]
        d["t expected"] = tgt["expected"]
        for c in FACTORS:
            d[f"raw {c}"] = tgt[c]
        out.append(d.dropna())
    return pd.concat(out)


def score(y, p, label, sensor=None):
    hi = y >= HIGH
    return {"sensor": sensor or "ALL 5", "method": label, "hours": len(y), "hours >= 25": int(hi.sum()),
            "MAE ug/m3": round(float(np.abs(y - p).mean()), 2),
            "F1 (>= 25)": round(f1_score(hi, p >= HIGH), 2) if hi.any() else None}


def main():
    t0 = time.time()
    h = load()
    print(f"{len(h):,} sensor-hours; stage 1 ...", flush=True)
    pushes, m_all = stage1_features(h)
    prof = profile(h, pushes)
    test = h[h.local >= CUT]
    r2 = 1 - ((test.y - m_all.predict(test[X1])) ** 2).sum() / ((test.y - test.y.mean()) ** 2).sum()
    print(f"stage 1 explains {r2:.0%} of the ups and downs of log PM2.5 on the unseen weeks")
    print(prof.to_string(index=False))

    rows = ahead_rows(h, pushes)
    train, test = rows[rows.local_target < CUT], rows[rows.local_target >= CUT]
    two = ["sensor", "pm_now", "pm_prev", "gap_now"] + [f"t {c}" for c in GROUPS] + ["t expected"]
    direct = ["sensor", "pm_now", "pm_prev"] + [f"raw {c}" for c in FACTORS]
    preds = {"as now": test.pm_now.to_numpy()}
    for name, cols in (("direct", direct), ("two-stage", two)):
        m = HistGradientBoostingRegressor(**GB).fit(train[cols], np.log(train.pm_target.clip(lower=1)))
        preds[name] = np.exp(m.predict(test[cols]))
    scores = []
    for name, p in preds.items():
        scores.append(score(test.pm_target.to_numpy(), p, name))
        for sid, sname in SENSORS.items():
            k = (test.sensor == sid).to_numpy()
            scores.append(score(test.pm_target.to_numpy()[k], p[k], name, sname))
    sc = pd.DataFrame(scores)
    pd.set_option("display.width", 220)
    print("\n" + sc.pivot_table(index="sensor", columns="method", values=["MAE ug/m3", "F1 (>= 25)"], sort=False).to_string())
    print(sc.groupby("sensor", sort=False)["hours >= 25"].first().to_string())

    with pd.ExcelWriter(OUT / "two_stage_results.xlsx") as xw:
        prof.to_excel(xw, sheet_name="stage 1 profile", index=False)
        sc.to_excel(xw, sheet_name="stage 2 test", index=False)
        h.join(pushes)[["sensor_id", "local", "pm", "expected", "base"] + [f"push {g}" for g in GROUPS]].assign(
            local=lambda d: d.local.dt.tz_localize(None)).round(2).to_excel(xw, sheet_name="pushes every hour", index=False)
    print(f"\nwritten {OUT / 'two_stage_results.xlsx'}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
