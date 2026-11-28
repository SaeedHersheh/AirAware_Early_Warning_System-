"""One REAL moment, walked through the predictor step by step (for the docs).

Default: Beit Iba, 17 November 2026: at 19:00 the hour 18:00-18:59 is known.
Question: what will PM2.5 be at 21:00-21:59 (3 hours after that hour)?
The models learn ONCE on everything before 30 October (like the quarter test), so the
example moment was never seen while learning.

Prints every step: the formula, the correction, the analog's nearest past evenings,
the combined guess, and what really happened.
Run:  python checks/worked_example.py  [sensor_id "YYYY-MM-DD HH:00"]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.analog import AnalogModel, HOUR_WINDOW
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.warning_system import WarningSystem
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.services import storage

SENSOR = int(sys.argv[1]) if len(sys.argv) > 2 else 10         # default: Beit Iba
FROM = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-11-17 18:00", tz=config.TIMEZONE)  # newest known hour row
LEARN_UNTIL = pd.Timestamp("2026-10-30", tz=config.TIMEZONE)
AHEAD = 3

stations = storage.load_stations()
hourly = with_outside_data(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                         ALL_SENSORS, start=None), stations.set_index("sensor_id"))
known = hourly[hourly["local"] < pd.Timestamp("2026-11-27", tz=config.TIMEZONE)]
pushes = PatternFinder().fit(known[known["local"] < LEARN_UNTIL]).weigh(known)
table = predictor_table.build(known, pushes, stations, ahead=AHEAD)
learn = table[table["issued"] + pd.Timedelta(hours=AHEAD) < LEARN_UNTIL]
row = table[(table["sensor_id"] == SENSOR) & (table["issued"] == FROM)]
assert len(row) == 1, "the example moment is missing"

system = WarningSystem(physics=True, extra=["now_vs_day"]).fit(learn, config.PATTERN_SENSORS)
c, a = system.corrector, system.analog
r = row.iloc[0]
print("=== THE MOMENT ===")
show = ["pm_now", "pm_1h_ago", "pm_3h_ago", "avg_24h", "avg_3d", "change_1h", "now_vs_3d", "now_vs_day",
        "others_vs_usual", "card wind direction", "card wind speed", "card humidity", "card time of day",
        "mixing_later", "mixing_change", "calm_hours_6h", "temp_drop", "inversion", "upwind_dirty",
        "cams_change", "cams_dust", "humidity_later", "pm_later"]
for k in show:
    print(f"  {k:22s} {r[k]:.2f}")

print("\n=== STEP 1: THE FORMULA ===")
usual_now = c.usual.loc[(SENSOR, FROM.hour)]
usual_later = c.usual.loc[(SENSOR, int(r["target_hour"]))]
formula = r["pm_now"] * usual_later / usual_now
print(f"  usual at {FROM.hour}:00 = {usual_now:.1f}, usual at {int(r['target_hour'])}:00 = {usual_later:.1f}")
print(f"  formula = {r['pm_now']:.1f} x {usual_later:.1f}/{usual_now:.1f} = {formula:.1f}")

print("\n=== STEP 2: THE CORRECTION ===")
x = row.assign(formula=formula)[c.inputs]
learned = np.array([m.predict(x)[0] for m in c.models])
print(f"  each of the {len(learned)} bagged models says (log): {np.round(learned, 3)}  -> x{np.exp(learned.mean()):.2f}")
print(f"  hold_back = {c.hold_back}, smear = {c.smear:.3f}")
corr = np.exp(c.hold_back * learned.mean()) * c.smear
print(f"  correction = x{corr:.2f}  -> corrector guess = {formula * corr:.1f}")
# what-if: which inputs push the correction? switch each one to the learning median
base = learned.mean()
eff = {}
for k in c.inputs:
    if k in ("sensor_id", "formula"):
        continue
    x2 = x.copy()
    x2[k] = learn[k].median()
    eff[k] = base - np.mean([m.predict(x2)[0] for m in c.models])
print("  biggest pushes on the correction (vs an ordinary value of each input):")
for k, v in sorted(eff.items(), key=lambda kv: -abs(kv[1]))[:6]:
    print(f"    {k:22s} {100 * (np.exp(v) - 1):+.0f}%")

print("\n=== STEP 3: THE ANALOG MODEL ===")
pred = a.predict(row)
mem_rows = learn[learn["sensor_id"].isin(config.PATTERN_SENSORS) & (learn["sensor_id"] == SENSOR)]
mem = a.memory[SENSOR]
xq = a._scaled(a._features(row), SENSOR)
dist = np.sqrt(((xq[:, None, :] - mem["x"][None, :, :]) ** 2).sum(axis=2))[0]
gap = np.abs(FROM.hour - mem["hour"])
gap = np.minimum(gap, 24 - gap)
dist[gap > HOUR_WINDOW] = np.inf
near = np.argsort(dist)[:a.k]
w = 1 / (dist[near] + 0.5)
print(f"  card weights at this sensor: {np.round(a.weights[SENSOR], 2)}")
for i in near[:8]:
    m = mem_rows.iloc[i]
    print(f"  {m['issued']:%d %b %H:%M}  then {m['pm_now']:5.1f} -> 3 h later {m['pm_later']:5.1f}"
          f"  growth {100 * (np.exp(mem['growth'][i]) - 1):+5.0f}%  distance {dist[i]:.2f}")
g = mem["growth"][near]
print(f"  weighted typical growth: {100 * (np.exp((w * g).sum() / w.sum()) - 1):+.0f}%")
print(f"  analog guess = {r['pm_now']:.1f} x growth = {pred['expected'].iloc[0]:.1f};"
      f" chance of 35+ = {pred['chance'].iloc[0]:.2f} (its line {a.line})")
reached = (r["pm_now"] * np.exp(g) >= 35).sum()
print(f"  {reached} of the {a.k} similar evenings, applied to now, reach 35")

print("\n=== STEP 4: TOGETHER ===")
out = system.predict(row)
print(f"  corrector {out['corrector'].iloc[0]:.1f}, analog {out['analog'].iloc[0]:.1f}"
      f" -> sqrt(product) = {out['combined'].iloc[0]:.1f};  really {r['pm_later']:.1f}")
