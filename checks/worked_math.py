"""Every number behind one 3-hours-ahead guess — the full math, for the docs (27 Nov 2026).

For each example moment it writes out:
  1. the formula        F = PM_now x U(target hour) / U(this hour)
  2. the predictor      C = F x exp(h x c) x s
        c = the average answer of the 5 bagged correction models (log scale)
        c is split fairly (Shapley values over 6 input groups, background = this sensor's
        ordinary values at this time of day on the learning days):
            c = c0 + phi_formula + phi_card + phi_trend + phi_others + phi_lid + phi_cams
        h = how much of the correction is trusted, s = the bias fix (both chosen on learning days)
  3. the analog         A = PM_now x exp(g)
        each past moment i: distance d_i = sqrt( sum_j (w_j x (q_j - m_ij))^2 )
                            weight   v_i = 1 / (d_i + 0.5)
                            growth   g_i = ln(PM 3 h later / PM then)
        g = sum(v_i x g_i) / sum(v_i)   over the 25 closest
  4. together           E = sqrt(C x A)

Models learn once on days before 30 October (the same as quarter-test).
Run:  python checks/worked_math.py      -> results/worked_math.json
"""
import json
import sys
from itertools import combinations
from math import factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.analog import CARD, HOUR_WINDOW, OTHERS
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.warning_system import WarningSystem
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.services import storage

CUT = pd.Timestamp("2026-10-30", tz=config.TIMEZONE)
AHEAD = 3
EXAMPLES = [(10, "2026-11-17 18:00"), (5, "2026-11-14 17:00"), (5, "2026-11-19 05:00")]   # newest known hour rows
GROUPS = {
    "formula level": ["formula"],
    "card": ["card wind direction", "card wind speed", "card humidity"],
    "PM trend": ["change_1h", "now_vs_3d", "now_vs_day"],
    "other sensors": ["others_vs_usual", "upwind_dirty"],
    "night lid": ["mixing_later", "mixing_change", "calm_hours_6h", "ventilation", "temp_drop", "inversion"],
    "CAMS": ["cams_change", "cams_dust"],
}


def main() -> None:
    stations = storage.load_stations()
    names = stations.set_index("sensor_id")["name"]
    hourly = with_outside_data(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                             ALL_SENSORS, start=None), stations.set_index("sensor_id"))
    hourly = hourly[hourly["local"] < pd.Timestamp("2026-11-27", tz=config.TIMEZONE)]
    pushes = PatternFinder().fit(hourly[hourly["local"] < CUT]).weigh(hourly)
    table = predictor_table.build(hourly, pushes, stations, ahead=AHEAD)
    learn = table[table["issued"] + pd.Timedelta(hours=AHEAD) < CUT]
    system = WarningSystem(physics=True, extra=["now_vs_day"]).fit(learn, config.PATTERN_SENSORS)
    c, a = system.corrector, system.analog
    out = []
    for sensor_id, when in EXAMPLES:
        row = table[(table["sensor_id"] == sensor_id) & (table["issued"] == pd.Timestamp(when, tz=config.TIMEZONE))]
        r = row.iloc[0]
        ex = {"sensor": names[sensor_id], "row": when, "made_at": f"{pd.Timestamp(when) + pd.Timedelta(hours=1):%d %b %H:%M}",
              "target": int(r["target_hour"]), "pm_now": r["pm_now"], "real": r["pm_later"],
              "pm_1h_ago": r["pm_1h_ago"], "pm_3h_ago": r["pm_3h_ago"]}

        # 1. formula
        hour_now = pd.Timestamp(when).hour
        u_now, u_later = float(c.usual.loc[(sensor_id, hour_now)]), float(c.usual.loc[(sensor_id, ex["target"])])
        formula = r["pm_now"] * u_later / u_now
        ex.update(u_now=u_now, u_later=u_later, formula=formula)

        # 2. predictor: bags, then a fair split of the average bag answer over the input groups
        x = row.assign(formula=formula)[c.inputs]
        bags = [float(m.predict(x)[0]) for m in c.models]
        cbar = float(np.mean(bags))
        med = learn.assign(formula=c.formula(learn), h=learn["issued"].dt.hour)
        ordinary = med[(med["sensor_id"] == sensor_id) & (med["h"] == hour_now)][c.inputs].median(numeric_only=True)

        def value(on):
            z = x.copy()
            for g, cols in GROUPS.items():
                if g not in on:
                    for col in cols:
                        if col in z:
                            z[col] = ordinary[col]
            return float(np.mean([m.predict(z)[0] for m in c.models]))
        names_g = list(GROUPS)
        v = {frozenset(s): value(s) for k in range(len(names_g) + 1) for s in combinations(names_g, k)}
        n = len(names_g)
        phi = {}
        for g in names_g:
            rest = [o for o in names_g if o != g]
            phi[g] = sum(factorial(k) * factorial(n - k - 1) / factorial(n) * (v[frozenset(s) | {g}] - v[frozenset(s)])
                         for k in range(n) for s in combinations(rest, k))
        ex.update(bags=bags, cbar=cbar, c0=v[frozenset()], phi=phi, hold=c.hold_back, smear=c.smear,
                  ordinary={col: float(ordinary[col]) for g in GROUPS.values() for col in g if col in ordinary},
                  inputs={col: float(r[col]) if col != "formula" else formula for g in GROUPS.values() for col in g},
                  corrector=formula * np.exp(c.hold_back * cbar) * c.smear)

        # 3. analog
        feats = a._features(row)
        q = a._scaled(feats, sensor_id)[0]
        mem = a.memory[sensor_id]
        mem_rows = learn[learn["sensor_id"] == sensor_id]
        d = np.sqrt(((q[None, :] - mem["x"]) ** 2).sum(axis=1))
        gap = np.abs(hour_now - mem["hour"])
        d[np.minimum(gap, 24 - gap) > HOUR_WINDOW] = np.inf
        near = np.argsort(d)[:a.k]
        w = 1 / (d[near] + 0.5)
        g = mem["growth"][near]
        gbar = float((w * g).sum() / w.sum())
        first = near[0]
        raw_first = a._features(mem_rows.iloc[[first]]).iloc[0]
        ex.update(analog_weights=dict(zip(CARD + OTHERS, map(float, a.weights[sensor_id]))),
                  analog_scale=dict(zip(OTHERS, map(float, a.scale))),
                  query_raw={k: float(feats.iloc[0][k]) for k in CARD + OTHERS},
                  first_raw={k: float(raw_first[k]) for k in CARD + OTHERS},
                  first_terms=list(map(float, (q - mem["x"][first]) ** 2)),
                  neighbours=[{"when": f"{mem_rows.iloc[i]['issued']:%d %b %H:%M}", "then": float(mem_rows.iloc[i]['pm_now']),
                               "later": float(mem_rows.iloc[i]['pm_later']), "g": float(mem["growth"][i]), "d": float(d[i]),
                               "v": float(1 / (d[i] + 0.5))} for i in near],
                  sum_v=float(w.sum()), sum_vg=float((w * g).sum()), gbar=gbar,
                  analog=float(r["pm_now"] * np.exp(gbar)),
                  reach=int((r["pm_now"] * np.exp(g) >= 35).sum()))
        ex["final"] = float(np.sqrt(ex["corrector"] * ex["analog"]))
        ex["check"] = float(system.predict(row)["combined"].iloc[0])
        out.append(ex)
        print(f"{ex['sensor']} {when}: formula {formula:.1f} corrector {ex['corrector']:.1f} analog {ex['analog']:.1f} "
              f"final {ex['final']:.1f} (system {ex['check']:.1f}) real {ex['real']:.1f}", flush=True)
    (config.RESULTS_DIR / "worked_math.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
