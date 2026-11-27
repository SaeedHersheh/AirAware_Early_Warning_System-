"""PatternFinder — learns how PM2.5 depends on the conditions, then weighs each factor.

ONE model for all the chosen sensors. The sensor is an input, so the model can learn
what is the same everywhere (e.g. nights are dirtier) and what is special to one place
(e.g. south-east wind, but only at Hijjawi).

STEP 2 — LEARN  (fit, expect)
   Gradient-boosted trees: 300 small decision trees, each one fixing part of the mistakes
   the trees before it left. Input: the sensor + the six factors of an hour
   (core/factors.py). Output: the PM2.5 of that same hour.
   No PM2.5 from earlier hours goes in: the model may ONLY explain PM2.5 by the factors.
   It learns log(PM2.5), i.e. it thinks in "times" (x1.4 = 40 % higher), so a rise means
   the same on a clean and on a dirty sensor. Answers are turned back into ug/m3.

STEP 3 — WEIGH  (weigh)
   For every hour:   ordinary level + one PUSH per factor = the model's answer
   A push says how much that factor moved the answer up (+) or down (-), in ug/m3 and in
   % of the ordinary level. The pushes are Shapley values (Shapley 1953; "SHAP",
   Lundberg & Lee 2017) — the fair split from the "two people pushing a car" example:

     * "Switching a factor OFF" = giving the model ordinary values for it instead of the
       hour's own: the hour is asked 40 times, each time with that factor taken from one
       of the sensor's 40 ordinary hours (picked once, at fit time), and the 40 answers
       are averaged.
     * Switching factors on one at a time gives credit that depends on the ORDER
       (whoever comes second gets the jump when two factors only work together).
       So a factor's push is its AVERAGE extra over EVERY possible order.
     * 6 factors have 720 orders, but only 64 on/off combinations. The model is asked
       once per combination; every order is just a path through those 64 answers.
     * Check: the pushes always add up exactly to (answer - ordinary).
"""
from math import factorial

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import config
from airaware_ml.core.factors import FACTOR_COLUMNS, FACTORS

INPUTS = ["sensor_id"] + FACTOR_COLUMNS      # sensor first: the trees treat it as a name, not a number
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


class PatternFinder:
    def __init__(self, settings: dict = None, leave_out: str = None):
        """leave_out: the name of one factor to learn WITHOUT (used by the drop-one-factor
        test in step 5). A finder with a factor left out can learn and guess, but not weigh."""
        self.settings = settings or config.PATTERN_MODEL
        self.leave_out = leave_out
        self.model = None
        self.ordinary_hours = {}    # sensor id -> its 40 ordinary hours (the six factors only)

    @property
    def inputs(self) -> list:
        """The columns the model learns from: the sensor + every factor except the left-out one."""
        skip = FACTORS.get(getattr(self, "leave_out", None), [])
        return [column for column in INPUTS if column not in skip]

    # ── STEP 2: LEARN ────────────────────────────────────────────────────────
    def fit(self, table: pd.DataFrame) -> "PatternFinder":
        self.model = HistGradientBoostingRegressor(categorical_features=[0], **self.settings)
        self.model.fit(table[self.inputs], np.log(table["pm"].clip(lower=1)))

        # Pick each sensor's 40 ordinary hours now, so every weighing uses the same ones.
        for sensor_id, hours in table.groupby("sensor_id"):
            picked = hours.sample(min(config.PATTERN_REFERENCE_HOURS, len(hours)), random_state=0)
            self.ordinary_hours[sensor_id] = picked[FACTOR_COLUMNS].to_numpy()
        return self

    def expect(self, table: pd.DataFrame) -> np.ndarray:
        """The PM2.5 (ug/m3) the model expects for each hour, from the factors alone."""
        return np.exp(self.model.predict(table[self.inputs]))

    # ── STEP 3: WEIGH ────────────────────────────────────────────────────────
    def weigh(self, hours: pd.DataFrame) -> pd.DataFrame:
        """One row per hour with:
             ordinary         the sensor's ordinary level (every factor switched off), ug/m3
             push <factor>    that factor's push, ug/m3        (6 columns)
             push% <factor>   the same push as % of ordinary   (6 columns)
             expected         the model's answer = ordinary + all pushes"""
        if getattr(self, "leave_out", None):
            raise ValueError("a finder with a factor left out cannot weigh all six factors")
        parts = []
        for sensor_id, rows in hours.groupby("sensor_id"):
            parts.append(self._weigh_one_sensor(sensor_id, rows))
        return pd.concat(parts).loc[hours.index]

    def _weigh_one_sensor(self, sensor_id: int, rows: pd.DataFrame) -> pd.DataFrame:
        names = list(FACTORS)                         # the 6 factors, in a fixed order
        n = len(names)

        # (a) Ask the model about every on/off combination.
        #     A combination is a number 0..63; its 6 bits say which factors are ON
        #     (bit 0 = time of day, bit 1 = season, ...). 0 = all off, 63 = all on.
        answer = {}
        for combination in range(2 ** n):
            on = [names[k] for k in range(n) if combination >> k & 1]
            answer[combination] = self._answer_with(sensor_id, rows, on)

        # (b) A factor's push = its extra when it is switched on, averaged over every order.
        #     The share of orders in which exactly the factors in `combination` come
        #     before it is  before! x after! / n!  (before = how many are already on).
        out = pd.DataFrame(index=rows.index)
        out["ordinary"] = answer[0]
        for k, name in enumerate(names):
            push = np.zeros(len(rows))
            for combination in range(2 ** n):
                if combination >> k & 1:
                    continue                                    # this factor must still be off
                before = bin(combination).count("1")
                share_of_orders = factorial(before) * factorial(n - before - 1) / factorial(n)
                extra = answer[combination | 1 << k] - answer[combination]
                push += share_of_orders * extra
            out[f"push {name}"] = push
        for name in names:
            out[f"push% {name}"] = 100 * out[f"push {name}"] / out["ordinary"]
        out["expected"] = answer[2 ** n - 1]                    # everything on = the model's answer
        return out

    def _answer_with(self, sensor_id: int, rows: pd.DataFrame, on: list) -> np.ndarray:
        """The model's answer for every hour when only the factors in `on` keep the hour's
        own values and the others are ordinary (averaged over the 40 ordinary hours)."""
        ordinary = self.ordinary_hours[sensor_id]               # 40 rows x factor columns
        own = rows[FACTOR_COLUMNS].to_numpy()                   # the hours being weighed

        # Pair every hour with every ordinary hour: 40 copies of each hour ...
        mixed = np.repeat(own, len(ordinary), axis=0)
        # ... and overwrite the switched-off factors with the ordinary values.
        ordinary_copies = np.tile(ordinary, (len(own), 1))
        for name in FACTORS:
            if name not in on:
                for column in FACTORS[name]:
                    c = FACTOR_COLUMNS.index(column)
                    mixed[:, c] = ordinary_copies[:, c]

        frame = pd.DataFrame(mixed, columns=FACTOR_COLUMNS)
        frame.insert(0, "sensor_id", sensor_id)
        answers = np.exp(self.model.predict(frame[INPUTS]))
        return answers.reshape(len(own), len(ordinary)).mean(axis=1)   # average of the 40


# ── Summaries of the pushes ──────────────────────────────────────────────────
def profile(table: pd.DataFrame, pushes: pd.DataFrame) -> pd.DataFrame:
    """Per sensor, for all hours / day / night, each factor's WEIGHT:
         <factor> ug/m3    average size of its push (up or down both count)
         <factor> %        the same as % of the ordinary level
         <factor> share    its part of all the pushing together, in %"""
    t = table.join(pushes)
    rows = []
    for sensor_id, g in t.groupby("sensor_id"):
        for part in ("all", "day", "night"):
            x = g if part == "all" else g[g["part"] == part]
            size = {name: x[f"push {name}"].abs().mean() for name in FACTORS}
            total = sum(size.values())
            row = {"sensor_id": sensor_id, "hours": part, "n": len(x),
                   "average PM2.5": round(x["pm"].mean(), 1), "ordinary": round(x["ordinary"].mean(), 1)}
            for name in FACTORS:
                row[f"{name} ug/m3"] = round(size[name], 2)
                row[f"{name} %"] = round(x[f"push% {name}"].abs().mean(), 1)
                row[f"{name} share"] = round(100 * size[name] / total)
            row["heaviest"] = max(size, key=size.get)
            rows.append(row)
    return pd.DataFrame(rows)


def shapes(table: pd.DataFrame, pushes: pd.DataFrame) -> pd.DataFrame:
    """The SHAPE of each pattern: a factor's average push (ug/m3 and %) for each value range,
    e.g. wind direction -> N, NNE, ... ; humidity -> 30-40 %, ... ; time of day -> 00:00, ..."""
    t = table.join(pushes)
    week_start = t["local"].dt.normalize() - pd.to_timedelta(t["local"].dt.weekday, unit="D")
    ranges = {   # factor -> (a sort number per hour, a function turning that number into a label)
        "time of day": (t["hour"], lambda p: f"{int(p):02d}:00"),
        "season": (week_start.dt.dayofyear,
                   lambda p: (pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(p) - 1)).strftime("week of %d %b")),
        "wind direction": (((t["wind_from"] + 11.25) % 360 // 22.5).astype(int), lambda p: COMPASS[int(p)]),
        "wind speed": (pd.cut(t["speed"], [0, 1, 2, 3, 5, 99], right=False, labels=False),
                       lambda p: ["0-1 m/s", "1-2 m/s", "2-3 m/s", "3-5 m/s", "5+ m/s"][int(p)]),
        "humidity": (pd.cut(t["humidity"], [0, 40, 50, 60, 70, 80, 90, 101], right=False, labels=False),
                     lambda p: ["<40 %", "40-50 %", "50-60 %", "60-70 %", "70-80 %", "80-90 %", "90+ %"][int(p)]),
        "temperature": (pd.cut(t["temperature"], [-50, 10, 15, 20, 25, 30, 99], right=False, labels=False),
                        lambda p: ["<10 C", "10-15 C", "15-20 C", "20-25 C", "25-30 C", "30+ C"][int(p)]),
    }
    out = []
    for name, (position, label) in ranges.items():
        g = t.assign(position=position).dropna(subset=["position"])
        part = (g.groupby(["sensor_id", "position"])
                 .agg(hours=(f"push {name}", "size"),
                      push=(f"push {name}", "mean"),
                      push_pct=(f"push% {name}", "mean"))
                 .reset_index())
        part.insert(1, "factor", name)
        part.insert(2, "range", part["position"].map(label))
        out.append(part.drop(columns="position"))
    result = pd.concat(out, ignore_index=True).round({"push": 2, "push_pct": 1})
    return result.rename(columns={"push": "average push ug/m3", "push_pct": "average push %"})
