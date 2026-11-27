"""Analog model — "what happened on the most similar past evenings at THIS sensor?" (27 Nov 2026)

A completely different way from the formula and the trees. No rules are learned at all.
The model is a MEMORY: every past moment of a sensor, with what happened 3 hours later.
To warn, it finds the past moments that looked most like now, and looks at what came next.
(In air-quality forecasting this is the "analog ensemble", e.g. Delle Monache et al. 2013;
Djalalova et al. 2015 used it for PM2.5.)

How "most like now" is measured — this is where the IDENTITY CARD comes in:
  * Only the same sensor's own past, and only moments within 1 hour of the same time of day
    (a 19:00 moment is compared with past 18:00-20:00 moments).
  * The coming hour's weather is compared THROUGH THE CARD: not "wind 160 vs 170 degrees",
    but "this wind pushes Hijjawi +23 % vs +21 %". Two evenings are similar when the
    weather pushes THIS sensor the same way. And each card factor counts as much as the
    card says it matters at this sensor (its weight): at Hijjawi wind speed counts a lot,
    at Ya'bad humidity does.
  * Also compared: the mixing height of the coming hour (how low the lid will be), whether
    PM2.5 is climbing now, whether it has been a dirty week, whether the other sensors are
    above their usual.

What it answers, from the K most similar past moments (closer ones count more):
  growth    how much PM2.5 grew in the next 3 hours on each of those evenings
  expected  PM2.5 now x their typical growth
  chance    the share of them where PM2.5 now x their growth reached 35 (orange)
  warn      chance >= a line chosen on the learning moments only (each learning moment is
            judged by analogs from OTHER days, so it cannot find itself)
  why       e.g. "on the 25 most similar evenings, PM2.5 grew 60 % and 18 of them reached 35"
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config

CARD = ["card time of day", "card wind direction", "card wind speed", "card humidity"]
OTHERS = ["mixing", "climbing", "dirty_week", "others"]          # made in _features()
K = 25                       # how many similar past moments to look at
HOUR_WINDOW = 1              # only past moments within +-1 hour of the same time of day
OTHER_WEIGHT = 0.5           # weight of each non-card feature (card features use the card's weights)


class AnalogModel:
    def __init__(self, k: int = K):
        self.k = k
        self.memory = {}         # sensor id -> its learning moments (features, hour, day, growth)
        self.weights = {}        # sensor id -> how much each feature counts at that sensor
        self.scale = None        # spread of the non-card features (to make them comparable)
        self.line = 0.5          # warn when the chance reaches this (chosen on learning moments)

    # ── features ─────────────────────────────────────────────────────────────
    def _features(self, table: pd.DataFrame) -> pd.DataFrame:
        """Card pushes stay in % (already 'how much this pushes PM2.5 here'); the others are
        put on a log scale (twice as low a lid = the same step at 50 m or at 400 m)."""
        f = table[CARD].copy()
        f["mixing"] = np.log(table["mixing_later"].clip(lower=10))
        f["climbing"] = np.log(table["change_1h"].clip(0.2, 5))
        f["dirty_week"] = np.log(table["now_vs_3d"].clip(0.2, 5))
        f["others"] = np.log(table["others_vs_usual"].clip(0.2, 5))
        return f

    def _scaled(self, features: pd.DataFrame, sensor_id) -> np.ndarray:
        """Each feature divided by its spread, times how much it counts at this sensor."""
        z = features.copy()
        z[OTHERS] = z[OTHERS] / self.scale
        z[CARD] = z[CARD] / 10.0                    # 10 % push = one step
        return z.to_numpy() * self.weights[sensor_id]

    # ── learning = remembering ───────────────────────────────────────────────
    def fit(self, table: pd.DataFrame) -> "AnalogModel":
        features = self._features(table)
        self.scale = features[OTHERS].std().replace(0, 1).to_numpy()
        for sensor_id, rows in table.groupby("sensor_id"):
            # The card's weights: how much each card factor moves PM2.5 at this sensor
            # (the average size of its push), relative to the biggest one.
            card_size = rows[CARD].abs().mean().to_numpy()
            card_w = card_size / max(card_size.max(), 1e-9)
            self.weights[sensor_id] = np.concatenate([card_w, np.full(len(OTHERS), OTHER_WEIGHT)])
            self.memory[sensor_id] = {
                "x": self._scaled(features.loc[rows.index], sensor_id),
                "hour": rows["issued"].dt.hour.to_numpy(),
                "day": rows["issued"].dt.date.to_numpy(),
                "growth": np.log(rows["pm_later"].clip(lower=1).to_numpy() / rows["pm_now"].clip(lower=1).to_numpy()),
            }

        # Choose the warning line on the learning moments, each judged by OTHER days only.
        learned = self._answer(table, same_table=True)
        lines = np.arange(0.1, 0.95, 0.05)
        f1 = [f1_score(table["orange"], learned["chance"] >= line) for line in lines]
        self.line = round(float(lines[int(np.argmax(f1))]), 2)
        self.learning_f1 = round(max(f1), 3)
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        out = self._answer(table, same_table=False)
        out["warn"] = out["chance"] >= self.line
        return out

    # ── the search ───────────────────────────────────────────────────────────
    def _answer(self, table: pd.DataFrame, same_table: bool) -> pd.DataFrame:
        features = self._features(table)
        out = pd.DataFrame(index=table.index, columns=["chance", "expected", "growth_pct", "analogs"], dtype=float)
        for sensor_id, rows in table.groupby("sensor_id"):
            if sensor_id not in self.memory:
                continue
            mem = self.memory[sensor_id]
            x = self._scaled(features.loc[rows.index], sensor_id)
            hours = rows["issued"].dt.hour.to_numpy()
            days = rows["issued"].dt.date.to_numpy()
            pm_now = rows["pm_now"].clip(lower=1).to_numpy()

            # distance from every moment to every remembered moment (in chunks, to save memory)
            dist = np.vstack([np.sqrt(((x[i:i + 200, None, :] - mem["x"][None, :, :]) ** 2).sum(axis=2))
                              for i in range(0, len(x), 200)])
            hour_gap = np.abs(hours[:, None] - mem["hour"][None, :])
            hour_gap = np.minimum(hour_gap, 24 - hour_gap)
            dist[hour_gap > HOUR_WINDOW] = np.inf                       # other times of day: never
            if same_table:
                dist[days[:, None] == mem["day"][None, :]] = np.inf     # never itself or its own day

            k = min(self.k, dist.shape[1])
            nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
            d = np.take_along_axis(dist, nearest, axis=1)
            growth = mem["growth"][nearest]
            ok = np.isfinite(d)
            w = np.where(ok, 1.0 / (d + 0.5), 0.0)                     # closer counts more
            w_sum = np.maximum(w.sum(axis=1), 1e-9)
            reached = pm_now[:, None] * np.exp(growth) >= config.ORANGE_LINE
            mean_growth = (w * np.where(ok, growth, 0)).sum(axis=1) / w_sum

            out.loc[rows.index, "chance"] = (w * reached).sum(axis=1) / w_sum
            out.loc[rows.index, "growth_pct"] = 100 * (np.exp(mean_growth) - 1)
            out.loc[rows.index, "expected"] = pm_now * np.exp(mean_growth)
            out.loc[rows.index, "analogs"] = ok.sum(axis=1)
        return out.fillna({"chance": 0.0})
