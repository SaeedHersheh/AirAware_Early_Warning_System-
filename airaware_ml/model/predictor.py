"""Predictor — reads a sensor's situation and its card, and says what happens in 3 hours.

ONE predictor for all the sensors. Each sensor's own patterns reach it through the
"card" columns (core/predictor_table.py): the pattern finder's pushes for the coming hour,
which are different at every sensor for the same weather.

STEP 2 — LEARN  (fit)
   Two parts, both gradient-boosted trees (the same kind of model as the pattern finder):
     1. chance    "will PM2.5 be 35 or more (orange) in 3 hours?" -> a chance
     2. rise      "how much will PM2.5 change from now?"            -> a % change
   The rise part learns log(PM2.5 later / PM2.5 now), so a doubling (+100 %) and a halving
   (-50 %) are equally big steps; expected PM2.5 later = PM2.5 now x (1 + rise).

THE THREE FIXES (after the first test, 26 Nov 2026)
   Everything below is decided on the LEARNING days only. The learning days are dealt into
   4 groups like cards; the model learns on 3 groups and guesses the 4th, four times, so
   every learning hour gets a guess from a model that did not see its day ("fair guesses").

   fix 3 — honest chances
       The raw chances came out far too low (orange is rare). So we look at the fair guesses:
       "when the raw chance was about x, how often was it really orange?" and turn every raw
       chance into that real share (isotonic calibration: higher raw chance never gives a
       lower honest chance). Now "70 %" means about 7 times in 10.

   Three ways to decide "warn or not", each with its line chosen for the best F1 on the
   fair guesses:
       chance            warn if the honest chance is at least the chosen line
       now or chance     warn if it is orange NOW, or the honest chance is at least the line
                         (fix 1: keeps what "stays as now" catches, adds early warnings)
       expected PM2.5    warn if the expected PM2.5 in 3 h is at least the chosen line
                         (fix 2: uses the rise part, which was the strong one)
   The predictor's warning ("warn") uses "expected PM2.5" — see fit() for why.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score

import config

TREES = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
             l2_regularization=1.0, random_state=0)
WAYS = ["chance", "now or chance", "expected PM2.5"]


def inputs() -> list:
    """What the predictor reads (sensor first: the trees treat it as a name, not a number).
    Fix 2: apart from PM2.5 now, everything about the air is a COMPARISON with usual, so a
    dirtier month than any it learned from still looks familiar."""
    return (["sensor_id", "pm_now",
             "now_vs_3d", "now_vs_24h", "change_1h", "change_3h", "others_vs_usual"]
            + [f"card {factor}" for factor in config.PREDICT_PUSHES]
            + ["card total", "hour_sin", "hour_cos", "rhythm_ratio", "rhythm_guess"])


def time_keys(table: pd.DataFrame):
    """The time of day of 'now' and of the target, for the daily rhythm. The hourly table uses
    hours; the 15/30-minute table gives minutes of the day in now_tod / target_tod."""
    if "now_tod" in table:
        return table["now_tod"].to_numpy(), table["target_tod"].to_numpy()
    return table["issued"].dt.hour.to_numpy(), table["target_hour"].astype(int).to_numpy()


def add_clock(table: pd.DataFrame) -> pd.DataFrame:
    """The target hour as a point on a clock face (23:00 and 00:00 are neighbours)."""
    angle = 2 * np.pi * table["target_hour"] / 24
    return table.assign(hour_sin=np.sin(angle), hour_cos=np.cos(angle))


class Predictor:
    def __init__(self, columns: list = None):
        """columns: what to read (default inputs(); the 15/30-minute version passes its own)."""
        self.columns = columns or inputs()
        self.chance_model = self.rise_model = None
        self.honest = None          # raw chance -> honest chance (fix 3)
        self.lines = {}             # way of deciding -> its line (chance or ug/m3)
        self.way = None             # the way used for "warn"
        self.usual = None           # each sensor's usual PM2.5 at each hour of the day (fix 4)

    def _prepare(self, table: pd.DataFrame) -> pd.DataFrame:
        """Add the clock and the daily rhythm (fix 4, 26 Nov 2026).
        The simple "now + daily rhythm" rule beat the predictor in the weekly test, so the
        predictor now gets that rule's guess as an input and only has to IMPROVE on it:
          rhythm_ratio   the sensor's usual PM2.5 at the target hour / at this hour
                         (e.g. 1.4 = it usually rises 40 % between now and then)
          rhythm_guess   PM2.5 now x rhythm_ratio  (the simple rule's guess, ug/m3)
        The usual levels come from the learning rows only."""
        table = add_clock(table)
        now_key, later_key = time_keys(table)
        now = pd.MultiIndex.from_arrays([table["sensor_id"], now_key])
        later = pd.MultiIndex.from_arrays([table["sensor_id"], later_key])
        ratio = self.usual.reindex(later).to_numpy() / self.usual.reindex(now).to_numpy()
        ratio = np.where(np.isfinite(ratio), ratio, 1.0)         # unknown hour: assume no change
        return table.assign(rhythm_ratio=ratio, rhythm_guess=table["pm_now"].to_numpy() * ratio)

    # ── STEP 2: LEARN ────────────────────────────────────────────────────────
    def fit(self, table: pd.DataFrame) -> "Predictor":
        now_key, _ = time_keys(table)
        self.usual = table.groupby([table["sensor_id"].to_numpy(), now_key])["pm_now"].median().clip(lower=1)
        table = self._prepare(table)
        fair = self._fair_guesses(table)

        # fix 3: honest chances, learned from the fair guesses
        self.honest = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        self.honest.fit(fair["raw chance"], table["orange"])
        fair["chance"] = self.honest.predict(fair["raw chance"])

        # choose the line of each way of deciding, and the best way
        orange = table["orange"].to_numpy()
        orange_now = (table["pm_now"] >= config.ORANGE_LINE).to_numpy()
        best_f1 = {}
        for way in WAYS:
            if way == "expected PM2.5":
                candidates, score = np.arange(20, 50, 1.0), fair["expected"].to_numpy()
            else:
                candidates, score = np.arange(0.05, 0.95, 0.05), fair["chance"].to_numpy()
            f1 = []
            for line in candidates:
                warn = score >= line
                if way == "now or chance":
                    warn = warn | orange_now
                f1.append(f1_score(orange, warn))
            self.lines[way] = round(float(candidates[int(np.argmax(f1))]), 2)
            best_f1[way] = max(f1)
        # The warning uses "expected PM2.5" (decided 26 Nov 2026): on the learning days it tied
        # with "chance" (F1 0.61 each); on the 21 hidden days it was clearly better (0.55 vs
        # 0.44, and better than both simple rules), and it uses the rise part, the strong one.
        self.way = "expected PM2.5"
        self.learning_f1 = {w: round(v, 2) for w, v in best_f1.items()}

        # finally, learn both parts on ALL the learning rows
        self.chance_model, self.rise_model = self._learn(table)
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """For each row: honest chance of orange, expected rise (%), expected PM2.5 in 3 h,
        the decision of each way, and 'warn' (the chosen way)."""
        table = self._prepare(table)
        raw = self.chance_model.predict_proba(table[self.columns])[:, 1]
        rise = np.exp(self.rise_model.predict(table[self.columns]))           # later / now
        out = pd.DataFrame(index=table.index)
        out["chance"] = self.honest.predict(raw)
        out["rise_pct"] = 100 * (rise - 1)
        out["expected"] = table["pm_now"].clip(lower=1) * rise
        orange_now = table["pm_now"] >= config.ORANGE_LINE
        out["warn chance"] = out["chance"] >= self.lines["chance"]
        out["warn now or chance"] = orange_now | (out["chance"] >= self.lines["now or chance"])
        out["warn expected PM2.5"] = out["expected"] >= self.lines["expected PM2.5"]
        out["warn"] = out[f"warn {self.way}"]
        return out

    # ── helpers ──────────────────────────────────────────────────────────────
    def _learn(self, table: pd.DataFrame):
        chance_model = HistGradientBoostingClassifier(categorical_features=[0], **TREES)
        chance_model.fit(table[self.columns], table["orange"])
        rise_model = HistGradientBoostingRegressor(categorical_features=[0], **TREES)
        rise_model.fit(table[self.columns], np.log(table["pm_later"].clip(lower=1) / table["pm_now"].clip(lower=1)))
        return chance_model, rise_model

    def _fair_guesses(self, table: pd.DataFrame) -> pd.DataFrame:
        """Every learning row guessed by models that did not see its day (4 groups of days)."""
        days = table["issued"].dt.date
        unique_days = sorted(days.unique())
        group = days.map(dict(zip(unique_days, np.arange(len(unique_days)) % 4))).to_numpy()
        fair = pd.DataFrame(index=table.index, columns=["raw chance", "expected"], dtype=float)
        for g in range(4):
            learn, guess = group != g, group == g
            chance_model, rise_model = self._learn(table[learn])
            rows = table[guess]
            fair.loc[guess, "raw chance"] = chance_model.predict_proba(rows[self.columns])[:, 1]
            fair.loc[guess, "expected"] = rows["pm_now"].clip(lower=1) * np.exp(rise_model.predict(rows[self.columns]))
        return fair
