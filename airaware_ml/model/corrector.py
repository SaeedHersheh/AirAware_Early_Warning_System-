"""Corrector — the formula guesses first, the model only corrects it (27 Nov 2026).

    final guess = formula's guess  x  the model's correction

FIX 1 — the formula guesses first
    formula    PM2.5 now x how this sensor usually changes between this hour and the
               target hour (its usual PM2.5 at the target hour / at this hour)
    correction what the model learned: when is the formula too low or too high?
               e.g. "calm air + south wind tonight -> the formula is ~25 % too low"
    The model is CAREFUL: a rule needs at least 100 hours behind it, and its corrections
    are held back toward "no change" (x 1.0). How much to hold back is chosen on the
    learning days only (fair guesses: each learning day guessed by a model that did not see it).
FIX 2 — always warn at 35 (the EPA line), never a line tuned on past weeks.
FIX 3 — fewer inputs, only things the formula does not already know (see INPUTS).
FIX 4 — every sensor teaches the correction; each keeps its own card and id.
EXTRA — dirty hours count more while learning (DIRTY_WEIGHT).

THREE MORE OPTIONS (tested 27 Nov 2026, each can be switched on):
  unbiased      The model learns in "times" (log scale). Turning a log answer back into
                ug/m3 gives the MIDDLE value, which is lower than the AVERAGE when the air
                can spike — so the guesses come out a bit too low and miss the 35 line.
                Fix (Duan's "smearing", 1983): multiply by the average of the learning
                errors in "times", measured on the fair guesses. Chosen on learning data only.
  near_line     Hours whose formula guess is near 35 count more while learning (they are
                the ones where getting the correction right flips the warning).
  bags          Learn several models, each on the learning days drawn again at random
                (with replacement, "bagging"), and average them. Averaging steadies a model
                that learned from few dirty nights.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score

import config

INPUTS = [
    "sensor_id",              # which sensor (a name, not a number)
    "formula",                # the formula's guess, ug/m3
    "card wind direction",    # the sensor's card for the target hour: wind direction push (%)
    "card wind speed",        #   wind speed push (%)
    "card humidity",          #   humidity push (%)
    "change_1h",              # PM2.5 now / 1 hour ago: is it climbing right now?
    "now_vs_3d",              # PM2.5 now / its 3-day average: is this a dirty week?
    "others_vs_usual",        # the other sensors vs their usual: is the whole area getting dirty?
]
PHYSICS = ["calm_hours_6h", "ventilation", "temp_drop", "inversion", "upwind_dirty"]
CAREFUL_TREES = dict(max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=100,
                     l2_regularization=5.0)
DIRTY_WEIGHT = 3.0            # a dirty (35+) hour counts like 3 clean ones while learning
NEAR_LINE_WEIGHT = 2.0        # extra weight for hours whose formula guess is near 35 (option)
HOLD_BACK = [0.0, 0.25, 0.5, 0.75, 1.0]   # how much of the learned correction to use (0 = formula only)


class Corrector:
    def __init__(self, unbiased: bool = False, near_line: bool = False, bags: int = 1, mixing: bool = False,
                 cams: bool = False, physics: bool = False, extra: list = None):
        """mixing: also read the mixing height of the target hour and whether it is dropping
        (how high the air can rise and spread; low = pollution trapped near the ground).
        cams: also read CAMS — is the whole area getting dirtier by then, and is desert dust coming.
        physics: also read the night-lid clues (calm hours, ventilation, temperature drop,
        inversion) and the upwind neighbours (core/predictor_table.py).
        extra: any other columns of the table to read (e.g. ["now_vs_day"])."""
        self.unbiased, self.near_line, self.bags = unbiased, near_line, bags
        self.inputs = (INPUTS + (["mixing_later", "mixing_change"] if mixing else [])
                       + (["cams_change", "cams_dust"] if cams else [])
                       + (PHYSICS if physics else []) + (extra or []))
        self.usual = None          # each sensor's usual PM2.5 at each hour of the day
        self.models = []
        self.hold_back = 1.0       # chosen on the learning days
        self.smear = 1.0           # the "unbiased" factor, chosen on the learning days

    # ── the formula ──────────────────────────────────────────────────────────
    def formula(self, table: pd.DataFrame) -> np.ndarray:
        """PM2.5 now x (usual PM2.5 at the target hour / usual PM2.5 at this hour)."""
        now = pd.MultiIndex.from_arrays([table["sensor_id"], table["issued"].dt.hour])
        later = pd.MultiIndex.from_arrays([table["sensor_id"], table["target_hour"].astype(int)])
        ratio = self.usual.reindex(later).to_numpy() / self.usual.reindex(now).to_numpy()
        ratio = np.where(np.isfinite(ratio), ratio, 1.0)        # unknown hour: assume no change
        return table["pm_now"].to_numpy() * ratio

    # ── learning ─────────────────────────────────────────────────────────────
    def fit(self, table: pd.DataFrame) -> "Corrector":
        self.usual = (table.groupby([table["sensor_id"], table["issued"].dt.hour])["pm_now"]
                      .median().clip(lower=1))
        table = table.assign(formula=self.formula(table))
        target = self._target(table)

        # Fair guesses of every learning row (from models that did not see its day), then
        # choose how much correction to trust and the unbiased factor — on learning data only.
        fair = self._fair_corrections(table)
        orange = table["orange"].to_numpy()
        best = (-1.0, 1.0, 1.0)
        self.learning_f1 = {}
        for h in HOLD_BACK:
            smear = float(np.mean(np.exp(target - h * fair))) if self.unbiased else 1.0
            guess = table["formula"].to_numpy() * np.exp(h * fair) * smear
            f1 = f1_score(orange, guess >= config.ORANGE_LINE)
            self.learning_f1[h] = round(f1, 3)
            if f1 > best[0]:
                best = (f1, h, smear)
        _, self.hold_back, self.smear = best

        self.models = self._learn(table)
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """For each row: the formula's guess, the correction, the final guess, and warn (35+)."""
        table = table.assign(formula=self.formula(table))
        learned = np.mean([m.predict(table[self.inputs]) for m in self.models], axis=0)
        correction = np.exp(self.hold_back * learned) * self.smear
        out = pd.DataFrame(index=table.index)
        out["formula"] = table["formula"].to_numpy()
        out["correction"] = correction
        out["expected"] = out["formula"] * correction
        out["warn"] = out["expected"] >= config.ORANGE_LINE                 # fix 2: always 35
        out["warn formula"] = out["formula"] >= config.ORANGE_LINE         # the formula alone
        return out

    # ── helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _target(table: pd.DataFrame) -> np.ndarray:
        """What the correction has to learn: log(what really happened / the formula's guess)."""
        return np.log(table["pm_later"].clip(lower=1) / table["formula"].clip(lower=1)).to_numpy()

    def _weights(self, table: pd.DataFrame) -> np.ndarray:
        weight = np.where(table["orange"], DIRTY_WEIGHT, 1.0)
        if self.near_line:          # formula guess within about 10 of the 35 line counts more
            closeness = np.exp(-((table["formula"].to_numpy() - config.ORANGE_LINE) / 10.0) ** 2)
            weight = weight + NEAR_LINE_WEIGHT * closeness
        return weight

    def _learn(self, table: pd.DataFrame) -> list:
        """Learn the correction once, or several times on resampled days (bags) to average."""
        target, weight = self._target(table), self._weights(table)
        if self.bags == 1:
            model = HistGradientBoostingRegressor(categorical_features=[0], random_state=0, **CAREFUL_TREES)
            return [model.fit(table[self.inputs], target, sample_weight=weight)]
        days = table["issued"].dt.date.to_numpy()
        unique_days = np.unique(days)
        rows_of = {d: np.flatnonzero(days == d) for d in unique_days}
        rng = np.random.default_rng(0)
        models = []
        for b in range(self.bags):
            pick = rng.choice(unique_days, len(unique_days), replace=True)     # whole days, with replacement
            rows = np.concatenate([rows_of[d] for d in pick])
            model = HistGradientBoostingRegressor(categorical_features=[0], random_state=b, **CAREFUL_TREES)
            models.append(model.fit(table.iloc[rows][self.inputs], target[rows], sample_weight=weight[rows]))
        return models

    def _fair_corrections(self, table: pd.DataFrame) -> np.ndarray:
        """Each learning row's correction, from models that did not see its day (4 groups of days)."""
        days = table["issued"].dt.date
        unique_days = sorted(days.unique())
        group = days.map(dict(zip(unique_days, np.arange(len(unique_days)) % 4))).to_numpy()
        fair = np.zeros(len(table))
        for g in range(4):
            learn, guess = group != g, group == g
            models = self._learn(table[learn])
            fair[guess] = np.mean([m.predict(table.loc[guess, self.inputs]) for m in models], axis=0)
        return fair
