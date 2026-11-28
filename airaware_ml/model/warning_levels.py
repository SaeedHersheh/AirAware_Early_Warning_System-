"""WarningLevels — softening the hard 35 line (27 Nov 2026).

Before: guess >= 35 -> warning, guess 34 -> nothing. One number, one hard line.
Now four fixes, all chosen on the 2 TUNING weeks before the test (never on the test):

  1. CHANCE instead of yes/no
       On the tuning weeks we know how far off each guess was (in "times": real / guess).
       So a guess can be turned into an honest chance: "a guess of 31, 4 hours ahead, came
       out 35+ in X % of cases". One error list per DISTANCE (1..6 hours ahead).
  2. A LINE PER DISTANCE comes with it: far-ahead guesses are less sure, their errors are
       wider, so the same guess of 31 gives a bigger chance at 6 hours than at 1 hour.
  3. TWO LEVELS
       watch   (yellow)  "may become unhealthy"  chance >= WATCH line
       warning (orange)  "likely unhealthy"      chance >= WARNING line
       Each line is chosen on the tuning weeks: warning = best F1 (misses and false alarms
       count the same); watch = best F2 (a miss counts twice as much — it is only a heads-up).
  4. CALM SWITCHING
       Inside a quarter a level goes UP at once. A warning that dips to "watch" comes down
       only after 2 answers in a row say lower (stops the on-off-on flip-flops); if the
       chance falls under the watch line it is all clear at once (no stale warnings).
  + RANGE for the message: "tonight about 38 (30-48)" — the 10 % and 90 % points of the
    tuning-week errors applied to the guess.

The chance for the QUARTER (= "will ANY hour left reach 35?") is the biggest of the hour
chances. Hours in one evening rise and fall together, so this is closer to the truth than
treating them as independent.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

import config

LINES = np.round(np.arange(0.05, 0.96, 0.05), 2)
LEVELS = {"none": 0, "watch": 1, "warning": 2}
CALM_STEPS = 2                       # a level comes down only after this many lower answers in a row


class WarningLevels:
    def __init__(self, early_right: float = None):
        """early_right: if given (e.g. 0.6), the warning line is the LOWEST chance at which early
        warnings (sent while the air is still clean) came true at least this often on the
        tuning weeks — "few false alarms, 6 in 10 right". Otherwise: the best-F1 line."""
        self.errors = {}             # hours ahead -> sorted log errors (log real / guess) from tuning weeks
        self.early_right = early_right
        self.watch_line = 0.3
        self.warning_line = 0.5

    # ── learning (tuning weeks only) ─────────────────────────────────────────
    def fit(self, tune_hours: pd.DataFrame, tune_updates: pd.DataFrame) -> "WarningLevels":
        """tune_hours/tune_updates: quarter_forecaster.updates() of the TUNING guesses."""
        for ahead, part in tune_hours.groupby("ahead"):
            self.errors[ahead] = np.sort(np.log(part["pm_later"].clip(lower=1) / part["guess"].clip(lower=1)).to_numpy())
        score = self.quarter_chance(tune_hours, tune_updates)
        dirty = tune_updates["dirty"].to_numpy(bool)
        f1 = {line: fbeta_score(dirty, score >= line, beta=1) for line in LINES}
        f2 = {line: fbeta_score(dirty, score >= line, beta=2) for line in LINES}
        self.warning_line = float(max(f1, key=f1.get))
        if self.early_right:
            clean = tune_updates["clean_now"].to_numpy(bool)
            for line in LINES:                                   # lowest line that is right often enough
                sent = (score >= line) & clean
                if sent.sum() >= 10 and dirty[sent].mean() >= self.early_right:
                    self.warning_line = float(line)
                    break
        self.watch_line = float(min(max(f2, key=f2.get), self.warning_line))
        self.tuning_scores = {"warning F1": round(f1[self.warning_line], 2), "watch F2": round(f2[self.watch_line], 2)}
        return self

    # ── chances ──────────────────────────────────────────────────────────────
    def hour_chance(self, hours: pd.DataFrame) -> np.ndarray:
        """Chance that each guessed hour really reaches 35: the share of tuning-week errors
        (same distance) that would lift this guess to 35 or more."""
        out = np.zeros(len(hours))
        for ahead, idx in hours.groupby("ahead").indices.items():
            e = self.errors[ahead]
            need = np.log(config.ORANGE_LINE / hours["guess"].to_numpy()[idx].clip(min=1))   # how many "times" up it must go
            out[idx] = 1 - np.searchsorted(e, need, side="left") / len(e)
        return out

    def quarter_chance(self, hours: pd.DataFrame, updates: pd.DataFrame) -> np.ndarray:
        """For each update: the biggest hour chance among the hours left in its quarter."""
        h = hours.assign(chance=self.hour_chance(hours))
        best = h.groupby(["sensor_id", "made_at", "quarter"])["chance"].max()
        return best.reindex(pd.MultiIndex.from_frame(updates[["sensor_id", "made_at", "quarter"]])).to_numpy()

    def peak_range(self, hours: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
        """'About 38 (30-48)': the highest guess left, and the 10 %-90 % range of the matching hour."""
        h = hours.copy()
        lo, hi = np.zeros(len(h)), np.zeros(len(h))
        for ahead, idx in h.groupby("ahead").indices.items():
            q10, q90 = np.quantile(self.errors[ahead], [0.1, 0.9])
            lo[idx] = h["guess"].to_numpy()[idx] * np.exp(q10)
            hi[idx] = h["guess"].to_numpy()[idx] * np.exp(q90)
        h["low"], h["high"] = lo, hi
        keys = ["sensor_id", "made_at", "quarter"]
        peak = h.loc[h.groupby(keys)["guess"].idxmax(), keys + ["guess", "low", "high"]]
        return updates[keys].merge(peak, on=keys, how="left")[["guess", "low", "high"]]

    # ── levels with calm switching ───────────────────────────────────────────
    def levels(self, hours: pd.DataFrame, updates: pd.DataFrame, calm: bool = True) -> pd.DataFrame:
        u = updates.copy()
        u["chance"] = self.quarter_chance(hours, updates)
        u["raw_level"] = np.where(u["chance"] >= self.warning_line, 2, np.where(u["chance"] >= self.watch_line, 1, 0))
        u = u.sort_values(["sensor_id", "quarter", "made_at"])
        level = u["raw_level"].to_numpy().copy()
        if calm:
            for idx in u.groupby(["sensor_id", "quarter"]).indices.values():
                current, lower_run = 0, 0
                for i in idx:                                    # positions, in time order
                    raw = level[i]
                    if raw >= current:                           # going up (or same): at once
                        current, lower_run = raw, 0
                    elif raw == 0:                               # chance under the watch line: all clear at once
                        current, lower_run = 0, 0
                    else:                                        # a dip to watch: only after CALM_STEPS lower answers
                        lower_run += 1
                        if lower_run >= CALM_STEPS:
                            current, lower_run = raw, 0
                    level[i] = current
        u["level_num"] = level
        u["level"] = u["level_num"].map({v: k for k, v in LEVELS.items()})
        return u.sort_index()
