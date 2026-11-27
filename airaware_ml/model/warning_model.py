"""WarningModel — says, H hours ahead, how likely Hijjawi is to be raised or high.

Two random forests (many decision trees that vote):
  - one answers "will it be HIGH?"            -> chance_high
  - one answers "will it be RAISED or HIGH?"  -> chance_raised_or_high

Turning chances into a warning needs two cut-offs:
  red    if chance_high            >= red_cutoff
  yellow if chance_raised_or_high  >= yellow_cutoff
  green  otherwise

The cut-offs are learned from the training data only, using out-of-fold
predictions in time order (train on the past, predict the next block), so the
model never chooses a cut-off on hours it was trained on.

`features` says which inputs to use: the Hijjawi model uses features.FEATURES,
the network model (one model for every sensor) uses network.NETWORK_FEATURES.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit

import config
from airaware_ml.core.features import FEATURES
from airaware_ml.core.levels import HIGH, NORMAL, RAISED


class WarningModel:
    def __init__(self, hours_ahead: int, features: list = FEATURES, forest: dict = None):
        self.hours_ahead = hours_ahead
        self.features = list(features)
        self.forest = forest            # None = config.FOREST (the Hijjawi model)
        self.high = self.any = None
        self.red_cutoff = self.yellow_cutoff = None

    def fit(self, rows: pd.DataFrame) -> "WarningModel":
        is_high, is_any = rows["actual"] == HIGH, rows["actual"] >= RAISED
        self.red_cutoff = self._learn_cutoff(rows, is_high)
        self.yellow_cutoff = self._learn_cutoff(rows, is_any)
        self.high = self._forest().fit(rows[self.inputs], is_high)
        self.any = self._forest().fit(rows[self.inputs], is_any)
        return self

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        p_high = self.high.predict_proba(rows[self.inputs])[:, 1]
        p_any = self.any.predict_proba(rows[self.inputs])[:, 1]
        warning = np.where(p_high >= self.red_cutoff, HIGH, np.where(p_any >= self.yellow_cutoff, RAISED, NORMAL))
        return pd.DataFrame({"chance_high": p_high, "chance_raised_or_high": p_any, "warning": warning},
                            index=rows.index)

    def importance(self) -> pd.Series:
        return pd.Series(self.high.feature_importances_, index=self.inputs).sort_values(ascending=False)

    @property
    def inputs(self) -> list:
        return getattr(self, "features", FEATURES)     # models saved before `features` existed

    # ── helpers ───────────────────────────────────────────────────────────────
    def _forest(self) -> RandomForestClassifier:
        return RandomForestClassifier(**(getattr(self, "forest", None) or config.FOREST))

    def _learn_cutoff(self, rows: pd.DataFrame, answer: pd.Series) -> float:
        chance = np.full(len(rows), np.nan)
        for past, nxt in TimeSeriesSplit(n_splits=4).split(rows):
            forest = self._forest().fit(rows.iloc[past][self.inputs], answer.iloc[past])
            chance[nxt] = forest.predict_proba(rows.iloc[nxt][self.inputs])[:, 1]
        seen = ~np.isnan(chance)
        return _best_f1_cutoff(chance[seen], answer.to_numpy()[seen])


def _best_f1_cutoff(chance: np.ndarray, answer: np.ndarray) -> float:
    best_f1, best_cut = 0.0, 0.5
    for cut in np.arange(0.2, 0.9, 0.025):
        warned = chance >= cut
        hits = (warned & answer).sum()
        precision, recall = hits / max(warned.sum(), 1), hits / max(answer.sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best_f1:
            best_f1, best_cut = f1, cut
    return round(float(best_cut), 3)
