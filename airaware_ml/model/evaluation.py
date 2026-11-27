"""Scoring — how good a set of warnings was, in plain numbers.

  high hours caught        of the hours that were really HIGH, how many got red
  red warnings right       of the red warnings, how many were really HIGH
  red: raised or high      of the red warnings, how many were at least RAISED
  dirty spells warned      times Hijjawi went from normal to raised/high and
                           the model had warned (yellow or red) in advance
  warnings on normal hours of all yellow/red warnings, how many were wasted
  recall / precision / F1  the same idea in standard data mining terms

baseline() is the honest comparison: "it will stay as it is now".
"""
import numpy as np
import pandas as pd

from airaware_ml.core.levels import HIGH, NORMAL, RAISED


def scorecard(warning, actual, level_now, label: str) -> dict:
    w, a, now = np.asarray(warning), np.asarray(actual), np.asarray(level_now)
    red, any_warning = w == HIGH, w >= RAISED
    really_high = a == HIGH
    starts = (now == NORMAL) & (a >= RAISED)
    recall = (red & really_high).sum() / max(really_high.sum(), 1)
    precision = (red & really_high).sum() / max(red.sum(), 1)
    return {
        "method": label,
        "hours": len(a),
        "high hours caught": f"{recall:.0%}",
        "red warnings right": f"{precision:.0%}",
        "red: raised or high": f"{(red & (a >= RAISED)).sum() / max(red.sum(), 1):.0%}",
        "dirty spells warned": f"{(starts & any_warning).sum()}/{starts.sum()}",
        "warnings on normal hours": f"{(any_warning & (a == NORMAL)).sum() / max(any_warning.sum(), 1):.0%}",
        "F1": round(2 * precision * recall / max(precision + recall, 1e-9), 2),
    }


def baseline(rows: pd.DataFrame) -> np.ndarray:
    """'Stays as it is now' — the level H hours from now equals the level now."""
    return rows["level_now"].astype(int).to_numpy()

