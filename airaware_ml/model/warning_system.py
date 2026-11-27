"""WarningSystem — the final 3-hours-ahead warning: two models, averaged (27 Nov 2026).

  1. the CORRECTOR (model/corrector.py)
       habit formula ("PM2.5 now x the usual change by that hour") x a learned correction.
       Reads: the sensor's card for the coming hour (wind, calm, humidity), whether PM2.5 is
       climbing, whether it is a dirty week, the other sensors, the mixing height (how low the
       lid will be), and CAMS (is the area getting dirtier, is desert dust coming).
  2. the ANALOG model (model/analog.py)
       "what happened on the 25 most similar past evenings at this sensor?" — similarity is
       judged through the sensor's card.

They think differently (rules vs memory), so their mistakes differ. The final guess is the
MIDDLE of the two (geometric mean: if one says 30 and the other 48, the answer is 38).

Then, on top:
  * recent error carried forward — if this sensor's guesses came out too low (or too high)
    over the last 48 hours, nudge the next guess half of that way (carry_recent_error).
  * levels — expected 35+ = WARNING (orange), 28-35 = WATCH (yellow), below = nothing.
  * type — "unhealthy now, continuing" if it is already 35+ now; otherwise "may become
    unhealthy" (early), sent only where early warnings proved useful (config).
  * fog flag — outdoor humidity 95 %+ at the target hour: the reading may be inflated.
  * reasons — the two biggest pushes from the sensor's card, plus "dust arriving" from CAMS.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.model.analog import AnalogModel
from airaware_ml.model.corrector import Corrector

CORRECTOR_SETTINGS = dict(unbiased=True, near_line=True, bags=5, mixing=True, cams=True)

REASONS = {   # card factor -> (when it pushes UP: English, Arabic)
    "card wind speed": ("calm air", "هواء راكد"),
    "card wind direction": ("wind from a polluted side", "رياح من جهة ملوثة"),
    "card humidity": ("damp air", "رطوبة عالية"),
    "card time of day": ("usual night build-up", "تراكم ليلي معتاد"),
}


class WarningSystem:
    def __init__(self, physics: bool = True, extra: list = None):
        """physics: the corrector also reads the night-lid clues and the upwind neighbours.
        extra: more table columns for the corrector (the quarter forecaster adds "now_vs_day")."""
        self.corrector = Corrector(**CORRECTOR_SETTINGS, physics=physics, extra=extra)
        self.analog = AnalogModel()

    def fit(self, table: pd.DataFrame, main_sensors: list) -> "WarningSystem":
        """The corrector learns from every sensor in `table`; the analog model remembers the
        main sensors (it only ever compares a sensor with its own past)."""
        self.corrector.fit(table)
        self.analog.fit(table[table["sensor_id"].isin(main_sensors)])
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """For each row: both models' guesses, the combined guess, and the formula alone."""
        c = self.corrector.predict(table)
        a = self.analog.predict(table)
        out = pd.DataFrame(index=table.index)
        out["corrector"] = c["expected"]
        out["analog"] = a["expected"].fillna(c["expected"])            # no analogs -> corrector only
        out["formula"] = c["formula"]
        out["combined"] = np.sqrt(out["corrector"].clip(lower=1) * out["analog"].clip(lower=1))
        return out


def carry_recent_error(check: pd.DataFrame, guess: pd.Series) -> pd.Series:
    """Nudge each guess by how this sensor's recent guesses turned out.
    Only outcomes that were already KNOWN at warning time are used (their target hour has
    passed), from the last CARRY_OVER_HOURS hours. Half of the typical error is carried."""
    ahead = pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)
    window = pd.Timedelta(hours=config.CARRY_OVER_HOURS)
    nudged = guess.copy()
    for sensor_id, rows in check.groupby("sensor_id"):
        rows = rows.sort_values("issued_utc")
        error = np.log(rows["pm_later"].clip(lower=1) / guess.loc[rows.index].clip(lower=1))
        known_at = rows["issued_utc"] + ahead                          # when each outcome became known
        times, errs = known_at.to_numpy(), error.to_numpy()
        for i, (idx, now) in enumerate(zip(rows.index, rows["issued_utc"].to_numpy())):
            usable = (times <= now) & (times > now - window.to_timedelta64())
            if usable.any():
                nudged.loc[idx] = guess.loc[idx] * np.exp(config.CARRY_OVER_STRENGTH * errs[usable].mean())
    return nudged


def level_of(expected: float) -> str:
    if expected >= config.ORANGE_LINE:
        return "warning"
    if expected >= config.WATCH_LINE:
        return "watch"
    return "none"


def reasons(row: pd.Series) -> tuple:
    """The two biggest UP-pushes from the card for the target hour (+ dust from CAMS)."""
    pushes = sorted(((row[f], f) for f in REASONS if f in row and row[f] > 3), reverse=True)[:2]
    english = [REASONS[f][0] for _, f in pushes]
    arabic = [REASONS[f][1] for _, f in pushes]
    if row.get("cams_dust", 0) >= 50 and row.get("cams_change", 1) >= 1.2:
        english.append("desert dust arriving")
        arabic.append("غبار قادم")
    return ", ".join(english) or "usual pattern", "، ".join(arabic) or "النمط المعتاد"


def message(row: pd.Series, sensor_name: str) -> dict:
    """The warning as short text (English + Arabic), with few rounded numbers."""
    expected, now = row["expected"], row["pm_now"]
    level = level_of(expected)
    if level == "none" and now < config.ORANGE_LINE:
        return {}                            # clean now, clean in 3 hours: say nothing
    if level == "none":
        level = "watch"                      # bad now but easing: still tell people (yellow)
    at = (row["issued"] + pd.Timedelta(hours=config.PREDICT_HOURS_AHEAD)).strftime("%H:00")
    rise = int(round(100 * (expected / max(now, 1) - 1), -1))
    why_en, why_ar = reasons(row)
    already = now >= config.ORANGE_LINE
    early_ok = row["sensor_id"] in config.EARLY_WARNING_SENSORS
    if not already and not early_ok and level == "warning":
        level = "watch"                     # early warnings only where they proved useful
    icon = "🟠" if level == "warning" else "🟡"
    if already and level == "warning":           # bad now, and the guess says it stays bad
        en = f"{icon} {sensor_name}: unhealthy air now, expected to continue to {at}"
        ar = f"{icon} {sensor_name}: الهواء غير صحي الآن ومتوقع أن يستمر حتى {at}"
    elif already:                                # bad now, but the guess says it eases
        en = f"{icon} {sensor_name}: unhealthy air now, should ease by {at}"
        ar = f"{icon} {sensor_name}: الهواء غير صحي الآن، ومتوقع أن يتحسن بحلول {at}"
    else:
        word_en = "likely" if level == "warning" else "may become"
        en = f"{icon} {sensor_name}: air {word_en} unhealthy around {at}"
        ar = f"{icon} {sensor_name}: الهواء {'غالبًا' if level == 'warning' else 'قد يصبح'} غير صحي حوالي {at}"
    en += f" · {rise:+d}% · {why_en}"
    ar += f" · {rise:+d}% · {why_ar}"
    if row.get("humidity_later", 0) >= config.FOG_HUMIDITY:
        en += " · (very damp: reading may be high)"
        ar += " · (رطوبة شديدة: القراءة قد تكون أعلى من الحقيقة)"
    return {"level": level, "english": en, "arabic": ar}
