"""Part 1 of the network model — the PATTERN: which winds bring dirtier air to a sensor.

The question asked of every direction: at the SAME time of day and in the SAME part of
the season, is PM2.5 higher when the wind comes from here than when it comes from
anywhere else?

Why this design (26 Nov 2026, after two earlier versions were found wanting):
  * Not against the other sensors of the city: many sensors have no neighbour that
    breathes the same air (Attil, Kufr Soor, Anabta, Nassaryeh, Ya'bad, Anza are
    7-11 km from the nearest one).
  * Not against the sensor's own normal for that hour either: at night the wind in
    Tulkarem is almost always from the east, so "the normal at 02:00" already IS the
    east wind, and the east wind's effect disappears into it.
  * Instead, wind directions are compared with each other INSIDE the same slot:
    a 3-hour block of the day (00-03, 03-06, ...) in the same half-month. Time of day,
    season and the weather of those weeks are the same on both sides of the comparison.
    A slot only counts if it has hours with this wind AND hours with other winds.
    The slots are combined with Mantel-Haenszel-style weights n_in*n_out/(n_in+n_out),
    so a slot with 1 hour of this wind barely counts.
  * The number compared is log(PM2.5), so the result is "x times the other winds";
    the same weights also give the difference in ug/m3.
  * All wind speeds. The wind is modelled (Open-Meteo), not measured at the sensor.
  * 16 directions, each counting the wind within +-22.5 deg (45 deg wide, overlapping),
    because a modelled wind direction is not more precise than that.
  * Luck test: slide the wind record against the pollution record by whole days
    (the slots and the day/night rhythm stay lined up), 500 times; p = how often luck
    did as well. Benjamini-Hochberg across the 16 directions -> q.
  * "Clearly dirtier" = q < 0.05, at least +2 ug/m3 more than other winds at the same
    time, and at least 30 hours of this wind inside slots that also had other winds.
  * EQA sites in that direction are listed for reference only. They are not used.

Built on the Conditional Probability Function idea (Ashbaugh et al. 1985; openair),
with a stratified (Mantel-Haenszel) comparison and a day-shift permutation test.
"""
import numpy as np
import pandas as pd

SECTORS = 16
NAMES = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
HALF_WIDTH = 22.5          # deg: each direction counts wind within +- this
BLOCK_HOURS = 3            # time-of-day block of a slot
MIN_HOURS = 30             # hours of this wind in slots that also had other winds
SHIFTS = 500
Q_MAX, EXCESS_MIN = 0.05, 2.0
SMOOTH = 20                # pseudo-hours pulling a thin direction toward "no difference"
SOURCE_KM, SOURCE_HALF = 3.0, 30.0   # reference list only
CENTRES = np.arange(SECTORS) * 360 / SECTORS


def sector(degrees) -> np.ndarray:
    """Nearest of the 16 direction centres."""
    return ((np.asarray(degrees, float) + 360 / SECTORS / 2) % 360 // (360 / SECTORS)).astype(int)


def _window(wind_from: np.ndarray) -> np.ndarray:
    """(hours x 16) True where the wind is within HALF_WIDTH of that direction."""
    off = np.abs((np.asarray(wind_from, float)[:, None] - CENTRES[None, :] + 180) % 360 - 180)
    return off <= HALF_WIDTH


def slots(local: pd.Series) -> np.ndarray:
    """Slot id: 3-hour block of the day within a half-month."""
    half = (local.dt.year * 24 + (local.dt.month - 1) * 2 + (local.dt.day > 15)).to_numpy()
    return half * (24 // BLOCK_HOURS) + (local.dt.hour // BLOCK_HOURS).to_numpy()


def _compare(y: np.ndarray, slot: np.ndarray, inside: np.ndarray):
    """For every direction: weighted (this wind - other winds) of y inside the same slots.
    Returns (difference, paired hours of this wind)."""
    _, s = np.unique(slot, return_inverse=True)
    n_all = np.bincount(s).astype(float)
    sum_all = np.bincount(s, weights=y)
    diff, paired = np.full(SECTORS, np.nan), np.zeros(SECTORS)
    for k in range(SECTORS):
        n_in = np.bincount(s, weights=inside[:, k], minlength=len(n_all))
        sum_in = np.bincount(s, weights=y * inside[:, k], minlength=len(n_all))
        n_out = n_all - n_in
        ok = (n_in > 0) & (n_out > 0)
        if not ok.any():
            continue
        w = n_in[ok] * n_out[ok] / n_all[ok]
        d = sum_in[ok] / n_in[ok] - (sum_all[ok] - sum_in[ok]) / n_out[ok]
        diff[k] = (w * d).sum() / w.sum()
        paired[k] = n_in[ok].sum()
    return diff, paired


def _clean(table: pd.DataFrame) -> pd.DataFrame:
    t = table.dropna(subset=["wind_from", "pm"])
    return t.assign(logpm=np.log(t["pm"].clip(lower=1)), slot=slots(t["local"]))


def rose(table: pd.DataFrame) -> pd.DataFrame:
    """Per direction: hours, paired hours, x other winds, ug/m3 more than other winds,
    share of hours raised/high (vs the sensor's own normal, used by Part 2), lift."""
    t = _clean(table)
    w = _window(t["wind_from"].to_numpy())
    logd, paired = _compare(t["logpm"].to_numpy(), t["slot"].to_numpy(), w)
    exd, _ = _compare(t["pm"].to_numpy(), t["slot"].to_numpy(), w)
    hours = w.sum(0)
    dirty = t["level"].to_numpy() >= 1
    usual = dirty.mean() if len(t) else np.nan
    out = pd.DataFrame({"hours": hours, "paired": paired, "logr": logd, "excess": exd,
                        "dirty": (w * dirty[:, None]).sum(0)})
    out["times_other"] = np.exp(out["logr"])
    out["share"] = out["dirty"] / np.where(hours > 0, hours, np.nan)
    out["usual"] = usual
    out["lift"] = out["share"] / usual if usual else np.nan
    out.index.name = "sector"
    return out


def significance(table: pd.DataFrame, shifts: int = SHIFTS, seed: int = 0) -> pd.DataFrame:
    """Day-shift permutation test of the stratified log difference, with BH q-values."""
    observed = rose(table)
    t = _clean(table)
    full = t.reindex(pd.date_range(t.index.min(), t.index.max(), freq="1h"))
    days = len(full) // 24
    if days < 21:
        return observed.assign(p=np.nan, q=np.nan)
    wind = full["wind_from"].to_numpy()
    have = ~np.isnan(full["logpm"].to_numpy())
    y, slot = full["logpm"].to_numpy()[have], full["slot"].to_numpy()[have]
    obs = observed["logr"].to_numpy()
    rng = np.random.default_rng(seed)
    beat = np.zeros(SECTORS)
    for k in rng.integers(7, days - 7, size=shifts):
        wf = np.roll(wind, 24 * k)[have]
        ok = ~np.isnan(wf)
        d, _ = _compare(y[ok], slot[ok], _window(wf[ok]))
        beat += np.nan_to_num(d, nan=-np.inf) >= obs
    p = (beat + 1) / (shifts + 1)
    observed["p"] = np.where(observed["paired"] >= MIN_HOURS, p, np.nan)
    observed["q"] = _bh(observed["p"].to_numpy())
    return observed


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg: turn p-values of several tests into false-discovery-rate q-values."""
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty(len(pv)); out[order] = ranked
    q[ok] = out
    return q


def clearly_dirtier(r: pd.DataFrame) -> pd.Series:
    return (r["q"] < Q_MAX) & (r["excess"] >= EXCESS_MIN) & (r["paired"] >= MIN_HOURS)


def describe_sources(src: pd.DataFrame) -> str:
    """'Manufacturing x6 (0.7-1.0 km); Oil Factory 0.8 km' — grouped by type, nearest first."""
    parts = []
    for kind, g in src.sort_values("km").groupby("source_type", sort=False):
        lo, hi = g.km.min(), g.km.max()
        span = f"{lo:.1f} km" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f}-{hi:.1f} km"
        parts.append(f"{kind} {lo:.1f} km" if len(g) == 1 else f"{kind} x{len(g)} ({span})")
    return "; ".join(parts) or "none listed"


def sites_that_way(sensor_id: int, sec: int, pairs: pd.DataFrame) -> pd.DataFrame:
    """For reference only: EQA sites within 3 km roughly in this wind direction (+-30 deg)."""
    near = pairs[(pairs.sensor_id == sensor_id) & (pairs.km <= SOURCE_KM)]
    off = np.abs((near["wind_from_needed"] - CENTRES[sec] + 180) % 360 - 180)
    return near[off <= SOURCE_HALF].sort_values("km")


def lookup(roses: dict) -> pd.DataFrame:
    """The pattern as a table the prediction model can read, for every (sensor, direction):
      pattern     share of hours raised/high in this wind (thin directions pulled to usual)
      pattern_x   log(this wind / other winds at the same time), thin directions pulled to 0
      usual       the sensor's share of raised/high hours in any wind"""
    rows = []
    for sid, r in roses.items():
        usual = float(r["usual"].iloc[0]) if len(r) else np.nan
        for sec, x in r.iterrows():
            lx = 0.0 if pd.isna(x["logr"]) else x["logr"]
            rows.append({"sensor_id": sid, "sector": sec, "usual": usual,
                         "pattern": (x["dirty"] + SMOOTH * usual) / (x["hours"] + SMOOTH),
                         "pattern_x": lx * x["paired"] / (x["paired"] + SMOOTH)})
    return pd.DataFrame(rows)
