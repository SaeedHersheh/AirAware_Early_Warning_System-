"""replay — builds results/replay.html from the evaluate results.

Every hour of the test weeks becomes one row the page plays back:
  [time, hijjawi, city, wind_from, speed, actual level,
   warning issued H hours earlier for this hour (-1 = none), chance_high %, chance_raised_or_high %]
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.services import storage


def danger_by_direction(table: pd.DataFrame) -> list:
    """Share of hours raised or high, at night in slow wind (<= 2 m/s), for 8 wind directions.
    Directions with fewer than 10 such hours are left out (too few to trust)."""
    calm_nights = table[table["night"] & (table["speed"] <= 2)]
    sector = ((calm_nights["wind_from"] + 22.5) // 45 % 8).astype(int)
    share = (calm_nights["level"] >= 1).groupby(sector).mean()
    count = calm_nights.groupby(sector).size()
    return [round(float(share[k]), 2) if count.get(k, 0) >= 10 else None for k in range(8)]


def build(table: pd.DataFrame, tested: pd.DataFrame, model) -> None:
    by_target = tested.set_index("target")
    hours = table[table.index >= pd.Timestamp(config.TEST_FROM, tz=config.TIMEZONE)]
    rows = []
    for when, r in hours.iterrows():
        w = by_target.loc[when] if when in by_target.index else None
        rows.append([r.local.strftime("%d %b %H:00"), round(r.hij, 1), round(r.city, 1),
                     int(round(r.wind_from)) % 360, round(r.speed, 1), int(r.level),
                     -1 if w is None else int(w.warning),
                     -1 if w is None else int(np.round(100 * w.chance_high)),
                     -1 if w is None else int(np.round(100 * w.chance_raised_or_high))])
    storage.write_page("replay.html", "replay.html", {
        "DATA": rows,
        "META": {"H": model.hours_ahead, "red": model.red_cutoff, "yellow": model.yellow_cutoff},
        "DANGER": danger_by_direction(table),
    })
    print(f"\nReplay page: {config.RESULTS_DIR / 'replay.html'}")
