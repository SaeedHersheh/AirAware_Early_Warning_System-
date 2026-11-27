"""Levels — how dirty Hijjawi is COMPARED WITH THE REST OF NABLUS.

Why compare instead of using raw PM2.5: some nights the whole city is dirty
(weather, dust). That is not a local source. A level only goes up when Hijjawi
is clearly dirtier than the other Nablus stations at the same hour.

  0 normal
  1 raised   >= 1.3x the city and >= +3 ug/m3
  2 high     >= 2x   the city and >= +8 ug/m3

Both a ratio AND an absolute gap are required, so 2.0 vs 1.0 (2x, but only
+1 ug/m3) does not count as high.
"""
import numpy as np

import config

NORMAL, RAISED, HIGH = 0, 1, 2


def level(ratio, excess):
    """Works on single numbers or whole columns."""
    return np.select(
        [(ratio >= config.HIGH_RATIO) & (excess >= config.HIGH_EXCESS),
         (ratio >= config.RAISED_RATIO) & (excess >= config.RAISED_EXCESS)],
        [HIGH, RAISED], NORMAL)


def name(lvl: int) -> str:
    return config.LEVEL_NAMES[int(lvl)]
