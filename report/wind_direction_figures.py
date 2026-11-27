"""Figures for the wind-direction results (run `python run.py wind-directions` first).

  fig/wind_direction_map.png    every sensor with an arrow pointing to the direction its
                                locally polluted air comes from, on the network map
  fig/wind_direction_roses.png  one compass per sensor: share of hours it was raised or
                                high vs its neighbours, by the direction the wind came from

Run from the project folder:  python report/wind_direction_figures.py
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import FIG, MARK, TYPE, basemap, merc, north, scalebar, stations
import config

MIN_HOURS = 30
# label positions (offset in points, alignment) where sensors sit close together
LABEL = {"Beit Iba": ((-30, 30), "right", "bottom"), "Al Najah hospital": ((25, 34), "left", "bottom"),
         "ANNU New Campus": ((-40, -10), "right", "top"), "ANNU Old Campus": ((-10, -32), "right", "top"),
         "ANNU Hijjawi": ((12, -28), "left", "top"), "PTUK (Kadoorie)": ((-12, 14), "right", "bottom"),
         "Tulkarem Municipality": ((-12, -14), "right", "top")}


def worst_rows():
    r = pd.read_csv(config.RESULTS_DIR / "wind_directions.csv")
    rows = []
    for sid, g in r.groupby("sensor_id", sort=False):
        ok = g[g.hours >= MIN_HOURS]
        best = ok.loc[ok.local_chance_calm_night.idxmax()]
        rows.append(best)
    return r, pd.DataFrame(rows)


def fig_map(worst):
    st = stations().set_index("sensor_id")
    src = pd.read_csv(config.DATA_DIR / "pollution_sources.csv")
    src["kind"] = src["type"].map(TYPE)
    lon0, lat0, lon1, lat1 = 34.98, 32.17, 35.40, 32.48
    src = src[src.kind.notna() & src.lon.between(lon0, lon1) & src.lat.between(lat0, lat1)]
    fig, ax = plt.subplots(figsize=(7.4, 5.7))
    basemap(ax, lon0, lat0, lon1, lat1, 12)
    for k, (m, label) in MARK.items():
        d = src[src.kind == k]
        x, y = merc(d.lon.values, d.lat.values)
        ax.scatter(x, y, marker=m, s=10, facecolor="white", edgecolor="#555555", linewidth=0.6, zorder=3, label=label)
    for _, w in worst.iterrows():
        s = st.loc[w.sensor_id]
        cx, cy = merc(s.longitude, s.latitude)
        strength = w.observed_raised_or_high
        L = 1200 + 5200 * strength                       # metres on the map
        a = math.radians(w.degrees)
        ax.annotate("", xy=(cx + L * math.sin(a), cy + L * math.cos(a)), xytext=(cx, cy), zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2 + 2.5 * strength, mutation_scale=9))
        ax.scatter([cx], [cy], s=45, color="black", edgecolor="white", linewidth=1.1, zorder=6)
        (dx, dy), ha, va = LABEL.get(s["name"], ((-5, -6), "right", "top"))
        ax.annotate(f"{s['name']}\n{w.direction}, {strength:.0%}", (cx, cy), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=6, zorder=7, arrowprops=dict(arrowstyle="-", lw=0.4, color="#666666"),
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    scalebar(ax, 35.00, 32.18, 5); north(ax)
    ax.legend(loc="upper right", fontsize=6.5, framealpha=0.9)
    ax.text(0.0, -0.015, "Arrow: direction the locally polluted air comes FROM; thicker = more often polluted.   "
            "Label: that direction, and the share of hours with that wind when the sensor was raised or high.",
            transform=ax.transAxes, fontsize=6, va="top")
    fig.savefig(FIG / "wind_direction_map.png"); plt.close(fig)


def fig_roses(r):
    names = r.drop_duplicates("sensor_id")[["sensor_id", "station", "city"]].values.tolist()
    cols = 5
    rows = math.ceil(len(names) / cols)
    fig = plt.figure(figsize=(cols * 2.1, rows * 2.4))
    th = np.deg2rad(np.arange(16) * 22.5)
    for k, (sid, name, city) in enumerate(names):
        g = r[r.sensor_id == sid].reset_index(drop=True)
        ax = fig.add_subplot(rows, cols, k + 1, projection="polar")
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        val = g.observed_raised_or_high.fillna(0) * 100
        enough = g.hours >= MIN_HOURS
        ax.bar(th, val.where(enough, 0), width=np.deg2rad(20), color="black", alpha=0.85)
        ax.bar(th, val.where(~enough, 0), width=np.deg2rad(20), color="white", edgecolor="#888888", linewidth=0.5)
        ax.set_ylim(0, 100); ax.set_yticks([50, 100]); ax.set_yticklabels([])
        ax.set_xticks(th[::4], ["N", "E", "S", "W"], fontsize=6)
        ax.tick_params(pad=-2); ax.grid(lw=0.4)
        ax.set_title(f"{name}", fontsize=7, pad=8)
    fig.suptitle("Share of hours each sensor was raised or high vs its neighbours, by the direction the wind came from\n"
                 f"(black: at least {MIN_HOURS} hours of that wind; grey outline: fewer)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "wind_direction_roses.png"); plt.close(fig)


if __name__ == "__main__":
    r, worst = worst_rows()
    fig_map(worst)
    fig_roses(r)
    print(worst[["station", "direction", "hours", "observed_raised_or_high"]].to_string(index=False))
