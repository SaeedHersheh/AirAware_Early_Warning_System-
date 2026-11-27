"""One map per AirAware sensor: the sensor and the pollution sources (EQA) within 3 km.

Run from the project folder:  python report/station_maps.py
Writes report/fig/stations/station_<id>.png and report/fig/stations_grid.png.
"""
import math

import matplotlib.pyplot as plt
import pandas as pd

from make_figures import FIG, MARK, TYPE, basemap, merc, north, scalebar, stations
import config

OUT = FIG / "stations"
RADIUS_KM = 3.0


def sources_near(sid: int) -> pd.DataFrame:
    pairs = pd.read_csv(config.DATA_DIR / "source_station_pairs.csv")
    src = pd.read_csv(config.DATA_DIR / "pollution_sources.csv")
    near = pairs[(pairs.sensor_id == sid) & (pairs.km <= RADIUS_KM)].merge(src[["source_id", "lat", "lon"]], on="source_id")
    near["kind"] = near["source_type"].map(TYPE)
    return near[near.kind.notna()]


def draw(ax, s, near, small=False):
    dlat = (RADIUS_KM + 0.4) / 111.0
    dlon = (RADIUS_KM + 0.4) / (111.32 * math.cos(math.radians(s.latitude)))
    basemap(ax, s.longitude - dlon, s.latitude - dlat, s.longitude + dlon, s.latitude + dlat, 14)
    cx, cy = merc(s.longitude, s.latitude)
    for km in (1, 3):
        rr = km * 1000 / math.cos(math.radians(s.latitude))
        ax.add_patch(plt.Circle((cx, cy), rr, fill=False, ls="--", lw=0.6, color="black", zorder=3))
    for k, (m, label) in MARK.items():
        d = near[near.kind == k]
        x, y = merc(d.lon.values, d.lat.values)
        ax.scatter(x, y, marker=m, s=14 if small else 26, facecolor="white", edgecolor="black",
                   linewidth=0.8, zorder=4, label=label)
    ax.scatter([cx], [cy], s=45 if small else 90, color="black", edgecolor="white", linewidth=1.2, zorder=5,
               label="AirAware sensor")
    ax.set_title(f"{s['name']} ({s.city_name}) — {len(near)} sources within 3 km", fontsize=7 if small else 9)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = stations().sort_values(["city_name", "name"]).reset_index(drop=True)
    for _, s in st.iterrows():
        near = sources_near(s.sensor_id)
        fig, ax = plt.subplots(figsize=(4.6, 4.6))
        draw(ax, s, near)
        scalebar(ax, s.longitude - 0.030, s.latitude - 0.027, 1); north(ax)
        ax.legend(loc="lower right", fontsize=6, framealpha=0.9)
        fig.savefig(OUT / f"station_{s.sensor_id}.png"); plt.close(fig)
        print(f"{s['name']:24} {len(near):3} sources within 3 km  {near.kind.value_counts().to_dict()}")

    cols = 4
    rows = math.ceil(len(st) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.75))
    for ax, (_, s) in zip(axes.flat, st.iterrows()):
        draw(ax, s, sources_near(s.sensor_id), small=True)
    for ax in list(axes.flat)[len(st):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "stations_grid.png"); plt.close(fig)


if __name__ == "__main__":
    main()
