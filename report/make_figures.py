"""Figures for report.tex, in the same plain style as the Tulkarm incident report.

Run from the project folder:  python report/make_figures.py
Writes PNGs to report/fig/. Map tiles (CARTO light, OpenStreetMap data) are
downloaded once and cached in data/tiles/.
"""
import io
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from airaware_ml.core import hourly  # noqa: E402
from airaware_ml.services import storage  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path(__file__).resolve().parent / "fig"
TILES = config.DATA_DIR / "tiles"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})

# ── map helpers (Web Mercator) ────────────────────────────────────────────────
R = 6378137.0


def merc(lon, lat):
    return R * np.radians(lon), R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def tile_xy(lon, lat, z):
    n = 2 ** z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def tile_bounds(x, y, z):
    n = 2 ** z
    lon0, lon1 = x / n * 360 - 180, (x + 1) / n * 360 - 180
    lat0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    lat1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon0, lat0, lon1, lat1


def basemap(ax, lon0, lat0, lon1, lat1, z):
    TILES.mkdir(parents=True, exist_ok=True)
    x0, y1 = tile_xy(lon0, lat0, z)
    x1, y0 = tile_xy(lon1, lat1, z)
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            f = TILES / f"{z}_{x}_{y}.png"
            if not f.exists():
                r = requests.get(f"https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                                 headers={"User-Agent": "airaware-ml-report/1.0 (student data-mining report)"}, timeout=60)
                f.write_bytes(r.content)
            img = np.asarray(Image.open(io.BytesIO(f.read_bytes())).convert("L"), dtype=float)
            img = 255 - (255 - img) * 0.45   # lighten so the data stands out
            a, b, c, d = tile_bounds(x, y, z)
            (mx0, my0), (mx1, my1) = merc(a, b), merc(c, d)
            ax.imshow(img, extent=(mx0, mx1, my0, my1), cmap="gray", vmin=0, vmax=255, zorder=0, interpolation="lanczos")
    (ex0, ey0), (ex1, ey1) = merc(lon0, lat0), merc(lon1, lat1)
    ax.set_xlim(ex0, ex1); ax.set_ylim(ey0, ey1)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    ax.text(0.995, 0.005, "Map data © OpenStreetMap contributors", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color="#444444")


def scalebar(ax, lon, lat, km):
    (x, y), (x2, _) = merc(lon, lat), merc(lon + km / (111.32 * math.cos(math.radians(lat))), lat)
    ax.plot([x, x2], [y, y], color="black", lw=2, zorder=6)
    ax.text((x + x2) / 2, y, f"{km:g} km", ha="center", va="bottom", fontsize=7, zorder=6)


def north(ax):
    ax.annotate("N", xy=(0.04, 0.96), xytext=(0.04, 0.86), xycoords="axes fraction", ha="center", fontsize=8,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))


TYPE = {"Manufacturing": "f", "Industrial zone": "f", "Oil Factory": "f", "Energy": "f",
        "Quarry / mining": "q", "Quarry": "q", "Stone & Marble workshop": "q", "Stone crusher": "q",
        "Stone quarry": "q", "Dump / landfill": "w", "Solid waste": "w", "Water / sewage / waste": "w"}
MARK = {"f": ("s", "Factory / industrial"), "q": ("^", "Quarry / stone works"), "w": ("o", "Waste / dump site")}


def stations():
    """All sensors with corrected coordinates (data/stations.csv)."""
    s = pd.read_csv(config.DATA_DIR / "stations.csv")
    s = s[~s.sensor_id.isin(config.EXCLUDED_SENSORS)].rename(columns={"city": "city_name"})
    return s


def fig_network():
    src = pd.read_csv(config.DATA_DIR / "pollution_sources.csv")
    src["kind"] = src["type"].map(TYPE)
    lon0, lat0, lon1, lat1 = 35.16, 32.165, 35.37, 32.275
    src = src[src.kind.notna() & src.lon.between(lon0, lon1) & src.lat.between(lat0, lat1)]
    st = stations()
    st = st[st.city_name == "Nablus"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    basemap(ax, lon0, lat0, lon1, lat1, 13)
    for k, (m, label) in MARK.items():
        d = src[src.kind == k]
        x, y = merc(d.lon.values, d.lat.values)
        ax.scatter(x, y, marker=m, s=22, facecolor="white", edgecolor="black", linewidth=0.8, zorder=4, label=label)
    x, y = merc(st.longitude.values, st.latitude.values)
    ax.scatter(x, y, marker="o", s=70, facecolor="black", edgecolor="white", linewidth=1.2, zorder=5,
               label="AirAware sensor")
    for (_, s), xi, yi in zip(st.iterrows(), x, y):
        bold = s.sensor_id == config.STATION_ID
        offset, align = {"Nablus Municipality": ((-7, -12), "right"), "ANNU Old Campus": ((-6, 6), "right"),
                         "ANNU Nassaryeh": ((-7, 6), "right")}.get(s["name"], ((6, 5), "left"))
        ax.annotate(s["name"], (xi, yi), xytext=offset, textcoords="offset points", ha=align,
                    fontsize=7.5 if bold else 6.5, weight="bold" if bold else "normal", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    scalebar(ax, 35.175, 32.172, 2); north(ax)
    ax.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.9, bbox_to_anchor=(0.995, 0.06))
    fig.savefig(FIG / "map_nablus.png"); plt.close(fig)
    return len(src)


def fig_hijjawi():
    pairs = pd.read_csv(config.DATA_DIR / "source_station_pairs.csv")
    src = pd.read_csv(config.DATA_DIR / "pollution_sources.csv")
    near = pairs[(pairs.sensor_id == config.STATION_ID) & (pairs.km <= 1.1)].merge(src[["source_id", "lat", "lon"]], on="source_id")
    near = near.sort_values("km").reset_index(drop=True)
    # several businesses share one building: merge sites closer than 25 m into one numbered point
    site, centres = [], []
    for la, lo in zip(near.lat, near.lon):
        for i, (cla, clo) in enumerate(centres):
            if math.hypot((la - cla) * 111000, (lo - clo) * 94000) < 25:
                site.append(i); break
        else:
            centres.append((la, lo)); site.append(len(centres) - 1)
    near["site"] = np.array(site) + 1
    sites = near.groupby("site").agg(lat=("lat", "mean"), lon=("lon", "mean"), km=("km", "min"),
                                     wind_from_needed=("wind_from_needed", "mean"),
                                     names=("source_name", lambda x: " / ".join(dict.fromkeys(x))),
                                     types=("source_type", lambda x: " / ".join(dict.fromkeys(x)))).reset_index()
    lon0, lat0, lon1, lat1 = 35.2855, 32.2015, 35.3125, 32.2255
    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    basemap(ax, lon0, lat0, lon1, lat1, 16)
    cx, cy = merc(config.STATION_LON, config.STATION_LAT)
    for km in (0.5, 1.0):
        rr = km * 1000 / math.cos(math.radians(config.STATION_LAT))
        ax.add_patch(plt.Circle((cx, cy), rr, fill=False, ls="--", lw=0.8, color="black", zorder=3))
        ax.text(cx + rr * 0.72, cy + rr * 0.72, f"{km:g} km", fontsize=7, zorder=6,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    x, y = merc(sites.lon.values, sites.lat.values)
    ax.scatter(x, y, marker="s", s=40, facecolor="white", edgecolor="black", linewidth=1, zorder=4)
    for i, (xi, yi) in zip(sites.site, zip(x, y)):
        ax.annotate(str(i), (xi, yi), xytext={5: (-13, -4), 2: (6, 5)}.get(i, (6, 2)), textcoords="offset points", fontsize=7,
                    weight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.scatter([cx], [cy], marker="o", s=110, facecolor="black", edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate("Hijjawi sensor", (cx, cy), xytext=(8, 6), textcoords="offset points", fontsize=8, weight="bold",
                zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    scalebar(ax, 35.2875, 32.2035, 0.5); north(ax)
    fig.savefig(FIG / "map_hijjawi.png"); plt.close(fig)
    sites.round(3).to_csv(FIG / "hijjawi_sources.csv", index=False, encoding="utf-8-sig")
    return near


def fig_13nov(r):
    t0, t1 = pd.Timestamp("2026-11-13 20:00", tz=config.TIMEZONE), pd.Timestamp("2026-11-14 01:00", tz=config.TIMEZONE)
    w = r[(r.ts >= t0) & (r.ts <= t1)]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for sid, label, style in [(5, "Hijjawi (next to the industrial zone)", dict(color="black", marker=".", ms=4, lw=1.2)),
                              (4, "ANNU Old Campus (4.5 km west)", dict(color="black", ls="--", lw=1)),
                              (14, "Al-Najah hospital (5 km north-west)", dict(color="black", ls="-.", lw=1))]:
        d = w[w.sensor_id == sid].sort_values("ts")
        ax.plot(d.ts.dt.tz_localize(None), d.pm25, label=label, **style)
    ax.set_ylabel("PM$_{2.5}$ (µg/m³)"); ax.set_xlabel("Local time, 13–14 November 2026")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.legend(fontsize=7, frameon=False, loc="upper left"); ax.set_ylim(0, 115)
    fig.savefig(FIG / "night_13nov.png"); plt.close(fig)


def fig_speed(h):
    side = h.wind_from.between(80, 244)
    band = pd.cut(h.speed, [-.01, 1, 2, 3, 5, 40], labels=["below 1", "1–2", "2–3", "3–5", "above 5"])
    t = (h.level >= 1).groupby([band, side], observed=True).mean().unstack()
    n = h.groupby([band, side], observed=True).size().unstack()
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    x = np.arange(len(t))
    ax.bar(x - 0.19, t[True] * 100, 0.36, color="black", label="Wind from the industrial-zone side")
    ax.bar(x + 0.19, t[False] * 100, 0.36, color="white", edgecolor="black", hatch="///", label="Wind from any other side")
    ax.set_xticks(x, t.index); ax.set_xlabel("Wind speed (m/s)")
    ax.set_ylabel("Hours Hijjawi was\nraised or high (%)"); ax.set_ylim(0, 100)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "wind_speed.png"); plt.close(fig)
    return t.round(2), n


def fig_direction(h, factory_dirs):
    calm = h[h.night & (h.speed <= 2)]
    sector = ((calm.wind_from + 22.5) // 45 % 8).astype(int)
    p = (calm.level >= 1).groupby(sector).mean().reindex(range(8))
    n = calm.groupby(sector).size().reindex(range(8)).fillna(0)
    fig = plt.figure(figsize=(3.6, 3.6))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    th = np.deg2rad(np.arange(8) * 45)
    ax.bar(th, (p * 100).where(n >= 10, 0), width=np.deg2rad(38), color=["black" if k >= 10 else "white" for k in n],
           edgecolor="black", linewidth=0.8, alpha=0.85)
    for d in factory_dirs:
        ax.plot(np.deg2rad(d), 104, marker="v", color="black", ms=5)
    ax.set_ylim(0, 110); ax.set_yticks([25, 50, 75, 100]); ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=6)
    ax.set_xticks(th, ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    fig.savefig(FIG / "danger_direction.png"); plt.close(fig)
    return pd.DataFrame({"hours": n, "share": p.round(2)})


def fig_timeline(h):
    pred = pd.read_csv(config.RESULTS_DIR / "evaluation_predictions.csv", parse_dates=["target"])
    pred["target"] = pd.to_datetime(pred["target"], utc=True)
    t0, t1 = pd.Timestamp("2026-11-08", tz=config.TIMEZONE), pd.Timestamp("2026-11-16", tz=config.TIMEZONE)
    hh = h[(h.index >= t0) & (h.index < t1)]
    pr = pred.set_index("target").reindex(hh.index)
    x = hh.local.dt.tz_localize(None)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]})
    a1.plot(x, hh.hij, color="black", lw=1, label="Hijjawi")
    a1.plot(x, hh.city, color="black", lw=0.9, ls="--", label="Other Nablus stations (median)")
    a1.set_ylabel("PM$_{2.5}$ (µg/m³)"); a1.legend(fontsize=7, frameon=False, loc="upper right")
    shade = {0: "white", 1: "#9a9a9a", 2: "black"}
    for row, vals, label in [(1, pr.warning, "Warning issued\n3 h before"), (0, hh.level, "What really\nhappened")]:
        for xi, v in zip(x, vals):
            if pd.notna(v):
                a2.add_patch(plt.Rectangle((matplotlib.dates.date2num(xi) - 1 / 48, row + 0.1), 1 / 24, 0.8,
                                           color=shade[int(v)], ec="none"))
    a2.set_ylim(0, 2); a2.set_yticks([0.5, 1.5], ["What really\nhappened", "Warning issued\n3 h before"], fontsize=7)
    a2.grid(False)
    a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    a2.set_xlim(x.min(), x.max())
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(fc="white", ec="black", label="normal"), Patch(fc="#9a9a9a", label="raised"),
                       Patch(fc="black", label="high")], fontsize=7, frameon=False, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.35))
    fig.savefig(FIG / "timeline.png"); plt.close(fig)


def main():
    r = storage.load_readings()
    h = hourly.build(r)
    print("network sources shown:", fig_network())
    near = fig_hijjawi(); print(near[["source_name", "km", "wind_from_needed"]].to_string())
    fig_13nov(r)
    t, n = fig_speed(h); print(t); print(n)
    print(fig_direction(h, sorted(set(near.wind_from_needed))))
    fig_timeline(h)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
