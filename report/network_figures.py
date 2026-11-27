"""Figures for the network model report (report/network.tex).

  fig/network_roses.png       Part 1: per sensor, ug/m3 above its own normal for each wind direction,
                              clear directions in red, EQA sites (reference only) as dots
  fig/network_test.png        Part 2: F1 per sensor, network model vs "stays as now" (unseen weeks)
  fig/network_unseen.png      Part 2: F1 on sensors the model never saw (no pattern)
  fig/network_importance.png  what the network model relies on

Run from the project folder after network-patterns, network-evaluate and network-train:
    python report/network_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from airaware_ml.core import network, patterns  # noqa: E402
from airaware_ml.services import storage  # noqa: E402

FIG = ROOT / "report" / "fig"
RED, GREY, BLUE, INK, MUTED = "#d63b3a", "#bdbab0", "#2a78d6", "#1f1e1d", "#6b6a64"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
TOP = 20.0      # ug/m3 at the outer ring


def roses() -> None:
    r = storage.load_result("network_patterns.csv")
    pairs = network.source_pairs()
    st = network.stations().set_index("sensor_id")
    sids = [s for s in st.index if s in set(r.sensor_id)]

    def strongest(s):
        g = r[r.sensor_id == s]
        c = patterns.clearly_dirtier(g)
        return -g.loc[c, "excess"].max() if c.any() else 0

    order = sorted(sids, key=strongest)
    cols = 4
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, subplot_kw={"projection": "polar"}, figsize=(10, 2.75 * rows))
    width = 2 * np.pi / patterns.SECTORS * 0.85
    for ax, sid in zip(axes.flat, order):
        g = r[r.sensor_id == sid].sort_values("sector")
        clear = patterns.clearly_dirtier(g).to_numpy()
        ex = np.where(g["hours"] >= patterns.MIN_HOURS, g["excess"].fillna(0), 0).clip(0, TOP)
        theta = np.deg2rad(g["sector"] * 360 / patterns.SECTORS)
        ax.bar(theta, ex, width=width, color=[RED if c else GREY for c in clear], edgecolor="none")
        ax.plot(np.linspace(0, 2 * np.pi, 100), np.full(100, patterns.EXCESS_MIN), ls="--", lw=0.8, color=INK)
        near = pairs[(pairs.sensor_id == sid) & (pairs.km <= patterns.SOURCE_KM)]
        ax.scatter(np.deg2rad(near["wind_from_needed"]), TOP * near["km"] / patterns.SOURCE_KM, s=7,
                   color=BLUE, alpha=0.55, zorder=3)
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        ax.set_ylim(0, TOP); ax.set_yticks([5, 10, 15, 20]); ax.set_yticklabels(["", "", "", ""])
        ax.set_xticks(np.deg2rad([0, 90, 180, 270])); ax.set_xticklabels(["N", "E", "S", "W"], fontsize=8)
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.set_title(f"{st.loc[sid, 'name']}\n{st.loc[sid, 'city']}", fontsize=8.5, pad=6)
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    fig.tight_layout(h_pad=1.6)
    fig.savefig(FIG / "network_roses.png", dpi=220)
    plt.close(fig)


def _bars(df, label_col, model_col, base_col, title, out):
    df = df.sort_values(model_col)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(df) + 0.9))
    ax.barh(y + 0.19, df[model_col], height=0.36, color=RED, label="network model")
    ax.barh(y - 0.19, df[base_col], height=0.36, color=GREY, label='"stays as now"')
    for yy, v in zip(y, df[model_col]):
        ax.text(v + 0.01, yy + 0.19, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(df[label_col])
    ax.set_xlim(0, 1); ax.set_xlabel("F1 for high hours, 3 hours ahead (higher is better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right"); ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(FIG / out, dpi=220); plt.close(fig)


def tests() -> None:
    t = storage.load_result("network_evaluation.csv")
    per = t[(t.sensor != "ALL") & (t["high hours"] >= 10)]
    _bars(per, "sensor", "F1", "as-now F1", "Unseen weeks: sensors with at least 10 high hours", "network_test.png")
    u = storage.load_result("network_unseen_sensors.csv")
    if u is not None and len(u):
        _bars(u, "sensor (never seen)", "F1", "as-now F1", "Sensors the model never saw (no pattern)", "network_unseen.png")


def importance() -> None:
    m = storage.load_model(3, "network")
    imp = m.importance().sort_values()
    nice = {"ratio_now": "ratio to its normal now", "level_now": "level now", "level_prev": "level 1 h before",
            "network_now": "whole network vs normal, now", "city_now": "its city vs normal, now",
            "pattern": "Part 1: share raised in this wind", "pattern_x": "Part 1: above normal in this wind",
            "usual": "how often it is raised at all", "speed": "wind speed", "temperature": "temperature",
            "humidity": "humidity", "hr_sin": "time of day (sin)", "hr_cos": "time of day (cos)"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([nice.get(i, i) for i in imp.index], imp.values,
            color=[RED if i in ("pattern", "pattern_x", "usual") else BLUE if i in network.NOW else GREY
                   for i in imp.index])
    ax.set_xlabel("share of the model's decisions"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "network_importance.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    roses(); tests(); importance()
    print("network figures written to", FIG)
