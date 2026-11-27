"""STEP 4 of the pattern finder — one PATTERN CARD per sensor.

A card is everything the pattern finder learned about ONE sensor, saved under its id:

  data        how many hours, which dates, average PM2.5, the ordinary level
  weights     how much each factor moves PM2.5 there (average push, % of ordinary),
              and its share of all the pushing — for all hours, day and night
  heaviest    the three factors that matter most there
  patterns    the SHAPE of every factor: the average push (%) for each range,
              e.g. wind from SSE +23 %, still air +24 %, humidity 90 %+ +8 %
              (a range with fewer than MIN_HOURS hours is marked "few_hours": trust it less)
  highlights  the short version: dirtiest and cleanest winds, still air, strong wind,
              very damp, dry, dirtiest and cleanest hours of the day
  trust       per factor: is its effect proven here? real / weak / not shown / not proven,
              how many times bigger than chance, and an "overlaps" note (the step-5 checks)

Each card is saved twice (results/pattern_cards/):
  sensor_<id>.json   for the predictor and the app (numbers)
  sensor_<id>.txt    for people (plain text)

"season" is kept in the card for reading only (which weeks were dirty); the predictor will
use "the last few days" instead, because season cannot be known for a month not yet seen.
"""
import pandas as pd

from airaware_ml.core.factors import FACTORS

MIN_HOURS = 30          # a range needs this many hours to count in the highlights


def make_card(sensor: pd.Series, profile: pd.DataFrame, shapes: pd.DataFrame, table: pd.DataFrame,
              trust: pd.DataFrame = None) -> dict:
    """sensor: one row of stations (sensor_id, name, city).
    profile / shapes: the step-3 summaries (all sensors). table: the step-1 hourly table.
    trust: the step-5 verdict per sensor and factor (real / unclear / not shown), if available."""
    sid = int(sensor["sensor_id"])
    mine = table[table["sensor_id"] == sid]
    prof = profile[profile["sensor_id"] == sid].set_index("hours")
    shp = shapes[shapes["sensor_id"] == sid]

    card = {
        "sensor_id": sid,
        "name": sensor["name"],
        "city": sensor["city"],
        "data": {
            "hours": len(mine),
            "from": f"{mine['local'].min():%d %b %Y}",
            "to": f"{mine['local'].max():%d %b %Y}",
            "average_pm25": round(float(mine["pm"].mean()), 1),
            "ordinary_level": float(prof.loc["all", "ordinary"]),
        },
        "weights": {},
        "patterns": {},
    }

    # Weights: for all hours, day and night.
    for part in ("all", "day", "night"):
        card["weights"][part] = {
            name: {"push_pct": float(prof.loc[part, f"{name} %"]),
                   "share_pct": int(prof.loc[part, f"{name} share"])}
            for name in FACTORS
        }
    ranked = sorted(FACTORS, key=lambda name: -card["weights"]["all"][name]["share_pct"])
    card["heaviest"] = ranked[:3]

    # Patterns: the push for every range of every factor.
    for name in FACTORS:
        rows = shp[shp["factor"] == name]
        card["patterns"][name] = [
            {"range": r["range"], "push_pct": float(r["average push %"]),
             "push_ug": float(r["average push ug/m3"]), "hours": int(r["hours"]),
             "few_hours": bool(r["hours"] < MIN_HOURS)}
            for _, r in rows.iterrows()
        ]

    card["highlights"] = highlights(card["patterns"])

    # Trust: is each factor proven real at this sensor? (step 5)
    if trust is not None:
        mine_trust = trust[trust["sensor"] == sensor["name"]].set_index("factor")
        card["trust"] = {
            name: {"verdict": mine_trust.loc[name, "verdict"],
                   "times_chance": None if pd.isna(mine_trust.loc[name, "times chance"])
                   else float(mine_trust.loc[name, "times chance"]),
                   "note": mine_trust.loc[name, "note"] or ""}
            for name in FACTORS if name in mine_trust.index
        }
    return card


def highlights(patterns: dict) -> dict:
    """The short version of the patterns (only ranges with enough hours)."""
    def solid(name):
        return [p for p in patterns[name] if not p["few_hours"]]

    def find(name, label):
        match = [p for p in patterns[name] if p["range"] == label]
        return match[0]["push_pct"] if match else None

    winds = sorted(solid("wind direction"), key=lambda p: -p["push_pct"])
    hours = sorted(solid("time of day"), key=lambda p: -p["push_pct"])
    return {
        "dirtiest_winds": [f"{p['range']} {p['push_pct']:+.0f}%" for p in winds[:3] if p["push_pct"] > 0],
        "cleanest_winds": [f"{p['range']} {p['push_pct']:+.0f}%" for p in winds[-3:][::-1] if p["push_pct"] < 0],
        "still_air_pct": find("wind speed", "0-1 m/s"),
        "strong_wind_pct": find("wind speed", "5+ m/s"),
        "very_damp_pct": find("humidity", "90+ %"),
        "dry_pct": find("humidity", "<40 %"),
        "dirtiest_hours": [f"{p['range']} {p['push_pct']:+.0f}%" for p in hours[:3]],
        "cleanest_hours": [f"{p['range']} {p['push_pct']:+.0f}%" for p in hours[-3:][::-1]],
    }


def card_text(card: dict) -> str:
    """The card as plain text for people."""
    d, h, w = card["data"], card["highlights"], card["weights"]

    def pct(v):
        return "n/a" if v is None else f"{v:+.0f}%"

    lines = [
        f"Sensor {card['sensor_id']} - {card['name']} ({card['city']})",
        f"  data: {d['hours']} hours, {d['from']} to {d['to']}; average PM2.5 {d['average_pm25']} ug/m3,"
        f" ordinary level {d['ordinary_level']} ug/m3",
        f"  heaviest on:   {', '.join(card['heaviest'])}",
        f"  dirty winds:   {', '.join(h['dirtiest_winds']) or 'none stand out'}",
        f"  clean winds:   {', '.join(h['cleanest_winds']) or 'none stand out'}",
        f"  still air:     {pct(h['still_air_pct'])}      strong wind (5+ m/s): {pct(h['strong_wind_pct'])}",
        f"  very damp:     {pct(h['very_damp_pct'])}      dry (under 40 %):     {pct(h['dry_pct'])}",
        f"  dirtiest hours: {', '.join(h['dirtiest_hours'])}",
        f"  cleanest hours: {', '.join(h['cleanest_hours'])}",
        "  how much each factor moves PM2.5 here (average push, share of all pushing):",
    ]
    trust = card.get("trust", {})
    for name in FACTORS:
        a, day, night = w["all"][name], w["day"][name], w["night"][name]
        t = trust.get(name, {"verdict": "not tested", "times_chance": None, "note": ""})
        check = t["verdict"] + (f", {t['times_chance']}x chance" if t["times_chance"] else "")
        check += "; overlaps with others" if t["note"] else ""
        lines.append(f"    {name:15s} {a['push_pct']:5.1f}% ({a['share_pct']:2d}% share)"
                     f"   day {day['push_pct']:5.1f}%   night {night['push_pct']:5.1f}%   [{check}]")
    lines.append("  [real / weak / not shown / not proven] = is this factor's effect proven at this sensor"
                 " (step 5); 'overlaps' = real, but night, humidity or the week partly tell the same thing")
    return "\n".join(lines) + "\n"
