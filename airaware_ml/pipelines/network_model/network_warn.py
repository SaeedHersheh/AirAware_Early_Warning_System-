"""network-warn — the live warning for EVERY sensor from the ONE network model, plus the page.

1. Adds the last two days of AirAware readings to the saved history.
2. For every sensor: its latest complete hour is "now" (sensors silent for more
   than 3 hours are shown as offline).
3. Asks Open-Meteo for the wind forecast AT THAT SENSOR for the next hours.
4. The network model (1..6 h ahead) gives each sensor a chance and a warning.
5. results/network.html shows Part 1 (the pattern at every sensor, EQA sites for
   reference) and Part 2 (the warnings and how well the model did in the tests).
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config
from airaware_ml.core import features, network, patterns
from airaware_ml.core.levels import name
from airaware_ml.pipelines.network_model import network_patterns, network_train
from airaware_ml.services import storage
from airaware_ml.services.airaware_api import AirAwareApiService
from airaware_ml.services.open_meteo import OpenMeteoService

STALE_HOURS = 3


def _part1(tabs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    roses, findings = storage.load_result("network_patterns.csv"), storage.load_result("network_findings.csv")
    if roses is None or findings is None:
        roses, findings = network_patterns.analyse(tabs)
    return roses, findings


def _sensor_page(sid, st_row, tab, roses, findings, pairs, hours) -> dict:
    r = roses[roses.sensor_id == sid].sort_values("sector")
    clear = patterns.clearly_dirtier(r) if len(r) else pd.Series(dtype=bool)
    near = pairs[(pairs.sensor_id == sid) & (pairs.km <= patterns.SOURCE_KM)]
    f = findings[findings.sensor_id == sid] if len(findings) else findings
    now = None
    if tab is not None and len(tab):
        x = tab.iloc[-1]
        now = {"time": f"{x.local:%a %d %b, %H:00}", "pm": round(float(x.pm), 1), "normal": round(float(x.normal), 1),
               "ratio": round(float(x.ratio), 1), "level": int(x.level)}
    return {
        "id": int(sid), "name": st_row["name"], "city": st_row["city"], "now": now, "hours": hours,
        "usual": None if r.empty else round(float(r["usual"].iloc[0]) * 100),
        "rose": [{"x": None if pd.isna(v) or n < patterns.MIN_HOURS else round(float(v), 2),
                  "excess": None if pd.isna(e) or n < patterns.MIN_HOURS else round(float(e), 1),
                  "hours": int(n), "clear": bool(c)}
                 for v, e, n, c in zip(r["times_other"], r["excess"], r["paired"], clear)],
        "findings": [{"dir": x["wind from"], "x": x["x other winds"], "excess": x["excess ug/m3"], "hours": int(x["paired hours"]),
                      "share": round(x["raised share"] * 100), "usual": round(x["usual share"] * 100), "q": x["q"],
                      "shared": x["also seen at (<= 15 km)"], "sources": x["EQA sites that way (reference, <= 3 km)"]}
                     for _, x in f.iterrows()],
        "sources": [{"type": s.source_type, "km": round(float(s.km), 2), "from": float(s.wind_from_needed)}
                    for s in near.itertuples()],
    }


def run() -> None:
    if any(storage.load_model(h, "network") is None for h in config.LIVE_HOURS):
        print("No network models yet, training them first ...")
        network_train.train_all()

    recent = AirAwareApiService().fetch_readings(date.today() - timedelta(days=2), date.today())
    readings = pd.concat([storage.load_readings(), recent]).drop_duplicates(["sensor_id", "ts"])
    tabs = network.tables(readings)
    latest = max(t.index[-1] for t in tabs.values())
    st = network.stations().set_index("sensor_id")
    models = {h: storage.load_model(h, "network") for h in config.LIVE_HOURS}
    roses, findings = _part1(tabs)
    pairs = network.source_pairs()

    pages, table = [], []
    for sid, s in st.iterrows():
        tab = tabs.get(sid)
        hours = []
        live = tab is not None and (latest - tab.index[-1]) <= pd.Timedelta(hours=STALE_HOURS)
        if live:
            now = tab.iloc[-1]
            forecast = OpenMeteoService(s.latitude, s.longitude).upcoming_wind(hours=max(config.LIVE_HOURS) + 3)
            for h, model in models.items():
                target = tab.index[-1] + pd.Timedelta(hours=h)
                if target not in forecast.index:
                    continue
                x = pd.DataFrame([{"ratio_now": now.ratio, "level_now": now.level, "level_prev": now.prev_level,
                                   "humidity": now.humidity, "temperature": now.temperature, "target": target,
                                   "target_hour": target.tz_convert(config.TIMEZONE).hour, "sensor_id": sid,
                                   "wind_from": 0.0, "speed": 0.0}])
                x = network.add_pattern(network.add_network_now(features.with_wind(x, forecast), tabs, h), model.pattern)
                if x[model.inputs].isna().any(axis=None):
                    continue
                p = model.predict(x).iloc[0]
                wind = forecast.loc[target]
                hours.append({"time": f"{target.tz_convert(config.TIMEZONE):%H:00}", "ahead": h,
                              "wind_from": round(float(wind.direction)), "speed": round(float(wind.speed), 1),
                              "p_high": round(float(p.chance_high) * 100), "warning": int(p.warning)})
            table.append({"sensor": s["name"], "now": name(now.level),
                          **{f"+{x['ahead']}h": f"{name(x['warning'])} {x['p_high']}%" for x in hours}})
        else:
            table.append({"sensor": s["name"], "now": "offline"})
        pages.append(_sensor_page(sid, s, tab if live else None, roses, findings, pairs, hours))

    pd.set_option("display.width", 250)
    print(f"Network warnings (now = {latest.tz_convert(config.TIMEZONE):%d %b %H:00}; level vs its own normal, chance of high):\n")
    print(pd.DataFrame(table).fillna("").to_string(index=False))

    test = storage.load_result("network_evaluation.csv")
    unseen = storage.load_result("network_unseen_sensors.csv")
    storage.write_page("network.html", "network.html", {
        "SENSORS": pages,
        "META": {"made": f"{pd.Timestamp.now(tz=config.TIMEZONE):%d %b %Y, %H:%M}",
                 "now": f"{latest.tz_convert(config.TIMEZONE):%a %d %b, %H:00}",
                 "shifts": patterns.SHIFTS, "red": models[config.WARN_HOURS_AHEAD].red_cutoff},
        "TEST": [] if test is None else test.replace({np.nan: None}).to_dict("records"),
        "UNSEEN": [] if unseen is None else unseen.replace({np.nan: None}).to_dict("records"),
    })
    print(f"\nNetwork page: {config.RESULTS_DIR / 'network.html'}")
