"""warn — the live early warning for the next 6 hours.

1. Adds the last two days of AirAware readings to the saved history.
2. Takes Hijjawi's latest complete hour as "now".
3. Asks Open-Meteo for the wind forecast for the next hours.
4. Each saved model (1..6 h ahead) turns that into a chance and a warning.
"""
from datetime import date, timedelta

import pandas as pd

import config
from airaware_ml.core import features, hourly
from airaware_ml.core.levels import name
from airaware_ml.pipelines.first_version_hijjawi import train
from airaware_ml.services import storage
from airaware_ml.services.airaware_api import AirAwareApiService
from airaware_ml.services.open_meteo import OpenMeteoService


def run() -> None:
    if any(storage.load_model(h) is None for h in config.LIVE_HOURS):
        print("No saved models yet, training them first ...")
        train.train_all()

    recent = AirAwareApiService().fetch_readings(date.today() - timedelta(days=2), date.today())
    readings = pd.concat([storage.load_readings(), recent]).drop_duplicates(["sensor_id", "ts"])
    table = hourly.build(readings)
    now = table.iloc[-1]
    print(f"Now ({now.local:%d %b %H:00}): Hijjawi {now.hij:.1f} vs other Nablus {now.city:.1f} "
          f"({now.ratio:.1f}x) -> {name(now.level)}")

    forecast = OpenMeteoService().upcoming_wind(hours=max(config.LIVE_HOURS) + 3)
    rows, page_hours = [], []
    for h in config.LIVE_HOURS:
        target = table.index[-1] + pd.Timedelta(hours=h)
        if target not in forecast.index:
            continue
        model = storage.load_model(h)
        x = pd.DataFrame([{"ratio_now": now.ratio, "level_now": now.level, "level_prev": now.prev_level,
                           "humidity": now.humidity, "temperature": now.temperature, "target": target,
                           "target_hour": target.tz_convert(config.TIMEZONE).hour,
                           "wind_from": 0.0, "speed": 0.0}])
        x = features.with_wind(x, forecast)
        p = model.predict(x).iloc[0]
        wind = forecast.loc[target]
        rows.append({"hour": f"{target.tz_convert(config.TIMEZONE):%d %b %H:00}",
                     "wind from": f"{wind.direction:.0f} deg", "wind": f"{wind.speed:.1f} m/s",
                     "chance high": f"{p.chance_high:.0%}", "chance raised/high": f"{p.chance_raised_or_high:.0%}",
                     "WARNING": name(p.warning).upper()})
        page_hours.append({"time": f"{target.tz_convert(config.TIMEZONE):%a %d %b, %H:00}", "ahead": h,
                           "wind_from": round(float(wind.direction)), "speed": round(float(wind.speed), 1),
                           "p_high": round(float(p.chance_high) * 100), "p_any": round(float(p.chance_raised_or_high) * 100),
                           "warning": int(p.warning)})
    print(f"\n{config.STATION_NAME} warnings from the Open-Meteo forecast:\n")
    print(pd.DataFrame(rows).to_string(index=False))

    # the same result as a web page: results/live.html
    last_day = table.tail(24)
    storage.write_page("live.html", "live.html", {
        "NOW": {"time": f"{now.local:%a %d %b, %H:00}", "hij": round(float(now.hij), 1), "city": round(float(now.city), 1),
                "ratio": round(float(now.ratio), 1), "level": int(now.level),
                "made": f"{pd.Timestamp.now(tz=config.TIMEZONE):%d %b %Y, %H:%M}"},
        "HOURS": page_hours,
        "HISTORY": [[t.strftime("%H:00"), round(float(a), 1), round(float(b), 1)]
                    for t, a, b in zip(last_day.local, last_day.hij, last_day.city)],
    })
    print(f"\nLive page: {config.RESULTS_DIR / 'live.html'}")
