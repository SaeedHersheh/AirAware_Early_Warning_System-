"""forecast_test — the same test, but with the wind as it was REALLY FORECAST.

evaluate gives the model the wind Open-Meteo reported for the target hour, i.e.
a perfect forecast. Here every warning gets the forecast it would really have
had when it was issued:

  - each model run (00/06/12/18 UTC) is usable RUN_DELAY_HOURS after it starts;
    a warning issued at hour t uses the newest run usable by t
  - plus the forecast made a whole day earlier, as a worst case
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import features, hourly
from airaware_ml.model.evaluation import baseline, scorecard
from airaware_ml.model.warning_model import WarningModel
from airaware_ml.pipelines.first_version_hijjawi.evaluate import split
from airaware_ml.services import storage
from airaware_ml.services.open_meteo import OpenMeteoService


def newest_usable(runs: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """For each warning: the forecast for its target hour from the newest run usable at issue time."""
    runs = runs.assign(usable_from=runs["run"] + pd.Timedelta(hours=config.RUN_DELAY_HOURS))
    picks = []
    for issued, target in zip(rows.index, rows["target"]):
        options = runs[(runs["usable_from"] <= issued) & (runs["valid"] == target)]
        if len(options):
            best = options.loc[options["run"].idxmax()]
            picks.append((target, best["speed"], best["direction"], (target - best["run"]).total_seconds() / 3600))
    out = pd.DataFrame(picks, columns=["valid", "speed", "direction", "age_hours"])
    return out.drop_duplicates("valid").set_index("valid")


def forecast_error(table: pd.DataFrame, wind: pd.DataFrame, label: str) -> dict:
    real = table.reindex(wind.index)
    off = np.abs((real["wind_from"] - wind["direction"] + 180) % 360 - 180)
    return {"forecast": label, "speed error m/s (median)": round((real["speed"] - wind["speed"]).abs().median(), 2),
            "direction error deg (median)": round(off.median()),
            "slow wind (<=2 m/s) called right": f"{((real['speed'] <= 2) == (wind['speed'] <= 2)).mean():.0%}"}


def run() -> None:
    h = config.WARN_HOURS_AHEAD
    table = hourly.build(storage.load_readings())
    train, test = split(features.warning_rows(table, h))
    model = WarningModel(h).fit(train)
    meteo = OpenMeteoService()

    def score(rows, label):
        return scorecard(model.predict(rows)["warning"], rows["actual"], rows["level_now"], label)

    cards = [score(test, "actual wind (perfect forecast)"),
             scorecard(baseline(test), test["actual"], test["level_now"], "no wind: stays as now")]
    errors = []
    start, end = test.index.min(), test["target"].max()
    print(f"Fetching archived Open-Meteo forecasts (cached after the first run) ...")
    for name in config.FORECAST_MODELS:
        wind = newest_usable(meteo.archived_runs(name, start, end), test)
        cards.append(score(features.with_wind(test, wind),
                           f"{name} forecast ({wind.age_hours.min():.0f}-{wind.age_hours.max():.0f} h old)"))
        errors.append(forecast_error(table, wind, name))
    day_old = meteo.previous_day(start, end)
    cards.append(score(features.with_wind(test, day_old), "forecast made 1 day earlier"))
    errors.append(forecast_error(table, day_old, "1 day earlier"))

    pd.set_option("display.width", 220)
    print(f"\n{h}-HOURS-AHEAD WARNINGS on unseen weeks, by the wind the model was given:\n")
    print(pd.DataFrame(cards).to_string(index=False))
    print("\nHow close each forecast was to the wind Open-Meteo reported later:\n")
    print(pd.DataFrame(errors).to_string(index=False))
    storage.save_result("forecast_test.csv", pd.DataFrame(cards))
