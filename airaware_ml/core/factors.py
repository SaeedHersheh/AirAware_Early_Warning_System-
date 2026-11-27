"""STEP 1 of the pattern finder — the hourly table.

What goes in:
  * AirAware readings (every 15 minutes): PM2.5 and the wind at each sensor
  * Open-Meteo's OUTDOOR humidity and temperature at each sensor, every hour
    (outdoor, not the device's own: the device sits in a warm box, and live warnings
    will only have the outdoor forecast — so we learn from what we will have live)

What comes out: one row per sensor per hour, with the PM2.5 of that hour and the
six factors the pattern finder looks at:

  factor            columns          what it is
  ---------------   --------------   ------------------------------------------------
  time of day       hr_sin, hr_cos   the hour as a point on a clock face
                                     (so the model knows 23:00 and 00:00 are neighbours)
  season            day_of_year      1 = 1 January ... 365 = 31 December
  wind direction    wd_sin, wd_cos   where the wind blows FROM, as a point on a compass
                                     (so 350 and 10 degrees are neighbours)
  wind speed        speed            m/s
  humidity          humidity         %, outdoor
  temperature       temperature      deg C, outdoor
"""
import numpy as np
import pandas as pd

import config

# The six factors and the column(s) each one uses.
FACTORS = {
    "time of day": ["hr_sin", "hr_cos"],
    "season": ["day_of_year"],
    "wind direction": ["wd_sin", "wd_cos"],
    "wind speed": ["speed"],
    "humidity": ["humidity"],
    "temperature": ["temperature"],
}
FACTOR_COLUMNS = [column for columns in FACTORS.values() for column in columns]
DAY_HOURS = range(9, 18)   # 09:00-17:59 counts as day, the rest as night


def build(readings: pd.DataFrame, weather: pd.DataFrame, sensor_ids: list,
          start: str = config.PATTERN_START) -> pd.DataFrame:
    """readings: AirAware 15-minute readings.  weather: outdoor humidity/temperature per hour.
    start: first day to keep (the pattern finder: 1 Sep); None = each sensor from its first day.
    Returns one row per (sensor, hour)."""
    hours = hourly_pm_and_wind(readings, sensor_ids)
    table = hours.merge(weather, on=["sensor_id", "hour_utc"])   # keep hours that have both
    add_clock_and_compass(table)
    if start is not None:
        table = table[table["local"] >= pd.Timestamp(start, tz=config.TIMEZONE)]
    return table.reset_index(drop=True)


def hourly_pm_and_wind(readings: pd.DataFrame, sensor_ids: list) -> pd.DataFrame:
    """15-minute readings -> one row per sensor per hour: PM2.5, wind speed, wind direction."""
    r = readings[readings["sensor_id"].isin(sensor_ids)].copy()
    r = r[r["pm25"].between(0, 500)]                       # drop impossible PM2.5 values
    r = r.dropna(subset=["pm25", "wind_direction", "wind_speed"])
    r["hour_utc"] = r["ts"].dt.tz_convert("UTC").dt.floor("1h")

    # Fix the wind speed unit: AirAware stored it in km/h until WIND_KMH_UNTIL, m/s after.
    old = r["hour_utc"] <= pd.Timestamp(config.WIND_KMH_UNTIL, tz="UTC")
    r.loc[old, "wind_speed"] = r.loc[old, "wind_speed"] / 3.6

    # Wind direction cannot be averaged as a plain number (the average of 350 and 10
    # would be 180 = south, but both are north). So each direction is turned into an
    # arrow with an east part and a north part; the arrows are averaged instead.
    angle = np.deg2rad(r["wind_direction"])
    r["east"] = np.sin(angle)
    r["north"] = np.cos(angle)

    hours = r.groupby(["sensor_id", "hour_utc"]).agg(
        pm=("pm25", "mean"),
        readings=("pm25", "size"),
        speed=("wind_speed", "mean"),
        east=("east", "mean"),
        north=("north", "mean"),
    ).reset_index()
    hours = hours[hours["readings"] >= 2]                  # an hour needs 2 of its 4 readings
    hours["wind_from"] = np.rad2deg(np.arctan2(hours["east"], hours["north"])) % 360
    return hours.drop(columns=["readings", "east", "north"])


def add_clock_and_compass(table: pd.DataFrame) -> None:
    """Add the clock-face and compass columns, the day of the year, and day/night."""
    table["local"] = table["hour_utc"].dt.tz_convert(config.TIMEZONE)
    table["hour"] = table["local"].dt.hour
    table["part"] = np.where(table["hour"].isin(DAY_HOURS), "day", "night")

    clock = 2 * np.pi * table["hour"] / 24                 # hour -> angle on a clock face
    table["hr_sin"], table["hr_cos"] = np.sin(clock), np.cos(clock)

    compass = np.deg2rad(table["wind_from"])               # direction -> angle on a compass
    table["wd_sin"], table["wd_cos"] = np.sin(compass), np.cos(compass)

    table["day_of_year"] = table["local"].dt.dayofyear
