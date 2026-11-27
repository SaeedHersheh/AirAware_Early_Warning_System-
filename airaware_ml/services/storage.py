"""Storage — every file the project reads or writes goes through here.

Pipelines never build paths themselves, so if a file moves only this changes.
"""
import json

import joblib
import pandas as pd

import config


def save_readings(df: pd.DataFrame) -> None:
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(config.READINGS_FILE, index=False, encoding="utf-8")


def load_readings() -> pd.DataFrame:
    if not config.READINGS_FILE.exists():
        raise FileNotFoundError("No data yet. Run:  python run.py fetch")
    df = pd.read_csv(config.READINGS_FILE)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(config.TIMEZONE)
    return df


def save_model(model, hours_ahead: int, kind: str = "warning") -> None:
    """kind: "warning" (the Hijjawi model) or "network" (one model for every sensor)."""
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, config.MODELS_DIR / f"{kind}_{hours_ahead}h.joblib", compress=3)


def load_model(hours_ahead: int, kind: str = "warning"):
    path = config.MODELS_DIR / f"{kind}_{hours_ahead}h.joblib"
    return joblib.load(path) if path.exists() else None


def save_object(name: str, obj) -> None:
    """Any other trained object (e.g. the pattern finder) -> models/<name>.joblib."""
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(obj, config.MODELS_DIR / f"{name}.joblib", compress=3)


def load_object(name: str):
    path = config.MODELS_DIR / f"{name}.joblib"
    return joblib.load(path) if path.exists() else None


def load_outdoor_weather(sensor_ids: list) -> pd.DataFrame:
    """Outdoor humidity (%), temperature (deg C) and mixing height (m: how high the air can
    rise and spread; low at night = air trapped near the ground) per sensor per hour, from
    Open-Meteo's history at each sensor's position (data/openmeteo_weather/sensor_<id>.json)."""
    frames = []
    for sensor_id in sensor_ids:
        path = config.DATA_DIR / "openmeteo_weather" / f"sensor_{sensor_id}.json"
        hourly = json.loads(path.read_text())["hourly"]
        frames.append(pd.DataFrame({
            "sensor_id": sensor_id,
            "hour_utc": pd.to_datetime(hourly["time"], utc=True),
            "humidity": hourly["relative_humidity_2m"],
            "temperature": hourly["temperature_2m"],
            "mixing_height": hourly["boundary_layer_height"],
        }))
    return pd.concat(frames, ignore_index=True).dropna()


def save_card(card: dict, text: str) -> None:
    """A sensor's pattern card -> results/pattern_cards/sensor_<id>.json and .txt"""
    folder = config.RESULTS_DIR / "pattern_cards"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"sensor_{card['sensor_id']}.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    (folder / f"sensor_{card['sensor_id']}.txt").write_text(text, encoding="utf-8")


def load_card(sensor_id: int):
    path = config.RESULTS_DIR / "pattern_cards" / f"sensor_{sensor_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_stations() -> pd.DataFrame:
    """Sensor list with corrected coordinates (data/stations.csv)."""
    return pd.read_csv(config.DATA_DIR / "stations.csv")


def load_result(name: str):
    path = config.RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def save_result(name: str, data) -> None:
    """Write a result: a DataFrame becomes CSV, anything else JSON."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    path = config.RESULTS_DIR / name
    if isinstance(data, pd.DataFrame):
        data.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def write_page(name: str, template: str, values: dict) -> None:
    """Fill a template from templates/ ({{NAME}} placeholders) and save it to results/."""
    page = (config.TEMPLATES_DIR / template).read_text(encoding="utf-8")
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", json.dumps(value, separators=(",", ":")))
    (config.RESULTS_DIR / name).write_text(page, encoding="utf-8")
