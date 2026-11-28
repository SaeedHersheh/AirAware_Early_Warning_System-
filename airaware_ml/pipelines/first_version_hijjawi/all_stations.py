"""all-stations — run the Hijjawi method on every AirAware sensor.

For each sensor:
  - neighbours = the other sensors in the same city (Jenin has only two, so its
    comparison is one-to-one and weaker)
  - the same levels, the same 3-hours-ahead model, the same split (train before
    TEST_FROM, test after) and the same "stays as now" baseline
  - is there a local, wind-driven effect? At night in slow wind (<= 2 m/s):
    share of hours raised or high when the wind comes from a nearby source
    (within 3 km, +-40 deg) versus from anywhere else
Writes results/all_stations.csv.
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import features, hourly
from airaware_ml.model.evaluation import baseline, scorecard
from airaware_ml.model.warning_model import WarningModel
from airaware_ml.pipelines.first_version_hijjawi.evaluate import split
from airaware_ml.services import storage

SOURCE_KM, HALF_WIDTH = 3.0, 40
EMITTERS = ["Industrial zone", "Manufacturing", "Quarry", "Stone", "rusher", "Dump / landfill",
            "Solid waste", "Oil", "olive mill", "Energy"]


def stations() -> pd.DataFrame:
    s = pd.read_csv(config.DATA_DIR / "stations.csv")
    return s[~s["sensor_id"].isin(config.EXCLUDED_SENSORS)]


def nearby_sources(sid: int) -> pd.DataFrame:
    p = pd.read_csv(config.DATA_DIR / "source_station_pairs.csv")
    return p[(p.sensor_id == sid) & (p.km <= SOURCE_KM) & p.source_type.apply(lambda t: any(e in str(t) for e in EMITTERS))]


def source_side_effect(table: pd.DataFrame, directions: np.ndarray) -> dict:
    calm = table[table["night"] & (table["speed"] <= 2)]
    if len(directions) == 0 or calm.empty:
        return {"night slow hours": len(calm), "from sources": 0, "raised/high from sources": None,
                "raised/high otherwise": None}
    off = np.abs((calm["wind_from"].to_numpy()[:, None] - directions[None, :] + 180) % 360 - 180).min(axis=1)
    side = off <= HALF_WIDTH
    share = lambda m: round(float((calm["level"][m] >= 1).mean()), 2) if m.sum() >= 10 else None
    return {"night slow hours": len(calm), "from sources": int(side.sum()),
            "raised/high from sources": share(side), "raised/high otherwise": share(~side)}


def run() -> None:
    readings = storage.load_readings()
    st = stations()
    rows = []
    for _, s in st.iterrows():
        neighbours = st[(st.city == s.city) & (st.sensor_id != s.sensor_id)].sensor_id.tolist()
        table = hourly.build(readings, s.sensor_id, neighbours)
        src = nearby_sources(s.sensor_id)
        row = {"sensor_id": s.sensor_id, "station": s["name"], "city": s.city, "neighbours": len(neighbours),
               "hours": len(table), "sources within 3 km": len(src),
               "nearest source km": round(src.km.min(), 2) if len(src) else None,
               "high share (all)": round(float((table.level == 2).mean()), 2) if len(table) else None}
        row.update(source_side_effect(table, src.wind_from_needed.to_numpy(float)))
        train, test = split(features.warning_rows(table, config.WARN_HOURS_AHEAD))
        if len(train) < 300 or len(test) < 100 or train.actual.eq(2).sum() < 20:
            row["note"] = "too little data to train/test"
            rows.append(row); print(f"{s['name']:24} skipped: too little data"); continue
        model = WarningModel(config.WARN_HOURS_AHEAD).fit(train)
        m = scorecard(model.predict(test)["warning"], test.actual, test.level_now, "model")
        b = scorecard(baseline(test), test.actual, test.level_now, "as now")
        row.update({"test hours": len(test), "test high hours": int((test.actual == 2).sum()),
                    "model high caught": m["high hours caught"], "model red right": m["red warnings right"],
                    "model spells warned": m["dirty spells warned"], "model F1": m["F1"],
                    "as-now high caught": b["high hours caught"], "as-now F1": b["F1"],
                    "F1 gain": round(m["F1"] - b["F1"], 2),
                    "top importance": model.importance().index[0]})
        rows.append(row)
        print(f"{s['name']:24} F1 {m['F1']:.2f} vs as-now {b['F1']:.2f}  | high caught {m['high hours caught']}, "
              f"red right {m['red warnings right']}")
    out = pd.DataFrame(rows)
    storage.save_result("all_stations.csv", out)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n" + out.to_string(index=False))
