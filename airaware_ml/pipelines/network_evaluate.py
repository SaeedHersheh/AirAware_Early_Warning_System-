"""network-evaluate — PART 2 tested honestly: ONE model for every sensor, 3 hours ahead.

Test 1, unseen weeks: train on every sensor's hours before TEST_FROM, test on the
weeks after (never seen). Part 1's pattern is also learned from the training
hours only. Scored per sensor and for the whole network, against "stays as now".

Test 2, unseen sensors: for each sensor, train on all the OTHER sensors and test
on this one, with no pattern (a new sensor has no wind history yet; it still needs
five days of readings for its own normal). Shows whether the model learned a general rule or just memorised places.

Writes results/network_evaluation.csv and results/network_unseen_sensors.csv.
"""
import pandas as pd

import config
from airaware_ml.core import network
from airaware_ml.model.evaluation import baseline, scorecard
from airaware_ml.model.warning_model import WarningModel
from airaware_ml.services import storage

MIN_TEST_HIGH = 10      # a sensor needs this many high test hours for its score to mean much


def _score(rows, warning, label):
    return scorecard(warning, rows["actual"], rows["level_now"], label)


def per_sensor(test: pd.DataFrame, warning, names: pd.Series) -> list:
    out = []
    test = test.assign(w=warning)
    for sid, g in test.groupby("sensor_id"):
        m, b = _score(g, g["w"], "model"), _score(g, baseline(g), "as now")
        out.append({"sensor": names[sid], "test hours": len(g), "high hours": int((g.actual == 2).sum()),
                    "high caught": m["high hours caught"], "red right": m["red warnings right"],
                    "spells warned": m["dirty spells warned"], "F1": m["F1"],
                    "as-now F1": b["F1"], "gain": round(m["F1"] - b["F1"], 2)})
    return out


def run() -> None:
    h = config.WARN_HOURS_AHEAD
    cut = pd.Timestamp(config.TEST_FROM, tz=config.TIMEZONE)
    tabs = network.tables(storage.load_readings())
    names = network.stations().set_index("sensor_id")["name"]
    rows = network.rows(tabs, h)
    train, test = rows[rows["target"] < cut], rows[rows["target"] >= cut]

    # Test 1 — unseen weeks, every sensor, one model
    look = network.learn_pattern(tabs, before=cut)
    train1, test1 = network.add_pattern(train, look), network.add_pattern(test, look)
    model = WarningModel(h, network.NETWORK_FEATURES, network.NETWORK_FOREST).fit(train1)
    pred = model.predict(test1)
    whole = [_score(test1, pred["warning"], "network model, all sensors"),
             _score(test1, baseline(test1), "stays as now, all sensors")]
    print(f"Test 1 - unseen weeks ({config.TEST_FROM} on), one model, {h} h ahead, {test1.sensor_id.nunique()} sensors\n")
    print(pd.DataFrame(whole).to_string(index=False))
    sensors = pd.DataFrame(per_sensor(test1, pred["warning"].to_numpy(), names))
    print("\nPer sensor:\n" + sensors.to_string(index=False))
    print(f"\nCut-offs: red >= {model.red_cutoff}, yellow >= {model.yellow_cutoff}")
    print("What the network model relies on most:\n" + model.importance().round(3).to_string())

    # Test 2 — unseen sensors, no pattern
    unseen = []
    for sid in sorted(test.sensor_id.unique()):
        held = test[test.sensor_id == sid]
        if (held.actual == 2).sum() < MIN_TEST_HIGH:
            continue
        m2 = WarningModel(h, network.NEW_SENSOR_FEATURES, network.NETWORK_FOREST).fit(train[train.sensor_id != sid])
        w = m2.predict(held)["warning"]
        a, b = _score(held, w, "model"), _score(held, baseline(held), "as now")
        unseen.append({"sensor (never seen)": names[sid], "high hours": int((held.actual == 2).sum()),
                       "high caught": a["high hours caught"], "red right": a["red warnings right"],
                       "F1": a["F1"], "as-now F1": b["F1"], "gain": round(a["F1"] - b["F1"], 2)})
        print(f"  unseen {names[sid]:24s} F1 {a['F1']:.2f} vs as-now {b['F1']:.2f}")
    unseen = pd.DataFrame(unseen)
    print("\nTest 2 - sensors the model never saw (no pattern):\n" + unseen.to_string(index=False))

    storage.save_result("network_evaluation.csv", pd.concat([pd.DataFrame(whole).assign(sensor="ALL"), sensors]))
    storage.save_result("network_unseen_sensors.csv", unseen)
    storage.save_result("network_test_predictions.csv",
                        test1[["sensor_id", "target", "actual", "level_now"]].join(pred).reset_index())
