"""network-train — fit the ONE network model on ALL history of every sensor.

Part 1's pattern is learned from all hours and stored inside each model, so the
live warning uses exactly the pattern the model was trained with.
Saves models/network_<h>h.joblib for h = 1..6.
"""
import config
from airaware_ml.core import network
from airaware_ml.model.warning_model import WarningModel
from airaware_ml.services import storage


def train_all(tabs=None) -> None:
    tabs = network.tables(storage.load_readings()) if tabs is None else tabs
    look = network.learn_pattern(tabs)
    for h in config.LIVE_HOURS:
        rows = network.add_pattern(network.rows(tabs, h), look)
        model = WarningModel(h, network.NETWORK_FEATURES, network.NETWORK_FOREST).fit(rows)
        model.pattern = look
        storage.save_model(model, h, kind="network")
        print(f"  {h} h ahead: trained on {len(rows):,} sensor-hours from {rows.sensor_id.nunique()} sensors, "
              f"red >= {model.red_cutoff}, yellow >= {model.yellow_cutoff}")


def run() -> None:
    print("Training the network model on all history ...")
    train_all()
