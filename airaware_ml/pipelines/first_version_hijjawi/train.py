"""train — fit the live models on ALL history and save them to models/.

One model per horizon (1..6 hours ahead), so `run.py warn` only has to load
them instead of retraining every time it runs. Re-run after `fetch` to include
new data.
"""
import config
from airaware_ml.core import features, hourly
from airaware_ml.model.warning_model import WarningModel
from airaware_ml.services import storage


def train_all(table=None) -> None:
    table = hourly.build(storage.load_readings()) if table is None else table
    for h in config.LIVE_HOURS:
        model = WarningModel(h).fit(features.warning_rows(table, h))
        storage.save_model(model, h)
        print(f"  {h} h ahead: trained, red >= {model.red_cutoff}, yellow >= {model.yellow_cutoff}")


def run() -> None:
    print("Training live models on all history ...")
    train_all()
