"""evaluate — the honest test.

Train on everything before TEST_FROM, then warn on the weeks after it, which the
model never saw. Compares the model with "stays as it is now" for 1, 3 and 6
hours ahead, then builds the replay page for the main horizon.
"""
import pandas as pd

import config
from airaware_ml.core import features, hourly
from airaware_ml.model.evaluation import baseline, scorecard
from airaware_ml.model.warning_model import WarningModel
from airaware_ml.pipelines.first_version_hijjawi import replay
from airaware_ml.services import storage


def split(rows: pd.DataFrame):
    """Train: warnings about hours before TEST_FROM. Test: warnings about hours from TEST_FROM on."""
    cut = pd.Timestamp(config.TEST_FROM, tz=config.TIMEZONE)
    return rows[rows["target"] < cut], rows[rows["target"] >= cut]


def run() -> None:
    table = hourly.build(storage.load_readings())
    cards, main = [], None
    for h in (1, config.WARN_HOURS_AHEAD, 6):
        train, test = split(features.warning_rows(table, h))
        model = WarningModel(h).fit(train)
        pred = model.predict(test)
        cards.append(scorecard(pred["warning"], test["actual"], test["level_now"], f"model, {h} h ahead"))
        cards.append(scorecard(baseline(test), test["actual"], test["level_now"], f"stays as now, {h} h ahead"))
        if h == config.WARN_HOURS_AHEAD:
            main = (model, test.join(pred))

    print(f"Test period: {config.TEST_FROM} onward (never seen in training)\n")
    print(pd.DataFrame(cards).to_string(index=False))

    model, tested = main
    print(f"\nCut-offs learned on training data: red if chance_high >= {model.red_cutoff}, "
          f"yellow if chance_raised_or_high >= {model.yellow_cutoff}")
    print(f"\nWhat the {model.hours_ahead}-hours-ahead model relies on most:")
    print(model.importance().round(3).to_string())

    storage.save_result("evaluation.csv", pd.DataFrame(cards))
    storage.save_result("evaluation_predictions.csv", tested.reset_index())
    replay.build(table, tested, model)
