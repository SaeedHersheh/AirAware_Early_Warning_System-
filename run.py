"""AirAware ML — one entry point for everything.

    python run.py fetch           download all AirAware history
    python run.py evaluate        honest test on the last 4 weeks + replay page
    python run.py forecast-test   same test with real archived Open-Meteo forecasts
    python run.py train           train the live models on all history
    python run.py warn            live warning for the next 6 hours
    python run.py all-stations    the same method tested on every AirAware sensor
    python run.py wind-directions which wind direction is worst, learned at every sensor (parallel)

  The network model (ONE model for every sensor):
    python run.py network-patterns  Part 1: dirty wind directions + possible sources, every sensor
    python run.py network-evaluate  Part 2 tested: unseen weeks and unseen sensors
    python run.py network-train     Part 2 trained on all history -> models/network_<h>h.joblib
    python run.py network-warn      live warnings for every sensor -> results/network.html

  The pattern finder (which factors drive PM2.5 at each sensor, and how much):
    python run.py pattern-finder    learn, check on unseen weeks, weigh every factor, luck test
    python run.py predictor-test    the predictor (reads each sensor's card) tested on unseen moments
    python run.py fine-test         the same weekly test with a moment every 60, 30 and 15 minutes
    python run.py corrector-test    "formula x correction": dirty-nights test + weekly test
    python run.py formula-model-test  choose the best corrector on early weeks, then one sealed final test
    python run.py analog-test       the analog model ("most similar past evenings", card-guided)
    python run.py final-test        the final system (corrector + analog + CAMS), learn 80 % / test 20 %
    python run.py quarter-test      quarters of the day (00-06, 06-12, 12-18, 18-24), updated every hour
    python run.py two-warnings-test  THE MAIN SYSTEM: spike (next 3 h) + exposure (6-h average) warnings, scored on Nov and Oct
    python run.py update-weather    download the outdoor weather history again, up to today
    python run.py quarter-day-test 2026-11-27   replay one day hour by hour (learned on everything before it)
    python run.py quarter-swap-test  the quarter forecaster tested on October instead (learned on the rest)
    python run.py quarter15-test    quarters on 15-minute detail: worst half hour, updates every 15 min
    python run.py quarter-levels-test  the same without the hard 35 line: chances, watch/warning, calm switching

Typical order the first time: fetch -> evaluate -> forecast-test -> train -> warn
"""
import argparse
import logging
import sys

# The MAIN commands live in pipelines/ itself; older work is grouped by purpose in sub-folders
# (see pipelines/README.md).
from airaware_ml.pipelines import (fetch, pattern_finder, quarter_day_test, quarter_swap_test, quarter_test,
                                   two_warnings_test, update_weather)
from airaware_ml.pipelines.experiments_dropped import fine_test, quarter15_test, quarter_levels_test
from airaware_ml.pipelines.first_version_hijjawi import (all_stations, evaluate, forecast_test, train, warn,
                                                         wind_directions)
from airaware_ml.pipelines.model_building_steps import (analog_test, corrector_test, final_test,
                                                        formula_model_test, predictor_test)
from airaware_ml.pipelines.network_model import network_evaluate, network_patterns, network_train, network_warn

COMMANDS = {"fetch": fetch.run, "evaluate": evaluate.run, "forecast-test": forecast_test.run,
            "train": train.run, "warn": warn.run, "all-stations": all_stations.run,
            "wind-directions": wind_directions.run,
            "network-patterns": network_patterns.run, "network-evaluate": network_evaluate.run,
            "network-train": network_train.run, "network-warn": network_warn.run,
            "pattern-finder": pattern_finder.run, "predictor-test": predictor_test.run,
            "fine-test": fine_test.run, "corrector-test": corrector_test.run,
            "formula-model-test": formula_model_test.run, "analog-test": analog_test.run,
            "final-test": final_test.run, "quarter-test": quarter_test.run,
            "quarter-levels-test": quarter_levels_test.run,
            "quarter15-test": quarter15_test.run,
            "quarter-swap-test": quarter_swap_test.run,
            "quarter-day-test": quarter_day_test.run, "update-weather": update_weather.run,
            "two-warnings-test": two_warnings_test.run}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("extra", nargs="*")             # e.g. the day for quarter-day-test
    COMMANDS[parser.parse_args().command]()


if __name__ == "__main__":
    main()
