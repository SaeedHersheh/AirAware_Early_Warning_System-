# pipelines — what is where

Every file is one command: `python run.py <command>`. The **main system** is the files directly in
this folder. Older work is grouped by purpose in sub-folders (nothing was deleted; the commands
work exactly as before).

## Main system (this folder)
| File | Command | What it does |
|---|---|---|
| `fetch.py` | `fetch` | Download all AirAware readings into `data/readings.csv` |
| `update_weather.py` | `update-weather` | Download the outdoor weather up to today |
| `pattern_finder.py` | `pattern-finder` | Build the sensor **cards** (what pushes each sensor's PM2.5) |
| `quarter_test.py` | `quarter-test` | Quarter forecaster tested on **November** (creates the saved guesses) |
| `quarter_swap_test.py` | `quarter-swap-test` | The same tested on **October** (steadiness check) |
| `quarter_day_test.py` | `quarter-day-test 2026-11-27` | Replay **one day** as if live |
| `two_warnings_test.py` | `two-warnings-test` | Score the **two warnings**: spike (next 3 h >= 35) and exposure (6-h average >= 30) |
| `shared.py` | – | Helpers used by the files above |

## Sub-folders
| Folder | What it holds |
|---|---|
| `model_building_steps/` | The steps that built the model: first predictor, corrector, formula-model, analog, and the exact-hour final test (F1 0.50) |
| `experiments_dropped/` | Ideas we tested and decided not to use: soft warning lines, 15-minute detail, 15/30-minute steps |
| `first_version_hijjawi/` | The first version (one sensor, Hijjawi): honest test, real-forecast test, replay page, live warning, all-sensors, wind directions |
| `network_model/` | The "one model for every sensor" idea and its live page |
