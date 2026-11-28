# AirAware: every function, what it takes and gives back, where it reads and saves

One file for the whole model. For each function: **takes**, **gives back**, **reads from disk**, **saves to disk**.
Units: PM2.5 in µg/m³ (`pm`, `pm_now`, `pm_later`), wind speed in m/s, humidity in %, temperature in °C, mixing height in m, "push" in %.

---

## Part A. The data: the tables the functions pass around

### A1. Raw readings (`data/readings.csv`, read by `storage.load_readings`)
One row per 15-minute reading per station.

| Column | Type | Meaning |
|---|---|---|
| `sensor_id` | int | station id (1, 5, 10, ...) |
| `ts` | datetime with timezone | time of the reading |
| `pm25` | float | PM2.5, µg/m³ |
| `wind_speed` | float | wind speed (km/h until 2026-09-08 13:00 UTC, m/s after) |
| `wind_direction` | float | degrees, where the wind comes from |
| (other) | float | inside-box temperature and humidity (not used by the model) |

### A2. Stations (`data/stations.csv`, read by `load_stations`)
| Column | Meaning |
|---|---|
| `sensor_id` | station id |
| `name` | e.g. "ANNU Hijjawi" |
| `city` | e.g. "Nablus" |
| `latitude`, `longitude` | position |

### A3. Outdoor weather (`data/openmeteo_weather/sensor_<id>.json`, read by `load_outdoor_weather`)
JSON with an `hourly` block: `time`, `relative_humidity_2m`, `temperature_2m`, `dew_point_2m`, `wind_speed_10m`, `boundary_layer_height`. Turned into a table with: `sensor_id`, `hour_utc`, `humidity`, `temperature`, `mixing_height`.

### A4. Hourly table (from `core/factors.py`, `build`)
One row per sensor per clock hour (an hour needs at least 2 of its 4 readings).

| Column | Meaning |
|---|---|
| `sensor_id`, `hour_utc` | which sensor, which hour (UTC) |
| `local` | the same hour in Palestine time |
| `pm` | the hour's average PM2.5 |
| `speed` | average wind speed (m/s, unit fixed) |
| `wind_from` | average wind direction (degrees, from the arrow average) |
| `hour`, `part` | hour of day, and `day` / `night` |
| `hr_sin`, `hr_cos` | the hour as a clock circle |
| `wd_sin`, `wd_cos` | the wind direction as a compass circle |
| `day_of_year` | 1 to 366 |
| `humidity`, `temperature`, `mixing_height` | outdoor weather, from A3 |

Added later (by `with_outside_data`, in `pipelines/shared.py`): `cams_pm25`, `cams_dust` (CAMS air model) and `temp_925` (temperature about 750 m up).

### A5. Pattern-finder table (input to `PatternFinder`)
The hourly table with the six factor columns: `time of day` (hour), `season` (day of year), `wind direction` (compass circle), `wind speed`, `humidity`, `temperature`, plus `sensor_id` and `pm`.

### A6. Pushes table (output of `PatternFinder.weigh`)
One row per hour, same index as the input:

| Column | Meaning |
|---|---|
| `ordinary` | the sensor's ordinary level (µg/m³) |
| `push <factor>` ×6 | each factor's push in µg/m³ |
| `push% <factor>` ×6 | the same push as % of `ordinary` |
| `expected` | the model's answer = `ordinary` + all pushes |

### A7. Predictor table (input to the corrector and the analog, from `core/predictor_table.build`)
One row per sensor per moment (`issued`), for one distance `ahead` (1–6 h).

| Column group | Columns | Meaning |
|---|---|---|
| Identity | `sensor_id`, `issued_utc`, `issued` | which sensor, when the check is (UTC and local) |
| Now | `pm_now`, `pm_1h_ago`, `pm_3h_ago`, `avg_24h`, `avg_3d` | PM2.5 now and before |
| Comparisons | `now_vs_3d`, `now_vs_24h`, `now_vs_day`, `change_1h`, `change_3h` | ratios: now ÷ usual |
| Others | `others_now`, `others_vs_usual`, `upwind_dirty` | other sensors, and dirty sensors the wind comes from |
| Card (target hour) | `card wind direction`, `card wind speed`, `card humidity`, `card time of day`, `card total` | pattern pushes in % |
| Lid | `mixing_later`, `mixing_change`, `calm_hours_6h`, `ventilation`, `temp_drop`, `inversion` | night lid and weather clues |
| CAMS | `cams_change`, `cams_dust` | regional haze and dust |
| Timing | `target_hour` | hour being guessed |
| Answer | `pm_later` (real PM2.5 at the target), `orange` (real ≥ 35), `rise_pct` | what must be learned |

### A8. Formula table (`Corrector.formula` output)
A column of numbers: the formula guess per row (µg/m³).

### A9. Analog feature table (`AnalogModel._features` output)
8 columns: `card time of day`, `card wind direction`, `card wind speed`, `card humidity` (card pushes, %), and `mixing` (log of mixing height), `climbing` (log of 1-hour change), `dirty_week` (log of now vs 3 days), `others` (log of others vs usual).

### A10. Guess table (`QuarterForecaster.guesses` output)
One row per sensor, per newest hour, per distance:

| Column | Meaning |
|---|---|
| `sensor_id` | sensor |
| `from_utc` | newest hour used |
| `pm_now` | that hour's PM2.5 |
| `ahead` | hours ahead (1–6) |
| `target_utc` | hour being guessed |
| `guess` | combined guess (√(corrector × analog)) |
| `corrector`, `analog`, `formula` | the three parts |
| `card_dir`, `card_speed`, `card_hum` | card pushes for the target hour |
| `pm_later` | real PM2.5 at the target hour (testing only) |

### A11. Updates table (`updates` output)
One row per sensor, per check (`made_at`), per quarter:

| Column | Meaning |
|---|---|
| `sensor_id`, `made_at`, `quarter` | keys |
| `pm_now` | newest hour's PM2.5 |
| `hours_left` | how many hours of the quarter are still to come |
| `guess_max` | highest guess among them |
| `truth_max` | highest real value among them (testing) |
| `first` | True at the quarter's first check |
| `clean_now` | True if `pm_now` < 35 |
| `warn` | `guess_max` ≥ 35 |
| `dirty` | `truth_max` ≥ 35 (testing) |

### A12. Spike and exposure tables (`two_warnings.py`)
- **Spike:** `sensor_id`, `made_at`, `pm_now`, `spike_peak` (highest of the next 3 guesses), `spike_hour`, `spike` (≥ 35), `already_bad`, `real_peak`, `real_spike` (testing).
- **Exposure:** `sensor_id`, `made_at`, `quarter`, `hours_measured` (0–5), `exposure_avg` (the 6-hour estimate), `exposure` (≥ 30), `copy_avg`, `real_avg`, `real_exposure` (testing).

### A13. Card (dictionary, `make_card` output, saved as JSON)
```
sensor_id, name, city
data: hours, from, to, average_pm25, ordinary_level
weights: all / day / night → factor → push_pct, share_pct
ranges: factor → range → push_pct, hours
trust: factor → verdict ("real", "weak", "not shown", "not proven")
```

---

## Part B. The functions, one by one

### B1. `airaware_ml/model/pattern_finder.py`

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `PatternFinder.__init__(settings, leave_out)` | settings dict, optional factor to drop | an empty finder | – | – |
| `PatternFinder.inputs` | (property) | list of input column names | – | – |
| `PatternFinder.fit(table)` | A5 table | the trained finder; `model` = gradient-boosted trees (300 trees) on log(PM2.5); `ordinary_hours` = 40 random hours per sensor | – | in memory |
| `PatternFinder.expect(table)` | rows with input columns | PM2.5 array (µg/m³) = exp(model) | – | – |
| `PatternFinder.weigh(hours)` | A4/A5 table | A6 pushes table | – | – |
| `PatternFinder._weigh_one_sensor(id, rows)` | one sensor's rows | pushes for those rows | – | – |
| `PatternFinder._answer_with(id, rows, on)` | rows, which factors stay on | one answer per hour | – | – |
| `profile(table, pushes)` | hours + pushes | table: sensor, period (all/day/night), average, factor size, %, share, heaviest factor | – | – |
| `shapes(table, pushes)` | hours + pushes | table: factor, range (hour, week, humidity band…), average push, hours | – | – |

Saved by `pattern_finder.py` (the pipeline, not the model): `storage.save_card` (cards), `storage.save_object("pattern_finder")` (the trained finder), `save_result` (CSV tables).

### B2. `pattern_cards.py`

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `make_card(sensor, profile, shapes, table, trust)` | a station row, the profile, shapes, hours, the verdicts | the card dictionary (A13) | – | – |
| `highlights(patterns)` | the ranges | a short list of strong facts (ranges with ≥ 30 hours) | – | – |
| `card_text(card)` | the card dictionary | a readable string | – | – |

Saved (by the pipeline): `results/pattern_cards/sensor_<id>.json` and `.txt`, through `storage.save_card`.

### B3. `corrector.py`

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `Corrector.__init__(options…)` | on/off switches, bags, extra columns | an untrained corrector; builds the input list | – | – |
| `Corrector.formula(table)` | A7 table + learned `usual` | A8 formula numbers | `usual` (in memory) | – |
| `Corrector.fit(table)` | A7 learning table | trained corrector: `usual` (median PM by sensor and clock hour), `hold_back`, `smear`, `models` (5 tree sets) | – | in memory |
| `Corrector.predict(table)` | A7 rows | table: `formula`, `correction`, `expected`, `warn`, `warn formula` | – | – |
| `Corrector._target(table)` | `pm_later`, `formula` | ln(real ÷ formula) per row (what the trees learn) | – | – |
| `Corrector._weights(table)` | `orange`, `formula` | one weight per row (dirty × 3) | – | – |
| `Corrector._learn(table)` | learning table | list of trained tree models (1 or 5) | – | – |
| `Corrector._fair_corrections(table)` | learning table | one held-out correction per row (4 day groups) | – | – |

### B4. `analog.py`

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `AnalogModel.__init__(k)` | k = 25 | empty memory | – | – |
| `AnalogModel._features(table)` | A7 rows | A9 feature table (8 columns) | – | – |
| `AnalogModel._scaled(features, sensor)` | A9 table, sensor id | numeric array, weighted by the sensor's card | `weights`, `scale` | – |
| `AnalogModel.fit(table)` | A7 rows (main sensors) | trained: `memory` (per sensor: scaled features, hour, day, growth = ln(later ÷ now)), `weights`, `scale`, `line` | – | in memory |
| `AnalogModel.predict(table)` | A7 rows | table: `chance`, `expected`, `growth_pct`, `analogs`, `warn` | `memory`, `line` | – |
| `AnalogModel._answer(table, same_table)` | rows | the same table as `predict` (25 nearest, weighted by 1/(distance + 0.5)) | `memory` | – |

### B5. `warning_system.py`

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `WarningSystem.__init__(physics, extra)` | options | a corrector and an analog | – | – |
| `WarningSystem.fit(table, main_sensors)` | A7 table; list of main sensor ids | trained: corrector (all sensors), analog (main sensors only) | – | in memory |
| `WarningSystem.predict(table)` | A7 rows | table: `corrector`, `analog`, `formula`, `combined` = √(corrector × analog) | – | – |
| `carry_recent_error(check, guess)` | checked rows, guesses | nudged guesses (strength 0 = no change) | – | – |
| `level_of(expected)` | one number | "warning" (≥ 35), "watch" (≥ 28), "none" | – | – |
| `reasons(row)` | one row with card and CAMS values | English and Arabic reason text | – | – |
| `message(row, sensor_name)` | one row (`expected`, `pm_now`, card, time) | `{level, english, arabic}` or `{}` | – | – |

### B6. `quarter_forecaster.py`

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `quarter_of(local)` | local times | the start of each 6-hour block (00, 06, 12, 18) | – | – |
| `QuarterForecaster.__init__(extra)` | extra column names | empty forecaster | – | – |
| `QuarterForecaster.fit(tables, main_sensors)` | dict: distance → A7 table | six trained `WarningSystem`s (one per distance) | – | in memory |
| `QuarterForecaster.guesses(tables)` | dict: distance → A7 check table | A10 guess table (all distances, all checks) | the trained systems | – |
| `updates(guesses, nudge)` | A10 table | two tables: per-hour guesses, and A11 updates | – | – |

Saved by the test scripts: the A10 table to `results/quarter_test_parts/*.pkl` (`quarter_test.py`), `results/quarter_swap_test` (October), and `results/day_parts/day_<date>.pkl` (`quarter_day_test.py`).

### B7. `two_warnings.py`

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `_local(t)` | UTC times | Palestine times | – | – |
| `spike(guesses)` | A10 table | A12 spike table (one row per sensor per check) | – | – |
| `exposure(guesses)` | A10 table (+ real readings already passed) | A12 exposure table (one row per sensor, check, quarter) | – | – |
| `message(sensor, made_at, spike_row, exposure_row)` | the two rows | `{english, arabic}` or `{}` | – | – |

Saved by `two_warnings_test.py`: `results/two_warnings_test.csv`, `results/two_warnings_messages.csv`. Saved by `checks/day_two_warnings.py`: `results/day_<date>_two_warnings.xlsx`.

### B8. `warning_levels.py` (dropped experiment)

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `WarningLevels.__init__(early_right)` | optional target | empty levels | – | – |
| `WarningLevels.fit(tune_hours, tune_updates)` | A10 and A11 tables from the tuning weeks | the warning and watch lines, the sorted errors per distance | – | in memory |
| `WarningLevels.hour_chance(hours)` | A10 table | chance per row | `errors` | – |
| `WarningLevels.quarter_chance(hours, updates)` | A10 and A11 | chance per check | `errors` | – |
| `WarningLevels.peak_range(hours, updates)` | A10 and A11 | low and high range per check | `errors` | – |
| `WarningLevels.levels(hours, updates, calm)` | A10 and A11 | level (none / watch / warning) per check | lines | – |

### B9. `warning_model.py` (older, first Hijjawi version)

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `WarningModel.__init__(hours_ahead, features, forest)` | settings | untrained model | – | – |
| `WarningModel.fit(rows)` | Hijjawi rows with features and answers | two trained random forests (`high`, `raised or high`) | – | in memory |
| `WarningModel.predict(rows)` | rows | `chance_high`, `chance_raised_or_high`, yes/no | forests | – |
| `WarningModel.importance()` | – | features ranked by importance | forests | – |
| `WarningModel.inputs()` | – | list of input columns | – | – |
| `WarningModel._forest()` | – | a new random forest | – | – |
| `WarningModel._learn_cutoff(rows, answer)` | rows, answers | the best cut-off (F1) | – | – |
| `_best_f1_cutoff(chance, answer)` | chances, true answers | the best cut-off between 0.05 and 0.95 | – | – |

### B10. `predictor.py` (older first predictor)

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `inputs()` | – | list of input columns | – | – |
| `time_keys(table)` | a table | the hour and day columns | – | – |
| `add_clock(table)` | a table with `hour` | adds `hour_sin`, `hour_cos` (clock circle) | – | – |
| `Predictor.__init__(columns)` | column list | untrained | – | – |
| `Predictor._prepare(table)` | A7 table | cleaned table with clock columns | – | – |
| `Predictor.fit(table)` | A7 table | trained model and cut-off | – | in memory |
| `Predictor._learn(table)` | table | trained trees | – | – |
| `Predictor._fair_guesses(table)` | table | honest guesses per past day | – | – |
| `Predictor.predict(table)` | A7 rows | expected PM2.5 and warnings | – | – |

### B11. `evaluation.py` (older scoring helpers)

| Function | Takes | Gives back | Reads | Saves |
|---|---|---|---|---|
| `scorecard(warning, actual, level_now, label)` | warnings, real answers, current levels | dictionary of hits, misses, false alarms and scores | – | – |
| `baseline(rows)` | rows with current PM2.5 | the "copy the current reading" guess | – | – |

### B12. `__init__.py`
Empty. Marks the folder as a package. Nothing to read or save.

---

## Part C. Everything that reads or saves files (the whole project)

### C1. Reads (from `services/storage.py`)
| Function | Reads | Structure |
|---|---|---|
| `load_readings()` | `data/readings.csv` | A1 |
| `load_stations()` | `data/stations.csv` | A2 |
| `load_outdoor_weather(ids)` | `data/openmeteo_weather/sensor_<id>.json` | A3 |
| `load_card(id)` | `results/pattern_cards/sensor_<id>.json` | A13 |
| `load_object(name)` | `models/<name>.joblib` | trained object (e.g. `pattern_finder`) |
| `load_model(hours, kind)` | `models/<kind>_<h>h.joblib` | trained network model |
| `load_result(name)` | `results/<name>` (CSV) | the table saved earlier |

### C2. Saves (from `services/storage.py`)
| Function | Writes | Structure |
|---|---|---|
| `save_readings(df)` | `data/readings.csv` | A1 (by `fetch.py`) |
| `save_card(card, text)` | `results/pattern_cards/sensor_<id>.json` and `.txt` | A13 and text |
| `save_object(name, obj)` | `models/<name>.joblib` (compressed) | the trained object |
| `save_model(model, hours, kind)` | `models/<kind>_<h>h.joblib` | the network model |
| `save_result(name, data)` | `results/<name>`: CSV if a table, JSON if a dictionary | any table |
| `write_page(name, template, values)` | `results/<name>` (an HTML page) | the page |

### C3. What the test scripts save (the pipelines)
| Script | Saves | Structure |
|---|---|---|
| `pattern_finder.py` | cards, `models/pattern_finder.joblib`, `results/pattern_pushes.csv`, `pattern_check.csv` | A13, trained finder, A6 |
| `quarter_test.py` | `results/quarter_test_parts/v1_*.pkl`, `quarter_test.csv`, `quarter_updates.csv`, `quarter_examples.txt` | A10, scores, A11 |
| `quarter_swap_test.py` | `results/quarter_test_parts/swap_october.pkl` | A10 |
| `quarter_day_test.py` | `results/day_parts/day_<date>.pkl`, `day_<date>.csv/.txt` | A10, scores |
| `two_warnings_test.py` | `results/two_warnings_test.csv`, `two_warnings_messages.csv` | scores, messages |
| `update_weather.py` | `data/openmeteo_weather/sensor_<id>.json` (and `.bak`) | A3 |
| `fetch.py` | `data/readings.csv` | A1 |
| `export_dataset.py` | `AirAware_dataset_<date>.zip` with nine CSVs and a README | A1, A3, A4, A7, A10, messages |

---

## Part D. One picture of the data flow

```
readings.csv (A1) ──► hourly table (A4) ──► pattern finder (A5 → A6)
                                              │
                                              ├─► card JSON/TXT   results/pattern_cards/
                                              └─► finder.joblib   models/
hourly table + weather (A3) + card ──► predictor table (A7)
        │
        ├─► formula (A8)
        ├─► analog features (A9) ──► memory (in memory)
        │
        ├─► corrector + analog ──► WarningSystem ──► QuarterForecaster
        │                                              │
        │                                  guess table (A10) ──► results/*_parts/*.pkl
        │                                              │
        │                                  updates (A11)  ──► scores in results/*.csv
        │
        └─► spike + exposure (A12) ──► messages ──► results/two_warnings_messages.csv
```

**What is NOT saved:** the corrector's 5 tree sets, the analog memory and the warning systems. They're rebuilt from the readings each time a test runs. Only the pattern finder and the network model are saved as trained files.
