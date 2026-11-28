# AirAware model code: how each function works

**For presenting.** For every function in `airaware_ml/model/`:
- **Takes:** the inputs, with what they mean.
- **Steps:** what it does, in order.
- **Gives back:** the output.
- **Saved:** whether anything is written to disk.
- **Used by:** who calls it.

Units: PM2.5 in µg/m³. "Card push" = a percentage. "Log" = the natural log, so a log difference of 0.4 means ×1.5.

**Important fact:** the model code itself saves **nothing**. Only one function, in the pipeline (not the model), writes files: `storage.save_card`, called from `pattern_finder.py`. Everything else is kept in memory and saved by the test scripts into `results/`.

---

## 1. `pattern_finder.py`: what pushes the air up or down

### `PatternFinder.__init__(settings=None, leave_out=None)`
- **Takes:** `settings` (tree settings, default `config.PATTERN_MODEL`); `leave_out` (optional, one factor name to drop, used in tests).
- **Steps:** stores the settings, sets the model to empty, creates an empty dictionary for the ordinary hours.
- **Gives back:** an empty finder.
- **Saved:** no.
- **Used by:** `pattern_finder.py`, the test scripts.

### `PatternFinder.inputs` (property)
- **Takes:** the finder's `leave_out` setting.
- **Steps:** starts from the full list (sensor id + six factors) and removes the left-out factor.
- **Gives back:** the list of column names the trees read.
- **Saved:** no.

### `PatternFinder.fit(table)`
- **Takes:** `table`, one row per sensor per hour, with the six factor columns and `pm` (the hour's PM2.5).
- **Steps:**
  1. Takes the log of PM2.5 as the answer.
  2. Trains a gradient-boosting model (300 small trees) to predict that log from the inputs.
  3. For each sensor, picks 40 random hours (fixed seed 0) as its **ordinary hours**, and keeps their six factor values.
- **Gives back:** the finder itself, now trained.
- **Saved:** kept in memory only (`self.model`, `self.ordinary_hours`).
- **Used by:** `pattern_finder.py`, then `weigh` in every test.

### `PatternFinder.expect(table)`
- **Takes:** rows with the input columns.
- **Steps:** asks the trained trees for the log of PM2.5, then turns it back with `exp`.
- **Gives back:** an array of PM2.5 values in µg/m³.
- **Saved:** no.

### `PatternFinder.weigh(hours)`
- **Takes:** `hours`, the table of hours to explain.
- **Steps:** runs `_weigh_one_sensor` for each sensor and joins the results back in the original order.
- **Gives back:** a table with, per hour: `ordinary`, six `push <factor>` columns (µg/m³), six `push% <factor>` columns (% of ordinary), and `expected` (the model's answer).
- **Saved:** no. Saved later by `pattern_finder.py` into `results/`.
- **Used by:** `pattern_finder.py`, `quarter_test.py`, `quarter_day_test.py`, `two_warnings_test.py`, `checks/what_drives_the_guess.py`, `checks/export_dataset.py`.
- **Rule:** raises an error if a factor was left out. You can't split a model that's missing a factor.

### `PatternFinder._weigh_one_sensor(sensor_id, rows)`
- **Takes:** one sensor's id and its hours.
- **Steps:**
  1. **Asks the model for all 64 on/off combinations** of the six factors (2⁶). Each combination is a number; its bits say which factors are on.
  2. For each factor, takes its extra push in every combination where it's switched on, weighted by the share of orders it comes in (Shapley weights `before! × after! / 6!`), and adds them up.
  3. Turns each push into a percentage of the ordinary level.
  4. Sets `expected` to the answer with everything on.
- **Gives back:** the table for that sensor.
- **Saved:** no.
- **Check:** ordinary + all pushes = `expected`, exactly.

### `PatternFinder._answer_with(sensor_id, rows, on)`
- **Takes:** the sensor, the hours, and the list of factors that stay on.
- **Steps:**
  1. Pairs every hour with each of the 40 ordinary hours (so each hour is asked 40 times).
  2. For factors not in `on`, replaces the hour's value with the ordinary value.
  3. Asks the trees, then averages the 40 answers per hour.
- **Gives back:** one answer (µg/m³) per hour.
- **Saved:** no.

### `profile(table, pushes)`
- **Takes:** the hours and their pushes.
- **Steps:** for each sensor, for all hours, day and night separately: averages the size of each factor's push (both up and down count), gives each factor's share of the total, and names the heaviest factor.
- **Gives back:** one row per sensor and period, with `<factor> ug/m3`, `<factor> %`, `<factor> share`, and `heaviest`.
- **Saved:** no. Used by `make_card`.

### `shapes(table, pushes)`
- **Takes:** the hours and their pushes.
- **Steps:** for each factor, groups hours into value ranges: each hour of the day, each week of the year, each humidity band, each wind direction. Averages the push in each range.
- **Gives back:** one row per factor and range, with the average push in µg/m³ and %, and the number of hours.
- **Saved:** no. Used by `make_card`.

---

## 2. `pattern_cards.py`: one card per sensor

### `make_card(sensor, profile, shapes, table, trust)`
- **Takes:**
  - `sensor`: one station row (id, name, position);
  - `profile`, `shapes`: from above;
  - `table`: the sensor's hours;
  - `trust`: the results of the "is this factor real?" tests.
- **Steps:** collects the sensor's data (hours, dates, average PM2.5, ordinary level), its factor weights, the range pushes, and the verdict per factor.
- **Gives back:** a dictionary.
- **Saved:** not here. Returned to `pattern_finder.py`, which saves it.

### `highlights(patterns)`
- **Takes:** the patterns dictionary (the range pushes).
- **Steps:** finds the strongest ranges for each factor, skips ranges with fewer than 30 hours, and picks a short list of headline facts.
- **Gives back:** a small dictionary of headlines, for example "south-south-west +23%".
- **Saved:** no.

### `card_text(card)`
- **Takes:** the card dictionary.
- **Steps:** writes it as readable lines and rounds every percentage.
- **Gives back:** a string.
- **Saved:** not here. `pattern_finder.py` writes it to `results/pattern_cards/sensor_<id>.txt`.

**Where the card is saved:** `results/pattern_cards/sensor_<id>.json` (for the program) and `.txt` (for people), by `storage.save_card`.

---

## 3. `corrector.py`: the simple guess, then the learned fix

### `Corrector.__init__(unbiased, near_line, bags, mixing, cams, physics, extra)`
- **Takes:** on/off switches for each option, the number of bags (5 in the final system), and extra column names.
- **Steps:** builds the list of input columns: the core inputs, plus the lid, CAMS, physics clues or extras, depending on the switches. Sets the usual levels, the models and the two learned settings to empty or neutral.
- **Gives back:** an untrained corrector.
- **Saved:** no.

### `Corrector.formula(table)`
- **Takes:** `table` with `sensor_id`, `issued` (the time now), `target_hour`, `pm_now`, and the learned `usual` levels.
- **Steps:**
  1. Looks up the usual level at the **target hour**, and at **the current hour**, for each sensor.
  2. Divides them: `ratio = usual(target) ÷ usual(now)`. If a value is missing, the ratio is 1.
  3. Multiplies `pm_now` by the ratio.
- **Gives back:** one number per row (µg/m³).
- **Saved:** no.
- **Example:** now 28.1, usual 11.3 at 18:00 and 16.1 at 21:00 → 28.1 × 16.1 ÷ 11.3 = 40.3.

### `Corrector.fit(table)`
- **Takes:** the learning table: every row has `pm_now`, `pm_later` (the real answer), `issued`, `sensor_id`, `orange` (is the real answer 35+?), and the inputs.
- **Steps:**
  1. Computes each sensor's usual level per clock hour (median of `pm_now`).
  2. Adds the formula column.
  3. Makes **fair guesses** for every past day, from models that never saw that day (`_fair_corrections`).
  4. For each trust level (0, 0.25, 0.5, 0.75, 1), computes the F1 for the 35 line on the learning data, and keeps the best. Also keeps the "smear" factor.
  5. Trains the final trees (`_learn`).
- **Gives back:** the trained corrector.
- **Saved:** in memory. The test scripts keep it if needed.
- **Choices are made on learning data only**, never on test data.

### `Corrector.predict(table)`
- **Takes:** rows with the inputs.
- **Steps:**
  1. Adds the formula.
  2. Asks each of the 5 tree sets, and averages their answers.
  3. Computes `correction = e^(hold_back × average) × smear`.
  4. `expected = formula × correction`.
  5. `warn` = `expected ≥ 35`; `warn formula` = the formula alone ≥ 35.
- **Gives back:** a table with `formula`, `correction`, `expected`, `warn`, `warn formula`.
- **Saved:** no.

### `Corrector._target(table)` (static)
- **Takes:** `pm_later` and `formula`.
- **Steps:** `ln(pm_later ÷ formula)`, with both clipped to at least 1 first.
- **Gives back:** the number the trees must learn: how wrong the formula was, on the log scale.

### `Corrector._weights(table)`
- **Takes:** the table with `orange` and `formula`.
- **Steps:** dirty rows (35+) get weight 3, others 1. If `near_line` is on, rows whose formula is near 35 get extra weight.
- **Gives back:** one weight per row.

### `Corrector._learn(table)`
- **Takes:** the learning table.
- **Steps:**
  - With `bags = 1`: trains one tree set on all rows.
  - With `bags = 5`: five times, draws whole days **with replacement** (some days twice, some missing), and trains one tree set on each draw (seed = the draw number).
- **Gives back:** a list of trained models (5 in the final system).
- **Saved:** in memory.

### `Corrector._fair_corrections(table)`
- **Takes:** the learning table.
- **Steps:** splits the days into 4 groups by order. For each group, trains on the other 3 groups and predicts the held-out group.
- **Gives back:** one fair correction per row. Used only to choose the trust level and the smear.

---

## 4. `analog.py`: memory of similar moments

### `AnalogModel.__init__(k=25)`
- **Takes:** `k`, how many neighbours.
- **Steps:** creates empty memory, weights, scale and line (default 0.5).
- **Gives back:** an empty model.

### `AnalogModel._features(table)`
- **Takes:** the table with the card pushes, `mixing_later`, `change_1h`, `now_vs_3d`, `others_vs_usual`.
- **Steps:** keeps the four card columns as they are, and adds four air numbers on a log scale: mixing height (floor 10), climbing (1h change, clipped 0.2–5), dirty week (3-day ratio, clipped), others (clipped).
- **Gives back:** an 8-column table.

### `AnalogModel._scaled(features, sensor_id)`
- **Takes:** the 8-column table and a sensor id.
- **Steps:** divides the four air numbers by their spread (learned in `fit`), divides the card numbers by 10 (so 10% = one step), then multiplies each column by that sensor's weight.
- **Gives back:** a numeric array.

### `AnalogModel.fit(table)`
- **Takes:** the learning table (the main sensors only, from `WarningSystem`).
- **Steps:**
  1. Computes the spread of the four air numbers.
  2. For each sensor: sets its weights from how big each card push is there (biggest = 1; air numbers 0.5). Stores its past moments: scaled features, hour, day, and growth = `ln(pm_later ÷ pm_now)`.
  3. Picks the warning line (0.10 to 0.90) that gives the best F1 on the learning data. Each learning moment is judged by neighbours from other days only.
- **Gives back:** the trained model.
- **Saved:** in memory (`memory`, `weights`, `scale`, `line`).

### `AnalogModel.predict(table)`
- **Takes:** new rows.
- **Steps:** runs `_answer`, then `warn = chance ≥ line`.
- **Gives back:** `chance`, `expected`, `growth_pct`, `analogs`, `warn`.

### `AnalogModel._answer(table, same_table)`
- **Takes:** the rows, and whether they come from the training table (`same_table`).
- **Steps, for each sensor:**
  1. Scales the new rows' features.
  2. Measures the distance to every stored moment of the same sensor.
  3. Discards any stored moment more than 1 hour away from the same time of day.
  4. If `same_table`, also discards moments from the same day (so a moment never finds itself).
  5. Keeps the 25 closest. Weight = `1 ÷ (distance + 0.5)`.
  6. `growth` = weighted average of their growths.
  7. `expected` = `now × e^growth`.
  8. `chance` = weighted share of those 25 where `now × e^growth_i ≥ 35`.
- **Gives back:** the output table above.
- **Saved:** no.

---

## 5. `warning_system.py`: corrector and analog together

### `WarningSystem.__init__(physics=True, extra=None)`
- **Takes:** whether to use the physics clues, and extra columns.
- **Steps:** creates one corrector (with the final settings: unbiased, near line, 5 bags, mixing, CAMS) and one analog.
- **Gives back:** an untrained system.

### `WarningSystem.fit(table, main_sensors)`
- **Takes:** the learning table (all sensors) and the list of main sensors.
- **Steps:** trains the corrector on **all** rows, and the analog on the **main sensors only**.
- **Gives back:** the trained system.

### `WarningSystem.predict(table)`
- **Takes:** new rows.
- **Steps:**
  1. Gets the corrector's `expected` and `formula`.
  2. Gets the analog's `expected` (if the analog has no match, uses the corrector's).
  3. `combined = √(corrector × analog)`, with both clipped to at least 1.
- **Gives back:** `corrector`, `analog`, `formula`, `combined`.
- **Saved:** no.
- **Used by:** `QuarterForecaster.guesses`, `two_warnings_test`, and the tests.

### `carry_recent_error(check, guess)`
- **Takes:** the checked moments and their guesses.
- **Steps:** for each moment, averages the errors of this sensor's known outcomes in the last 48 hours, and multiplies the guess by that average × strength.
- **Gives back:** the nudged guesses.
- **Status:** strength is 0, so it does nothing. Kept for the record.

### `level_of(expected)`
- **Takes:** one number.
- **Gives back:** `"warning"` (≥ 35), `"watch"` (≥ 28), or `"none"`.

### `reasons(row)`
- **Takes:** one row with the card pushes and CAMS values.
- **Steps:** picks the two biggest pushes above +3%, and adds "desert dust arriving" if CAMS dust ≥ 50 and rising.
- **Gives back:** English and Arabic reason strings.

### `message(row, sensor_name)`
- **Takes:** one row with `expected`, `pm_now`, the sensor and the hour.
- **Steps:** returns nothing if clean now and clean later. Otherwise picks the wording: "unhealthy now, expected to continue", "unhealthy now, should ease", or "may become / likely unhealthy around HH:00". Adds the rise % and the reasons. Adds a damp-air note at 95% humidity.
- **Gives back:** `{level, english, arabic}`, or `{}`.

---

## 6. `quarter_forecaster.py`: guesses every hour

### `quarter_of(local)`
- **Takes:** local times.
- **Steps:** rounds each down to the start of its 6-hour block.
- **Gives back:** 00:00, 06:00, 12:00 or 18:00 of that day.

### `QuarterForecaster.__init__(extra=None)`
- **Takes:** extra columns (default: `now_vs_day`).
- **Gives back:** an untrained forecaster.

### `QuarterForecaster.fit(tables, main_sensors)`
- **Takes:** a dictionary: distance (1–6) → its learning table.
- **Steps:** builds and trains one `WarningSystem` per distance.
- **Gives back:** the trained forecaster.
- **Saved:** in memory.

### `QuarterForecaster.guesses(tables)`
- **Takes:** a dictionary: distance → check table.
- **Steps:** for each distance, runs `WarningSystem.predict`, then builds one long table with the sensor, the newest hour used, its current value, the combined guess, the corrector, the analog, the formula, the three card pushes, and the real answer. Adds the target time = newest hour + distance.
- **Gives back:** one long table of all guesses.
- **Saved:** no. The test scripts save it to `results/quarter_test_parts/*.pkl`, and the day test to `results/day_parts/`.

### `updates(guesses, nudge=0)`
- **Takes:** the long guess table.
- **Steps:**
  1. Sets `made_at` = newest hour + 1 hour (when the check happens).
  2. Keeps only guesses whose target hour is in the same quarter as `made_at`.
  3. Groups by sensor, check time and quarter. Records the highest guess left, the highest real hour left, whether it warned, whether the air was clean at the check, and whether this is the quarter's first check.
- **Gives back:** two tables: the per-hour guesses, and one row per check.
- **Saved:** no.

---

## 7. `two_warnings.py`: the two messages (the main system)

### `_local(t)`
- **Takes:** UTC times.
- **Gives back:** Palestine time.

### `spike(guesses)`
- **Takes:** the long guess table.
- **Steps:**
  1. Keeps only the 1-, 2- and 3-hour guesses.
  2. For each sensor and check, takes the highest of the three and its hour.
  3. Keeps checks where all three exist.
  4. `spike = highest ≥ 35`.
- **Gives back:** one row per sensor per check: `spike`, `spike_peak`, `spike_hour`, `already_bad` (current ≥ 35), and, when testing, `real_spike`.
- **Saved:** no. Saved by `two_warnings_test.py` to `results/two_warnings_test.csv`.

### `exposure(guesses)`
- **Takes:** the long guess table, and the real readings for testing.
- **Steps, for each sensor, check and quarter:**
  1. Finds the hours already passed in that quarter, and their **real** readings.
  2. Takes the guesses for the hours still to come.
  3. If any hour is missing, skips it.
  4. `average = (sum of real readings + sum of guesses) ÷ 6`.
  5. `exposure = average ≥ 30`.
  6. Also computes the "stays as now" average and the real 6-hour average, for scoring.
- **Gives back:** one row per sensor, check and quarter.
- **Saved:** no. Saved by the test scripts.

### `message(sensor, made_at, spike_row, exposure_row)`
- **Takes:** the sensor name, the time, the spike row and the exposure row.
- **Steps:** adds an orange "polluted air until HH:00 (about X on average)" line if exposure is on, and a red "unhealthy air expected around HH:00 (about Y)" line if spike is on. Writes both in English and Arabic.
- **Gives back:** `{english, arabic}`, or `{}` if neither warns.
- **Saved:** no. `two_warnings_test.py` saves all messages to `results/two_warnings_messages.csv`.

---

## 8. `warning_levels.py`: the soft-line experiment (dropped)

### `WarningLevels.__init__(early_right=None)`
- Takes an optional target for how often early warnings must come true.

### `WarningLevels.fit(tune_hours, tune_updates)`
- **Takes:** guesses and updates from the **tuning weeks** only.
- **Steps:** collects, per distance, the sorted log-errors. Scores chances against real outcomes, and picks the warning and watch lines by F1/F2 (or by the "right 6 in 10" rule).
- **Gives back:** the trained levels.

### `WarningLevels.hour_chance(hours)`
- **Takes:** hourly guesses.
- **Steps:** for each guess, finds the share of past errors (at that distance) that would lift it to 35.
- **Gives back:** a chance per hour.

### `WarningLevels.quarter_chance(hours, updates)`
- **Gives back:** for each check, the highest hour chance among the hours left.

### `WarningLevels.peak_range(hours, updates)`
- **Gives back:** the likely range for each check's highest guess (10% and 90% past errors).

### `WarningLevels.levels(hours, updates, calm=True)`
- **Steps:** maps chances to none / watch / warning, and optionally holds a warning for two quiet checks before lowering it.
- **Gives back:** the level for each check.
- **Status:** tested and dropped.

---

## 9. `warning_model.py`: first Hijjawi model (older)

### `WarningModel.__init__(hours_ahead, features, forest)`
- Takes the horizon, the feature list and the forest settings. Gives back an untrained model.

### `WarningModel.fit(rows)`
- **Takes:** Hijjawi's rows with features and the answers.
- **Steps:** trains two random forests: one for "high" (≥ 35), one for "raised or high". Picks each cut-off with `_learn_cutoff`.
- **Gives back:** the trained model.

### `WarningModel.predict(rows)`
- **Gives back:** `chance_high` and `chance_raised_or_high`, and the yes/no for each.

### `WarningModel.importance()`
- **Gives back:** the features ranked by how much they mattered in the forest.

### `WarningModel.inputs()`
- **Gives back:** the list of input columns.

### `WarningModel._forest()`
- **Gives back:** a new random forest with the settings.

### `WarningModel._learn_cutoff(rows, answer)`
- **Steps:** tries cut-offs on the chances and picks the best F1 (through `_best_f1_cutoff`).

### `_best_f1_cutoff(chance, answer)`
- **Takes:** chances and true answers.
- **Steps:** tries 0.05 to 0.95 and keeps the best F1.
- **Gives back:** the best cut-off.

---

## 10. `predictor.py`: first predictor (older)

- **`inputs()`**: gives the list of input columns.
- **`time_keys(table)`**: finds the hour and day columns used for splitting.
- **`add_clock(table)`**: adds two circle numbers for the hour, so 23:00 is next to 00:00.
- **`Predictor.__init__`**: sets the columns.
- **`Predictor._prepare`**: cleans the table and adds the clock.
- **`Predictor.fit`**: trains, and uses `_fair_guesses` to pick the warning cut-off honestly.
- **`Predictor._learn`**: trains the trees.
- **`Predictor._fair_guesses`**: makes guesses for each past day from models that never saw it.
- **`Predictor.predict`**: gives an answer and a warning.
- **Status:** replaced by the corrector and the analog.

---

## 11. `evaluation.py`: scoring helpers (older)

- **`scorecard(warning, actual, level_now, label)`**
  - **Takes:** the warnings, the real answers, the current levels, a label.
  - **Steps:** counts hits, misses, false alarms, and computes the scores.
  - **Gives back:** a dictionary of scores.
- **`baseline(rows)`**
  - **Takes:** rows with the current PM2.5.
  - **Gives back:** the "copy the current reading" guess.

---

## 12. `__init__.py`
Empty. Marks the folder as a Python package.

---

## Quick flow for the presentation

| Step | Function | Takes | Gives back |
|---|---|---|---|
| 1 | `PatternFinder.fit` | past hours + conditions | trained trees, ordinary hours |
| 2 | `PatternFinder.weigh` | hours | pushes per factor (per sensor) |
| 3 | `make_card` → `card_text` | pushes | card (json + txt, saved to `results/pattern_cards/`) |
| 4 | `Corrector.fit` | learning rows | usual levels, trust level, 5 tree sets |
| 5 | `Corrector.predict` | rows | formula × correction |
| 6 | `AnalogModel.fit` / `predict` | rows | 25-neighbour average growth |
| 7 | `WarningSystem.predict` | rows | combined = √(corrector × analog) |
| 8 | `QuarterForecaster.guesses` | rows per distance | guesses for each hour ahead |
| 9 | `updates` | guesses | one check per sensor per hour |
| 10 | `spike` / `exposure` | guesses (+ real past hours) | warn yes/no |
| 11 | `message` | the two rows | English and Arabic text |
