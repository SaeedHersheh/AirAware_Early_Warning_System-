# The model code, explained simply

For every file and every function in `airaware_ml/model/`: what it does, and **what it uses** to do it.

---

## 1. `pattern_finder.py`: learns what pushes the air up or down

### `PatternFinder` (the class)
Uses: each hour's PM2.5 and its six conditions (time of day, season, wind direction, wind speed, humidity, temperature). Nothing from earlier PM2.5 readings.

- **`__init__`**: takes the settings (300 trees, learning rate 0.05) and the list of 40 "ordinary" hours per sensor, which it will pick later.
- **`inputs`** (property): gives the list of columns the learner reads: the sensor plus the six factors.
- **`fit(table)`**: **learns**. It trains a gradient-boosting model (many small trees, each fixing the previous ones' mistakes) on the **log of PM2.5**, so it thinks in "times" (×1.4 = 40% higher). It also picks, for each sensor, **40 random past hours** as its "ordinary" hours. Those become the reference.
- **`expect(table)`**: **guesses** PM2.5 for given hours, using only the trained trees. Output is back in µg/m³.
- **`weigh(hours)`**: **splits every hour's answer into fair pushes**, one per factor. It does this for each sensor separately.
- **`_weigh_one_sensor(sensor_id, rows)`**: the actual splitting for one sensor. It uses:
  1. **All 64 on/off combinations** of the six factors (2⁶). For each, it asks the trees for an answer.
  2. **Shapley values**: each factor's push is its average extra over every order it could be switched on in. The weights come from counting orders, `before! × after! / n!`.
  3. The result adds up exactly: ordinary level + all pushes = the model's answer.
- **`_answer_with(sensor_id, rows, on)`**: the answer when only the factors in `on` keep the hour's own value. The others are replaced by the **40 ordinary hours**, and the answer is averaged over those 40. This is the "switch a factor off" step.

### `profile(table, pushes)`
Uses: the pushes and the original hours. For each sensor, for all hours, day and night separately, it averages the **size** of each factor's push (up or down both count), and gives each factor's **share** of all pushing. It also names the **heaviest** factor.

### `shapes(table, pushes)`
Uses: the pushes and the hour, the day of the year and the other factor values. For each factor it groups the hours into value ranges (for example each hour of the day, each week, each humidity band) and averages the push in each range. That shows the *shape*: "dirtiest at 22:00".

---

## 2. `pattern_cards.py`: writes one card per sensor

### `make_card(sensor, profile, shapes, table, trust)`
Uses: the sensor's profile, its shapes, its hours and the trust checks (did each factor pass the chance test?). It builds one dictionary with the sensor's data, its factor weights, and a short summary.

### `highlights(patterns)`
Uses: the shapes. It picks the most useful facts, for example "south-south-west wind +23%", "calm air +24%", and keeps only ranges with enough hours (30 or more).

### `card_text(card)`
Uses: the card dictionary. It writes the card as readable lines, with each percentage rounded.

---

## 3. `corrector.py`: the simple guess, then the learned fix

### `Corrector` (the class)
Uses: the table of past moments. Each row has the formula, the card pushes, the trends, the other sensors, optionally the night lid, CAMS and the physics clues.

- **`__init__`**: picks the inputs. Settings are fixed: 200 trees, learning rate 0.03, at least 100 rows per leaf, and dirty hours count 3 times.
- **`formula(table)`**: **the simple guess.** It uses the sensor's **usual level** at each clock hour (the median of past `pm_now` at that hour) and computes `PM now × usual(target hour) ÷ usual(now hour)`. Example: 20 now, usual 10 → 15 gives 30.
- **`fit(table)`**:
  1. learns each sensor's usual level by clock hour;
  2. makes **fair guesses** for every past day, using models that never saw that day (`_fair_corrections`);
  3. tries "how much to trust the correction" at 0, 0.25, 0.5, 0.75 and 1, and keeps the one with the best F1 on past data (never on test data);
  4. trains the final trees (`_learn`).
- **`predict(table)`**: gives the final guess: `formula × e^(hold_back × learned correction) × smear`. It uses the average of the trees' answers and the chosen trust level. It also flags warn at 35.
- **`_target(table)`**: the answer the trees must learn: `ln(real later ÷ formula)`. It uses the real value and the formula.
- **`_weights(table)`**: how much each row counts while learning. Uses the `orange` flag (dirty hours ×3), and optionally the closeness of the formula to 35.
- **`_learn(table)`**: trains the trees. With `bags = 5`, it draws **whole days with replacement** five times, trains one set on each, and keeps all five.
- **`_fair_corrections(table)`**: splits the days into 4 groups, trains on 3 groups, and predicts the 4th. Uses only the learning data.

---

## 4. `analog.py`: memory of similar moments

### `AnalogModel` (the class)
Uses: every past moment at each sensor, with its 8 features and what happened 3 hours later.

- **`__init__`**: keeps 25 neighbours.
- **`_features(table)`**: turns a moment into 8 numbers: 4 card pushes (time of day, wind direction, wind speed, humidity) and 4 air numbers on a log scale (mixing height, climbing in the last hour, dirty week, other sensors).
- **`_scaled(features, sensor_id)`**: makes the numbers comparable: air numbers are divided by their spread, card numbers by 10. Then each is multiplied by its **weight at that sensor**.
- **`fit(table)`**: **stores** the past moments of each sensor. Uses the card's average push size at that sensor to set the weights (biggest card factor = 1). Stores the growth `ln(later ÷ now)` for each moment.
- **`predict(table)`**: gives the answer for new moments, and warns when the chance reaches the chosen line.
- **`_answer(table, same_table)`**: the search. For each new moment it:
  1. measures the distance to every stored moment of the same sensor, within ±1 hour of the same time of day;
  2. keeps the **25 closest**;
  3. weights each by `1 ÷ (distance + 0.5)`, so closer counts more;
  4. computes the weighted average growth, and the **chance** that `now × growth` reaches 35.
  When fitting, a moment is never compared with itself or with its own day.

---

## 5. `warning_system.py`: the corrector and the analog together

### `WarningSystem` (the class)
- **`__init__`**: builds one corrector and one analog.
- **`fit(table, main_sensors)`**: teaches the corrector on **all** sensors, and the analog on the **main sensors only** (the analog only compares a sensor with its own past).
- **`predict(table)`**: gives both answers and the combined one: `combined = √(corrector × analog)`. Uses the corrector's guess, the analog's guess, and the formula (if the analog has no match, the corrector is used alone).

### `carry_recent_error(check, guess)`
Uses: the last 48 hours of known outcomes per sensor. It nudges the guess by half their average error. Tested and switched off (`CARRY_OVER_STRENGTH = 0`).

### `level_of(expected)`
Uses: one number. 35 or more → "warning"; 28 to 35 → "watch"; otherwise "none".

### `reasons(row)`
Uses: the card pushes for the target hour and the CAMS dust. It picks the two biggest pushes above +3% and adds "desert dust arriving" when CAMS shows dust.

### `message(row, sensor_name)`
Uses: the expected value, the current value, the level, the reasons and the humidity. It writes the English and Arabic sentence. It stays silent when the air is clean now and in 3 hours.

---

## 6. `quarter_forecaster.py`: the guesses, re-made every hour

### `quarter_of(local)`
Uses: the local time. Returns 00:00, 06:00, 12:00 or 18:00 of the day that time falls in.

### `QuarterForecaster` (the class)
- **`__init__`**: sets the extra inputs.
- **`fit(tables, main_sensors)`**: builds **six** warning systems, one for each distance (1 to 6 hours ahead), each trained on its own table.
- **`guesses(tables)`**: makes every guess for every check moment and every distance. Keeps the newest hour used, the current value, the guess, the corrector, the analog, the formula, the card pushes, and the real answer.

### `updates(guesses, nudge=0)`
Uses: the long list of guesses. It keeps only the hours that are **still to come in the same quarter**, groups them by sensor and check time, and records:
- the highest guess left (`guess_max`),
- the highest real hour left (`truth_max`),
- whether it warned, and whether the air was clean at that check.

---

## 7. `two_warnings.py`: the two messages (the main system)

### `_local(t)`
Uses: a UTC time. Changes it to Palestine time.

### `spike(guesses)`
Uses: only the guesses for **1, 2 and 3 hours ahead**, for each check.
- Finds the highest of those three guesses and the hour it belongs to.
- Says **warn** if that highest is 35 or more.
- The window rolls, so at 22:00 it covers 23:00, 00:00 and 01:00.

### `exposure(guesses)`
Uses: the guesses **and** the real readings of hours already passed, within each quarter.
- For each check: `average = (real readings of past hours + guesses for the rest) ÷ 6`.
- Says **warn** if the average is 30 or more.
- Skips a quarter if any hour is missing.

### `message(sensor, made_at, spike_row, exposure_row)`
Uses: the spike row (highest guess and its hour) and the exposure row (the average and the quarter's end). It writes the English and Arabic text, for example "polluted air until 00:00, limit time outside" or "unhealthy air expected around 21:00".

---

## 8. `warning_levels.py`: the soft-line experiment (dropped)

### `WarningLevels` (the class)
Uses: the guesses from the **tuning weeks** only (16–29 October), never the test weeks.
- **`fit`**: learns how often a guess of each size really reached 35, and sets the watch and warning lines from that.
- **`hour_chance`**: the chance an hour really reaches 35, from the past errors at that distance.
- **`quarter_chance`**: the biggest hour chance in each quarter.
- **`peak_range`**: a likely range for the peak, from the 10% and 90% past errors.
- **`levels`**: turns chances into "watch" or "warning", with optional calm switching.

Tested and set aside, because it added false alarms without a clear gain.

---

## 9. `warning_model.py`: the first Hijjawi model (older)

### `WarningModel` (the class)
Uses: rows of Hijjawi's past hours with their features. It trains **two random forests** (many trees that vote): one for "will it be high?" and one for "raised or high?". Each gives a chance.
- **`fit`** learns. **`predict`** gives the two chances. **`importance`** says which features counted most.
- **`_learn_cutoff`** picks the cut-off that gives the best F1 on the learning data.

### `_best_f1_cutoff(chance, answer)`
Uses: a list of chances and the true answers. It tries many cut-offs and returns the best one.

---

## 10. `predictor.py`: the first predictor (older)

### `inputs()`, `time_keys(table)`, `add_clock(table)`
Use: the column list, the time columns, and the hour and day. `add_clock` turns the time into two circle numbers, so 23:00 sits next to 00:00.

### `Predictor` (the class)
Uses: the table with the card pushes and trends.
- **`_prepare`** cleans and adds the clock columns.
- **`fit`** learns, using **`_learn`** (the trees) and **`_fair_guesses`** (guesses for each past day made without seeing it, to choose the warning cut-off honestly).
- **`predict`** gives a new answer.

It was replaced by the corrector and analog.

---

## 11. `evaluation.py`: scoring helpers (older)

### `scorecard(warning, actual, level_now, label)`
Uses: the warnings, the real answers and the current levels. It counts the hits, misses and false alarms, and gives the scores.

### `baseline(rows)`
Uses: the current PM2.5 of each row. It gives the "copy the current reading" guess, to compare against.

---

## 12. `__init__.py`
Empty. It only tells Python that this folder is a package.

---

## The whole chain, with what each step uses

```
past readings (PM2.5 + wind, humidity, temperature, mixing height, CAMS)
  │
  ├─ pattern_finder  uses: PM2.5 + 6 conditions → trees → fair shares
  │       └─ pattern_cards  uses: the shares → one card per sensor
  │
  ├─ corrector       uses: formula (usual levels) + card + trends + lid + CAMS → trees → correction
  ├─ analog          uses: card + trends + lid → 25 most similar past moments → growth
  │       └─ warning_system  uses: corrector + analog → combined = √(corrector × analog)
  │
  ├─ quarter_forecaster  uses: warning_system × 6 distances → guesses every hour
  │
  └─ two_warnings    uses: guesses (+ real readings already passed)
          spike    = highest of the next 3 hours' guesses ≥ 35
          exposure = (real + guessed hours) ÷ 6 ≥ 30
```
