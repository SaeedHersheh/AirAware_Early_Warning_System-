# The model code, explained simply

This explains every file in `airaware_ml/model/`, and every function in each file, in plain words.
A **function** is a small recipe: you give it something, it does steps, it gives something back.

---

## File 1: `pattern_finder.py`: learns what pushes the air up or down

**What the file is for:** it learns, from the past, how each kind of weather changes the dirt in the air at each sensor.

**Class `PatternFinder`:** the whole learner.
- `__init__`: sets up the settings (which factors, how many trees).
- `inputs`: lists the things it looks at: time of day, season, wind direction, wind speed, humidity, temperature.
- `fit`: **learns** from past hours. Feed it the past, it builds its memory.
- `expect`: **guesses** the PM2.5 for given hours, using what it learned.
- `weigh`: **splits** each hour's guess into fair shares: how much time of day pushed it, how much the wind pushed it, and so on. It does this for every sensor.
- `_weigh_one_sensor`: does `weigh` for one sensor only.
- `_answer_with`: asks "what would the guess be if only these factors were switched on?". Used many times to share the credit fairly.

**Function `profile`:** writes a short summary of one sensor: its average dirt, its normal level, how many hours it had.

**Function `shapes`:** works out the typical push of each factor across the day, so we know, for example, when the wind matters most.

**In one line:** it finds out "what makes the air dirty here, and by how much".

---

## File 2: `pattern_cards.py`: writes one card per sensor

**What the file is for:** it takes what the pattern finder learned and writes it into a readable card for each sensor.

**Function `make_card`:** builds one sensor's card: its data, its factor pushes, and a summary.
**Function `highlights`:** picks the most important facts from the card (for example "calm air pushes +24%").
**Function `card_text`:** turns the card into plain sentences a person can read.

**In one line:** the card is the sensor's "what makes me dirty" sheet.

---

## File 3: `corrector.py`: the simple guess, then the correction

**What the file is for:** it makes a simple guess first, then learns how to fix that guess.

**Class `Corrector`:** the whole correction model.
- `__init__`: sets the options (which inputs to use, how many models to bag).
- `formula`: **the simple guess.** `now × (usual level at the target hour ÷ usual level now)`. For example, if the air is 20 now and usually goes from 10 to 15, the formula says 30.
- `fit`: **learns** the corrections from the past. It also picks how much of the correction to trust (half, usually) and the small bias fix.
- `predict`: gives the final corrected guess for new moments.
- `_target`: the answer the model must learn: *how wrong was the formula?* It's stored on a log scale, so "too high by a little" and "too low by a little" are treated the same way.
- `_weights`: gives extra weight to the dirty hours (they count 3 times) and to hours where the formula was close to 35.
- `_learn`: builds the trees. It builds 5 separate sets of them, each on a random mix of past days, and keeps all five. This is called bagging.
- `_fair_corrections`: for each past day, makes a guess using models that never saw that day. This is how we honestly pick how much to trust the correction.

**In one line:** the formula guesses, the trees say "too high" or "too low", and we trust half of that.

---

## File 4: `analog.py`: memory of similar moments

**What the file is for:** it remembers past moments and asks "what happened next, on moments that looked like this one?".

**Class `AnalogModel`:** the memory.
- `__init__`: sets how many similar moments to use (25).
- `_features`: turns a moment into 8 numbers: 4 from the card (time of day, wind direction, wind speed, humidity) and 4 from the air (mixing height, climbing, dirty week, other sensors).
- `_scaled`: makes those numbers comparable, and weights each one by how much it matters at this sensor.
- `fit`: **stores** all past moments for each sensor, and works out the weights from the card.
- `predict`: for a new moment, finds the 25 closest past moments and gives the answer.
- `_answer`: does the actual search. For each moment it measures the distance to every stored moment, keeps the 25 closest, and averages how much the air grew after them.

**In one line:** "the air on the most similar past evenings grew by about 40%, so it probably will here too".

---

## File 5: `warning_system.py`: the predictor and the analog together

**What the file is for:** it puts the two models (corrector and analog) into one answer.

**Class `WarningSystem`:**
- `__init__`: creates the corrector and the analog.
- `fit`: teaches both of them.
- `predict`: gives both answers and the combined one: `combined = √(corrector × analog)`. The square root gives the middle of the two.

**Function `carry_recent_error`:** an old idea, nudging the guess by how wrong recent guesses were. We tested it, it added nothing, so it's switched off.

**Function `level_of`:** turns a number into a level: 35 or more is "warning", 28 to 35 is "watch", otherwise "none".

**Function `reasons`:** picks the two biggest reasons from the card (for example "calm air") to put in a message.

**Function `message`:** writes the message for one sensor in English and Arabic.

**In one line:** two models, one answer: the middle of them.

---

## File 6: `quarter_forecaster.py`: the guesses every hour

**What the file is for:** it runs the system every hour for the rest of each quarter of the day.

**Function `quarter_of`:** tells which quarter a time falls in (00–06, 06–12, 12–18 or 18–24).

**Class `QuarterForecaster`:**
- `__init__`: sets the extra inputs.
- `fit`: builds six copies of the warning system, one for each distance (1 to 6 hours ahead).
- `guesses`: produces every guess for every hour and every distance, and keeps the real value next to it for testing.

**Function `updates`:** takes all those guesses and turns them into what the hourly job would have said at each check: for each sensor and each hour, the highest guess left in the quarter, and whether it warned.

**In one line:** every hour, re-guess the rest of the quarter.

---

## File 7: `two_warnings.py`: the two messages (the main system)

**What the file is for:** it turns the guesses into the two warnings people actually get.

**Function `_local`:** changes a time into Palestine time, so the quarters line up with the clock.

**Function `spike`:** the **spike warning**.
- Takes only the guesses for the next **3 hours**.
- Finds the highest one, and which hour it is.
- If it's 35 or more, it says **warn**.

**Function `exposure`:** the **exposure warning**.
- For each quarter, it adds up: real readings for the hours already passed, plus guesses for the hours still to come.
- Divides by 6 to get the average.
- If the average is 30 or more, it says **warn**.

**Function `message`:** writes the text people get, for example "polluted air until 00:00, limit time outside" or "unhealthy air expected around 21:00".

**In one line:** spike = "any of the next 3 hours is bad", exposure = "this quarter is bad on average".

---

## File 8: `warning_levels.py`: the soft-line experiment (dropped)

**What the file is for:** we tried giving chances instead of a hard yes or no at 35. We tested it and decided not to use it.

**Class `WarningLevels`:**
- `__init__`: sets the setup.
- `fit`: chooses the chance lines on the tuning weeks.
- `hour_chance`: the chance that one hour really reaches 35, based on past mistakes.
- `quarter_chance`: the biggest hour chance in each quarter.
- `peak_range`: the likely range around the peak (for example "about 38, between 30 and 48").
- `levels`: turns chances into watch or warning, with "calm switching" so it doesn't flip on and off.

**In one line:** an extra idea we tested and set aside.

---

## File 9: `warning_model.py`: the first Hijjawi version (older)

**What the file is for:** an early model that used two random forests (many trees that vote) to say how likely a high or raised hour is.

**Class `WarningModel`:**
- `__init__`: sets the hours ahead and the forest settings.
- `fit`: learns from past rows.
- `predict`: gives the chance of "high" and of "raised or high".
- `importance`: which inputs mattered most.
- `inputs`: lists the inputs.
- `_forest`: builds the random forest.
- `_learn_cutoff`: picks the best cut-off on past data.

**Function `_best_f1_cutoff`:** tries many cut-offs and keeps the one with the best score.

**In one line:** the first attempt, now superseded.

---

## File 10: `predictor.py`: the first predictor (older)

**What the file is for:** the first version of the predictor, before the corrector and analog. It's superseded.

**Functions:**
- `inputs`: lists the inputs it reads.
- `time_keys`: finds the time columns (hour, day).
- `add_clock`: adds the clock columns, so 23:00 sits next to 00:00.

**Class `Predictor`:**
- `__init__`, `_prepare`: set up and clean the table.
- `fit`, `_learn`: learn from the past.
- `predict`: gives a new answer.
- `_fair_guesses`: honest guesses for past days, made without seeing them.

**In one line:** the old predictor, kept for the record.

---

## File 11: `evaluation.py`: scoring helpers (older)

**What the file is for:** counts how good a set of warnings was.

**Function `scorecard`:** counts the hits, misses and false alarms, and gives the scores.
**Function `baseline`:** the "copy the current reading" guess, to compare against.

**In one line:** the scoring rules of the first version.

---

## File 12: `__init__.py`

Empty. It just tells Python "this folder is a package you can import from".

---

## The whole chain, in one picture

```
past readings
   ↓
pattern_finder  →  pattern_cards   (what pushes each sensor, written as a card)
   ↓
corrector (formula + trees)  +  analog (memory)
   ↓
warning_system (their middle)
   ↓
quarter_forecaster (re-guess every hour, 6 distances)
   ↓
two_warnings (spike: next 3 h ≥ 35  |  exposure: quarter average ≥ 30)
```
