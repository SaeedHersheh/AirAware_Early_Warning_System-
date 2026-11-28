# Where the patterns are saved, and what the files look like

Plain facts, each one checked in the code and in the real files on disk.

---

## 1. The short answer

When the pattern finder runs (`python run.py pattern-finder`), it saves **three kinds of things**:

| What | Where | Format | For |
|---|---|---|---|
| **The card per sensor** | `results/pattern_cards/sensor_<id>.json` and `.txt` | JSON and plain text | people and the program |
| **The trained pattern finder (the trees)** | `models/pattern_finder.joblib` | joblib (binary) | reuse without retraining |
| **Tables of results** | `results/pattern_pushes.csv`, `results/pattern_check.csv` | CSV | checking and reports |

The **card** is what the other models use. The **trained trees** are the learned rules. The **CSV** is the full table of every hour's pushes.

---

## 2. The code that saves them

From `airaware_ml/pipelines/pattern_finder.py`, lines 88 to 94:

```python
# ── 4. Cards, and save everything ──
for sensor_id in config.PATTERN_SENSORS:
    card = make_card(stations[...].iloc[0], prof, shape, table, trust)
    storage.save_card(card, card_text(card))        # → results/pattern_cards/
storage.save_object("pattern_finder", finder)        # → models/pattern_finder.joblib
storage.save_result("pattern_check.csv", check)      # → results/pattern_check.csv
storage.save_result("pattern_pushes.csv", ...)       # → results/pattern_pushes.csv
```

The actual writing is done by `airaware_ml/services/storage.py`:

| Function | Writes to | How |
|---|---|---|
| `save_card(card, text)` | `results/pattern_cards/sensor_<id>.json` and `.txt` | `json.dumps` and plain text |
| `save_object(name, obj)` | `models/<name>.joblib` | `joblib.dump(obj, compress=3)` |
| `save_result(name, data)` | `results/<name>` | CSV if a table, JSON if a dictionary |
| `save_model(model, hours, kind)` | `models/<kind>_<h>h.joblib` | `joblib.dump` (used by the network model) |

---

## 3. What the card file actually looks like

**Real file: `results/pattern_cards/sensor_5.json` (Hijjawi), first lines:**
```json
{
  "sensor_id": 5,
  "name": "ANNU Hijjawi",
  "city": "Nablus",
  "data": {
    "hours": 2066,
    "from": "01 Sep 2026",
    "to": "26 Nov 2026",
    "average_pm25": 18.2,
    "ordinary_level": 19.5
  },
  "weights": {
    "all": {
      "time of day": { "push_pct": 7.9, "share_pct": 14 },
      "season":      { "push_pct": 19.6, "share_pct": 34 },
      "wind direction": { "push_pct": 7.4, "share_pct": 13 },
      "wind speed":  { "push_pct": 12.7, "share_pct": 22 },
      ...
```

**Real file: `results/pattern_cards/sensor_5.txt` (the same card, for people):**
```
Sensor 5 - ANNU Hijjawi (Nablus)
  data: 2066 hours, 01 Sep 2026 to 26 Nov 2026; average PM2.5 18.2 ug/m3, ordinary level 19.5 ug/m3
  heaviest on:   season, wind speed, time of day
  dirty winds:   SSW +23%, SE +14%, SW +6%
  clean winds:   N -14%, NNW -13%, NW -13%
```

**Real file: `results/pattern_pushes.csv` (1.2 MB), first row:**
```
sensor_id,local,pm,wind_from,speed,humidity,temperature,ordinary,push time of day,...,expected
1,2026-09-01 00:00:00+03:00,19.5,114.74,0.89,78,24.8,11.57,1.54,2.01,1.86,1.0,0.13,0.3,13.32,...,18.42
```
One row per sensor per hour: the conditions, the ordinary level, every push in µg/m³ and %, and the model's answer (`expected`).

---

## 4. The trees: are they saved?

**Yes, the trained pattern finder is saved as one file:** `models/pattern_finder.joblib`. It contains the trained trees and the 40 ordinary hours per sensor.

**Important, to be precise:**
- The **individual trees are not saved as separate files.** They're stored inside that one `.joblib` file.
- A `.joblib` file is **binary**: you can't open it in Notepad or Excel. Load it in Python:
  ```python
  from airaware_ml.services import storage
  finder = storage.load_object("pattern_finder")
  ```
- The **trees themselves** (the if/else questions) can be read out of the trained model, but the file doesn't store them as readable text.

**The other trained models** (the corrector's 5 tree sets and the analog's memory) are **not saved at all.** They're rebuilt from the data every time a test runs. The only saved trained model is the pattern finder, plus the network model's files in `models/network_*.joblib`.

---

## 5. Where everything lives (folder map)

| Folder | What's in it | Saved by |
|---|---|---|
| `data/` | Raw readings (`readings.csv`), stations, weather per sensor | `fetch.py`, `update_weather.py` |
| `models/` | `pattern_finder.joblib`, `network_*.joblib` | `pattern_finder.py`, `network_train.py` |
| `results/pattern_cards/` | Card per sensor (`.json`, `.txt`) | `pattern_finder.py` |
| `results/*.csv`, `*.pkl` | Test results, hourly guesses | the test scripts |
| `results/*_parts/` | Saved guesses (`.pkl`) so tests don't rerun | the test scripts |

---

## 6. One sentence for the presentation

> "The pattern finder saves a **card per sensor** as readable JSON and text, its **trained model** as one binary file in `models/`, and a **full table** of every hour's pushes as CSV in `results/`. The corrector and analog are rebuilt from the data each run."
