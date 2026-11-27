"""All settings in one place — the Python version of AirAware's config/services.php.

Nothing else in the project hard-codes a URL, a station id, a date or a threshold.
Change it here and every pipeline picks it up.
"""
from pathlib import Path

# ── Folders ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "forecast_cache"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
TEMPLATES_DIR = ROOT / "templates"
READINGS_FILE = DATA_DIR / "readings.csv"

# ── AirAware API (our own backend) ───────────────────────────────────────────
AIRAWARE_API_URL = "http://63.185.93.97/api/ml/saeed_wind_research"
HISTORY_START = "2026-07-01"          # first day with data
TIMEZONE = "Asia/Hebron"

# ── Open-Meteo ───────────────────────────────────────────────────────────────
# AirAware stores Open-Meteo wind in m/s (backend sends wind_speed_unit=ms),
# so every request here asks for m/s too — training and live data must match.
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
OPEN_METEO_PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
OPEN_METEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"   # CAMS
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_MODELS = ["gfs_seamless", "ecmwf_ifs025", "icon_global"]
RUN_EVERY_HOURS = 6                   # model runs at 00/06/12/18 UTC
RUN_DELAY_HOURS = 4                   # a run is assumed usable 4 h after it starts

# ── The station we warn for and the stations we compare it with ─────────────
STATION_ID = 5                        # ANNU Hijjawi
STATION_NAME = "ANNU Hijjawi"
STATION_LAT, STATION_LON = 32.2163, 35.2968   # exact site; the API stores it rounded
NEIGHBOUR_IDS = [2, 4, 8, 9, 10, 14]  # the other Nablus stations
EXCLUDED_SENSORS = [15]               # "Red Crescent": labelled Tulkarem, sits near Ramallah

# ── Pollution levels: how much dirtier Hijjawi is than the rest of Nablus ───
RAISED_RATIO, RAISED_EXCESS = 1.3, 3.0     # >= 1.3x and >= +3 ug/m3
HIGH_RATIO, HIGH_EXCESS = 2.0, 8.0         # >= 2x   and >= +8 ug/m3
LEVEL_NAMES = ["normal", "raised", "high"]

# ── Warning model ─────────────────────────────────────────────────────────────
WARN_HOURS_AHEAD = 3                  # main product: warn 3 hours ahead
LIVE_HOURS = range(1, 7)              # live warning covers the next 1..6 hours
TEST_FROM = "2026-10-24"              # last four weeks held out for testing
FOREST = dict(n_estimators=400, min_samples_leaf=8, class_weight="balanced_subsample",
              n_jobs=-1, random_state=0)

# ── Pattern finder (which factors drive PM2.5 at each sensor, and how much) ──
PATTERN_SENSORS = [5, 10, 1, 13, 11]  # Hijjawi, Beit Iba, Tulkarem Municipality, Anabta, Ya'bad
# Learn from autumn only: summer (strong sea breeze, almost no high hours) is left out,
# so every sensor's patterns describe the same kind of weather. Sensors that start later
# (Beit Iba 8 Sep, Ya'bad 22 Sep, Anabta 30 Sep) simply use everything they have.
PATTERN_START = "2026-09-01"
# AirAware stored wind speed in km/h until this moment (UTC) and in m/s after it
# (checked against Open-Meteo's own history). Readings up to here are divided by 3.6.
WIND_KMH_UNTIL = "2026-09-08 13:00"
PATTERN_MODEL = dict(max_iter=300,          # number of small trees, each fixing the last one's mistakes
                     learning_rate=0.05,    # how much each tree may change the answer
                     max_leaf_nodes=31,     # how detailed one tree can get
                     min_samples_leaf=30,   # a rule needs at least 30 hours behind it
                     l2_regularization=1.0, # keeps the trees from over-reacting to odd hours
                     random_state=0)
PATTERN_TEST_DAYS_PER_MONTH = 7       # check: 7 random whole days from every month are held out
PATTERN_REFERENCE_HOURS = 40         # "ordinary" hours used when a factor is switched off
PATTERN_LUCK_SHIFTS = 10              # how many scrambled versions per factor in the luck test
                                      # (10 rather than 5: borderline factors flipped between runs)
PATTERN_LUCK_SAMPLE = 100             # hours per sensor weighed in the luck test (keeps it quick)

# ── Predictor (reads each sensor's card and warns 3 hours ahead) ─────────────
PREDICT_HOURS_AHEAD = 3               # main warning: 3 hours ahead
ORANGE_LINE = 35                      # ug/m3: "Unhealthy for Sensitive Groups" starts here (US EPA AQI, rounded)
# Levels in whole numbers (US EPA AQI 2024, rounded): Good 0-9, Moderate 9-35,
# Unhealthy for Sensitive Groups 35-55, Unhealthy 55-125, Very Unhealthy 125-225, Hazardous 225+
# The pattern-finder pushes the predictor reads: only factors proven real at most sensors.
# Temperature (not shown anywhere) and season (replaced by "the last few days") are left out.
PREDICT_PUSHES = ["time of day", "wind direction", "wind speed", "humidity"]
# The predictor uses the 5 main sensors (the plan), each from the day it started reporting
# (Tulkarem Municipality 19 Jul, Hijjawi 6 Aug, Beit Iba 8 Sep, Ya'bad 22 Sep, Anabta 30 Sep).
# Tried on 26 Nov: all 14 sensors from 1 Sep (weekly-test F1 0.42).
PREDICT_SENSORS = PATTERN_SENSORS
PREDICT_START = None                  # None = each sensor from its first day

# ── The final warning system (corrector + analog, averaged) ──────────────────
LEARN_SHARE = 0.80                    # test: learn on the first 80 % of the days, test the last 20 %
WATCH_LINE = 28                       # ug/m3: expected 28-35 -> "watch" (yellow); 35+ -> "warning" (orange)
CARRY_OVER_HOURS = 48                 # recent error: how the last 48 h of guesses turned out ...
CARRY_OVER_STRENGTH = 0.0             # ... and how much of it to carry forward (0 = none, 1 = all)
                                      # switched off 27 Nov: it added nothing in the 80/20 test (0.49 both ways)
FOG_HUMIDITY = 95                     # % outdoor humidity: the reading may be inflated by fog
EARLY_WARNING_SENSORS = [5, 11]       # Hijjawi, Ya'bad: early "may become unhealthy" warnings proven useful
