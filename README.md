# AirAware Wind Warning — early pollution warnings for Hijjawi

Warns 3 hours ahead (live: 1-6 hours) when the ANNU Hijjawi station in Nablus
will be dirtier than the rest of the city, using AirAware sensor history and
Open-Meteo wind forecasts. The model learns from the data which winds are
dangerous; nobody draws a zone by hand.

**Network model:** the same idea for the whole network as ONE model in two parts. Part 1 finds,
at every sensor, which winds bring dirtier air than its city (CPF + a day-shift luck test) and the
EQA sites in that direction; Part 2 warns 1-6 hours ahead at every sensor using that pattern,
the EQA map and the wind forecast. Report: `AirAware_Network_Model.pdf`; live page: `results/network.html`.

Everything in one file: `AirAware_Wind_Warning_Complete.pdf` (both reports + all code), and for other chats `AirAware_Wind_Warning_FULL_CONTEXT.md` (the whole story + all code as plain text).

## Run it

```bash
python run.py fetch           # download all AirAware history  -> data/readings.csv
python run.py evaluate        # honest test on the last 4 weeks -> results/evaluation.csv, results/replay.html
python run.py forecast-test   # same test with real archived Open-Meteo forecasts
python run.py all-stations    # the same method tested on every AirAware sensor
python run.py train           # train the live models on all history -> models/
python run.py warn            # live warning for the next 6 hours -> results/live.html

# the network model (one model, every sensor)
python run.py network-patterns   # Part 1: dirty wind directions + possible sources -> results/network_findings.csv
python run.py network-evaluate   # Part 2 tested on unseen weeks and unseen sensors -> results/network_evaluation.csv
python run.py network-train      # Part 2 trained on all history -> models/network_<h>h.joblib
python run.py network-warn       # live warnings for every sensor -> results/network.html
```

Figures and documents:

```bash
python report/make_figures.py     # report figures and maps
python report/station_maps.py     # one map of nearby sources per sensor
python report/network_figures.py  # network report figures
cd report && pdflatex report.tex && pdflatex network.tex   # the two reports (run twice)
python report/build_complete.py   # both reports + code -> AirAware_Wind_Warning_Complete.pdf, AirAware_Network_Model.pdf
python report/build_context.py    # everything as one text file -> AirAware_Wind_Warning_FULL_CONTEXT.md
```

## How it is organised (same split as the AirAware backend)

```
config.py                  every setting: URLs, station ids, levels, test date, model size
run.py                     one entry point, one command per pipeline
airaware_ml/
  services/                talk to ONE outside system each, never crash the pipeline
    airaware_api.py          AirAwareApiService  - sensor history from our backend
    open_meteo.py            OpenMeteoService    - live forecast + archived forecasts (cached)
    storage.py               every file read/written: readings, models, results, pages
  core/                    turn raw readings into what the model needs
    levels.py                normal / raised / high (a station vs the rest of its city)
    patterns.py              network Part 1: pollution rose (CPF), day-shift luck test, possible sources
    network.py               network Part 2: every sensor in one table, wind described relative to the sensor
    hourly.py                15-minute readings -> one row per hour (any station)
    features.py              the inputs for "warning issued at t about t + H"
  model/
    warning_model.py         WarningModel - two random forests + learned cut-offs (any list of inputs)
    evaluation.py            scorecard + the "stays as now" baseline
  pipelines/               like the backend controllers: put services + core together
    fetch  evaluate  forecast_test  all_stations  train  warn  replay  wind_directions
    network_patterns  network_evaluate  network_train  network_warn
templates/                 replay.html, live.html, network.html (filled by the pipelines)
data/                      readings, stations (corrected coordinates), EQA sources, cached forecasts and map tiles
report/                    report.tex, figure scripts, figures
```

The earlier explorations that led here are kept in `Documents/DataMining/experiments`.
The separate course classifier lives in `Documents/AirAware_AQI_Classifier`.

## The flow

```
AirAware API --> readings.csv --> hourly table --> warning rows --> WarningModel --> warning
                                   (levels)        (features)       (2 forests)      normal / raised / high
Open-Meteo forecast ---------------------------------+ (wind for the target hour)
```

## Key decisions

- **Levels compare a station with the other stations in its city**, so city-wide pollution
  (weather, dust) does not count as a local problem.
- **Wind is in m/s.** AirAware stores Open-Meteo wind in m/s; everything here matches.
- **Hijjawi's real position** (32.2163, 35.2968) is used; the API stores it rounded.
- **Cut-offs are chosen on training data only**, with predictions made in time order.
- **The test weeks are never used for training or for choosing anything.**
- **External calls never crash a run**: a failed week or forecast is logged and skipped.
