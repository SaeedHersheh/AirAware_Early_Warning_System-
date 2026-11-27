"""AirAware ML — early pollution warnings for the Hijjawi station.

Layers (same split as the AirAware backend):

  services/   talk to one outside system each (AirAware API, Open-Meteo, disk)
  core/       turn raw readings into hourly rows, levels and model inputs
  model/      the warning model and how we score it
  pipelines/  put the pieces together, one pipeline per command in run.py
"""
