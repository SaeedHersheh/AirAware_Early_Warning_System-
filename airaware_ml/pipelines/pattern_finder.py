"""pattern-finder — which factors drive PM2.5 at each sensor, and how much.

Steps:
  1. Build the hourly table for the chosen sensors (core/factors.py).
  2. CHECK 1 — can the model guess hours it never saw? Compared with a simple rule:
     "the sensor's usual PM2.5 for that hour of the day".
       a. random days: 7 random whole days from EVERY month are hidden, the rest is learned.
          Tests "did it learn real patterns" inside the conditions it knows.
       b. last weeks: learn before TEST_FROM, test after (harder: a month it never saw).
  3. Learn on all hours and weigh every hour (each factor's push, ug/m3 and %).
  4. One pattern card per sensor (model/pattern_cards.py).
  5. CHECK 2 — is each factor REAL? Two tests:
       a. drop-one-factor test (all six factors): learn again WITHOUT the factor and guess the
          hidden days. If the guesses get clearly worse, the factor carries real information.
          "Clearly" = even the low end of the 90 % range (from resampling the hidden days)
          is above zero.
       b. luck test (wind direction, wind speed, humidity, temperature): slide the factor's
          record by whole days against the PM2.5 so it no longer matches, relearn, reweigh.
          The real weight must beat all scrambled ones. Not used for time of day and season:
          sliding a clock or a calendar only RE-LABELS it (every 03:00 becomes 15:00), it
          does not break the link, so that test cannot judge them.
     Verdict per factor and sensor (see verdict()): each factor is judged by the test that
     fits it -> real / weak / not shown (luck test) or real / not proven (drop test).

Writes to results/:
  pattern_check.csv     check 1: model vs the simple rule on unseen hours
  pattern_pushes.csv    every hour: ordinary level, the six pushes (ug/m3 and %), expected
  pattern_profile.csv   per sensor, all / day / night: each factor's weight
  pattern_shapes.csv    per sensor and factor: the average push for each value range
  pattern_drop.csv      check 2a: how much worse the guesses get without each factor
  pattern_luck.csv      check 2b: real weight vs scrambled weights
  pattern_trust.csv     the verdict per sensor and factor
  pattern_cards/        one card per sensor (.json for the predictor, .txt for people)
and models/pattern_finder.joblib (the finder trained on all hours).
"""
import time

import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors
from airaware_ml.core.factors import FACTORS
from airaware_ml.model.pattern_cards import card_text, make_card
from airaware_ml.model.pattern_finder import PatternFinder, profile, shapes
from airaware_ml.services import storage

LUCK_TESTABLE = ["wind direction", "wind speed", "humidity", "temperature"]


def run() -> None:
    started = time.time()
    stations = storage.load_stations()
    names = stations.set_index("sensor_id")["name"]

    # ── 1. The hourly table ────────────────────────────────────────────────────
    table = factors.build(storage.load_readings(), storage.load_outdoor_weather(config.PATTERN_SENSORS),
                          config.PATTERN_SENSORS)
    print(f"Pattern finder - {len(table):,} hours from {table.sensor_id.nunique()} sensors: "
          + ", ".join(names[s] for s in config.PATTERN_SENSORS) + "\n")

    # ── 2. CHECK 1: hours the model never saw ──────────────────────────────────
    hidden = table["local"].dt.date.isin(held_out_days(table))
    cut = pd.Timestamp(config.TEST_FROM, tz=config.TIMEZONE)
    check = pd.concat([
        score_check(table[~hidden], table[hidden], names, "a. 7 random days per month"),
        score_check(table[table["local"] < cut], table[table["local"] >= cut], names, "b. last weeks"),
    ], ignore_index=True)
    print("Check 1 - guessing PM2.5 of hours it never saw (from the factors only):")
    print(check.to_string(index=False) + "\n")

    # ── 3. Learn on all hours, weigh every hour ────────────────────────────────
    finder = PatternFinder().fit(table)
    print("Weighing every hour (64 combinations x 40 ordinary hours each) ...", flush=True)
    pushes = finder.weigh(table)
    prof, shape = profile(table, pushes), shapes(table, pushes)
    prof.insert(1, "sensor", prof["sensor_id"].map(names))
    shape.insert(1, "sensor", shape["sensor_id"].map(names))

    # ── 5. CHECK 2: is each factor real? (before the cards, so they can show it) ─
    print("Drop-one-factor test (learning again without each factor) ...", flush=True)
    drop = drop_one_test(table[~hidden], table[hidden], names)
    print(f"Luck test ({config.PATTERN_LUCK_SHIFTS} scrambled versions of each factor that can be scrambled) ...",
          flush=True)
    luck = luck_test(table, pushes, names)
    trust = verdict(drop, luck)

    # ── 4. Cards, and save everything ──────────────────────────────────────────
    for sensor_id in config.PATTERN_SENSORS:
        card = make_card(stations[stations["sensor_id"] == sensor_id].iloc[0], prof, shape, table, trust)
        storage.save_card(card, card_text(card))
    storage.save_object("pattern_finder", finder)
    storage.save_result("pattern_check.csv", check)
    storage.save_result("pattern_pushes.csv",
                        table[["sensor_id", "local", "pm", "wind_from", "speed", "humidity", "temperature"]]
                        .assign(local=table["local"].astype(str)).join(pushes).round(2))
    storage.save_result("pattern_profile.csv", prof)
    storage.save_result("pattern_shapes.csv", shape)
    storage.save_result("pattern_drop.csv", drop)
    storage.save_result("pattern_luck.csv", luck)
    storage.save_result("pattern_trust.csv", trust)
    print_summary(prof, trust)
    print(f"\nDone in {time.time() - started:.0f} s. Results in {config.RESULTS_DIR}")


# ── CHECK 1 ──────────────────────────────────────────────────────────────────
def held_out_days(table: pd.DataFrame) -> set:
    """7 random whole days from every month that has data (the same days for every sensor).
    Whole days, so an hour is never tested while the hour next to it was learned."""
    rng = np.random.default_rng(0)
    dates = pd.Series(sorted(table["local"].dt.date.unique()))
    picked = set()
    for _, month in dates.groupby(dates.map(lambda d: (d.year, d.month))):
        n = min(config.PATTERN_TEST_DAYS_PER_MONTH, len(month))
        picked.update(rng.choice(month.to_numpy(), size=n, replace=False))
    return picked


def score_check(train: pd.DataFrame, test: pd.DataFrame, names: pd.Series, label: str) -> pd.DataFrame:
    """Learn on `train`, guess every hour of `test`; compare with the simple rule."""
    model_guess = PatternFinder().fit(train).expect(test)

    # The simple rule: the sensor's median PM2.5 at that hour of the day, from the learning hours.
    usual = train.groupby(["sensor_id", "hour"])["pm"].median()
    rule_guess = usual.reindex(pd.MultiIndex.from_frame(test[["sensor_id", "hour"]])).to_numpy()

    rows = []
    for sensor_id in config.PATTERN_SENSORS:
        k = (test["sensor_id"] == sensor_id).to_numpy()
        if not k.any():
            continue
        actual = test["pm"].to_numpy()[k]
        model_error = np.abs(actual - model_guess[k]).mean()
        rule_error = np.nanmean(np.abs(actual - rule_guess[k]))
        rows.append({"test": label, "sensor": names[sensor_id], "test hours": int(k.sum()),
                     "average PM2.5": round(actual.mean(), 1),
                     "model error ug/m3": round(model_error, 2), "simple-rule error ug/m3": round(rule_error, 2),
                     "model better by %": round(100 * (1 - model_error / rule_error))})
    return pd.DataFrame(rows)


# ── CHECK 2a: drop one factor ───────────────────────────────────────────────
def drop_one_test(train: pd.DataFrame, test: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """For each factor: how much MORE does the model miss on the hidden days without it?"""
    actual = test["pm"].to_numpy()
    miss_all = np.abs(actual - PatternFinder().fit(train).expect(test))          # with all six
    day = test["local"].dt.date.to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for factor in FACTORS:
        miss_without = np.abs(actual - PatternFinder(leave_out=factor).fit(train).expect(test))
        extra = miss_without - miss_all            # per hour: + = it missed more without the factor
        for sensor_id in config.PATTERN_SENSORS:
            k = (test["sensor_id"] == sensor_id).to_numpy()
            low, high = resampled_range(extra[k], day[k], rng)
            rows.append({"sensor": names[sensor_id], "factor": factor,
                         "error with all ug/m3": round(miss_all[k].mean(), 2),
                         "error without it ug/m3": round(miss_without[k].mean(), 2),
                         "worse by %": round(100 * extra[k].mean() / miss_all[k].mean(), 1),
                         "90% range low": round(low, 3), "90% range high": round(high, 3),
                         "passes": bool(low > 0)})
        print(f"  without {factor} done", flush=True)
    return pd.DataFrame(rows)


def resampled_range(extra: np.ndarray, day: np.ndarray, rng, times: int = 1000):
    """90 % range of the average extra miss, by resampling whole hidden days 1000 times
    (hours of the same day are linked, so days, not hours, are the units that are resampled)."""
    per_day = pd.DataFrame({"extra": extra, "day": day}).groupby("day")["extra"].agg(["sum", "size"])
    sums, sizes = per_day["sum"].to_numpy(), per_day["size"].to_numpy()
    means = []
    for _ in range(times):
        pick = rng.integers(0, len(sums), len(sums))
        means.append(sums[pick].sum() / sizes[pick].sum())
    return np.percentile(means, 5), np.percentile(means, 95)


# ── CHECK 2b: luck test ─────────────────────────────────────────────────────
def scramble(table: pd.DataFrame, factor: str, days: int) -> pd.DataFrame:
    """Slide one factor's columns against everything else by whole days, per sensor."""
    out = table.copy()
    for sensor_id, g in table.groupby("sensor_id"):
        timeline = g.set_index("hour_utc").reindex(
            pd.date_range(g["hour_utc"].min(), g["hour_utc"].max(), freq="1h"))
        for column in FACTORS[factor]:
            slid = pd.Series(np.roll(timeline[column].to_numpy(), 24 * days), index=timeline.index)
            out.loc[g.index, column] = slid.reindex(g["hour_utc"]).to_numpy()
    return out.dropna(subset=FACTORS[factor])


def luck_test(table: pd.DataFrame, pushes: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    sample = table.groupby("sensor_id").sample(n=config.PATTERN_LUCK_SAMPLE, random_state=1)
    rng = np.random.default_rng(0)
    rows = []
    for factor in LUCK_TESTABLE:
        scrambled_weights = []
        for _ in range(config.PATTERN_LUCK_SHIFTS):
            mixed = scramble(table, factor, int(rng.integers(7, 40)))
            mixed_sample = mixed.loc[mixed.index.intersection(sample.index)]
            w = PatternFinder().fit(mixed).weigh(mixed_sample)[f"push {factor}"].abs()
            scrambled_weights.append(w.groupby(mixed_sample["sensor_id"]).mean())
        scrambled = pd.concat(scrambled_weights, axis=1)
        real = pushes.loc[sample.index, f"push {factor}"].abs().groupby(sample["sensor_id"]).mean()
        for sensor_id in config.PATTERN_SENSORS:
            rows.append({"sensor": names[sensor_id], "factor": factor,
                         "real weight ug/m3": round(real[sensor_id], 2),
                         "scrambled, highest": round(scrambled.loc[sensor_id].max(), 2),
                         "scrambled, average": round(scrambled.loc[sensor_id].mean(), 2),
                         "passes": bool(real[sensor_id] > scrambled.loc[sensor_id].max())})
        print(f"  {factor} done", flush=True)
    return pd.DataFrame(rows)


def verdict(drop: pd.DataFrame, luck: pd.DataFrame) -> pd.DataFrame:
    """Is each factor real at each sensor? Each factor is judged by the test that fits it.

    The two tests ask DIFFERENT questions:
      luck test  "is this factor's effect bigger than chance?"
      drop test  "does the model lose information it cannot get from the other factors?"
    A factor can be real and still fail the drop test when the other factors already hint
    at it (calm air comes on damp nights, so hiding wind speed loses little). So:

      wind direction, wind speed, humidity, temperature  -> judged by the LUCK test
          real        real effect at least 1.5 x the biggest scrambled one
          weak        bigger than every scrambled one, but by less than 1.5 x
          not shown   a scrambled (meaningless) version did as well
      time of day, season  -> judged by the DROP test (the luck test cannot scramble a clock)
          real        the model clearly misses more without it (low end of the range > 0)
          not proven  it may help, but the hidden days cannot show it clearly

    The drop test result is kept for the luck-tested factors as a note: if hiding the factor
    costs little, the note says it OVERLAPS with the other factors (still real, but shared)."""
    rows = []
    for _, d in drop.iterrows():
        row = {"sensor": d["sensor"], "factor": d["factor"],
               "worse without it %": d["worse by %"], "drop test": "pass" if d["passes"] else "fail"}
        match = luck[(luck["sensor"] == d["sensor"]) & (luck["factor"] == d["factor"])]

        if len(match):                                       # judged by the luck test
            real, fake = match["real weight ug/m3"].iloc[0], match["scrambled, highest"].iloc[0]
            row["times chance"] = round(real / fake, 1) if fake > 0 else None
            row["luck test"] = "pass" if real > fake else "fail"
            row["verdict"] = "real" if real >= 1.5 * fake else ("weak" if real > fake else "not shown")
            row["note"] = "" if d["passes"] else "overlaps with the other factors"
        else:                                                # judged by the drop test
            row["times chance"] = None
            row["luck test"] = "not usable"
            row["verdict"] = "real" if d["passes"] else "not proven"
            row["note"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def print_summary(prof: pd.DataFrame, trust: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    print("\nWhat drives PM2.5 at each sensor (average push as % of the ordinary level; share of all pushing):")
    for sensor, g in prof.groupby("sensor", sort=False):
        print(f"\n{sensor}  (average PM2.5 {g['average PM2.5'].iloc[0]}, ordinary {g['ordinary'].iloc[0]})")
        for _, row in g.iterrows():
            parts = sorted(((name, row[f"{name} %"], row[f"{name} share"]) for name in FACTORS),
                           key=lambda x: -x[1])
            print(f"  {row['hours']:5s} " + "  ".join(f"{n} {w:.1f}% ({s}% share)" for n, w, s in parts))
    print("\nIs each factor real? (verdict; x chance = how many times bigger than a scrambled version)")
    times = trust["times chance"].map(lambda v: "" if pd.isna(v) else f" ({v}x chance)")
    table = trust.assign(cell=trust["verdict"] + times + trust["note"].map(lambda n: " *" if n else ""))
    print(table.pivot_table(index="factor", columns="sensor", values="cell", aggfunc="first", sort=False).to_string())
    print("* = overlaps with the other factors (real, but the model can partly do without it)")
