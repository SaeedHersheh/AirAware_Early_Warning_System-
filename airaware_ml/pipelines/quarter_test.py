"""quarter-test — the quarter forecaster, replayed hour by hour on the last 20 % of the days.

THE QUESTION (his design, 27 Nov 2026)
  The day has 4 quarters: 00-06, 06-12, 12-18, 18-24 (local time). At the start of each
  quarter the model guesses every hour of it; then EVERY HOUR it reads the hour that just
  ended and guesses the hours that are left again. "Will any hour left in this quarter
  reach 35?" — one answer per sensor per hour.

THE HONEST TEST (same split as final-test)
  learn   everything before the cut (the first 80 % of the days)
  test    the last 20 %, replayed hour by hour exactly as a cron job would have run
  NUDGE   (also correcting by how wrong the last hour was) is chosen BEFORE the test:
          models learned on everything up to 2 weeks before the cut guess those 2 weeks,
          and the nudge that scores best there is the one used on the test.
  The models learn ONCE (before the cut) and are not retrained during the test weeks —
  a little harder than real use, where they would be retrained every week.

WHAT IS SCORED — every update counts
  all updates         every hourly answer
  early updates       answers given while the air was still under 35 (the ones that matter:
                      copying the current reading can never warn here)
  quarter-start only  the first answer of each quarter
  Each next to two do-nothing rules: "stays as now" (warn if it is 35+ now) and "always yes".
  Plus, per dirty quarter: was it warned BEFORE its first unhealthy hour, and how early;
  false-alarm quarters per sensor-week; flip-flops (warning switched on and off again).

Writes results/quarter_test.csv (all scores), results/quarter_updates.csv (every answer),
results/quarter_examples.txt (hour-by-hour stories of real test quarters).
"""
import numpy as np
import pandas as pd

import config
from airaware_ml.core import factors, predictor_table
from airaware_ml.model.pattern_finder import PatternFinder
from airaware_ml.model.quarter_forecaster import HOURS_AHEAD, NUDGES, QuarterForecaster, updates
from airaware_ml.pipelines.final_test import ALL_SENSORS, with_outside_data
from airaware_ml.services import storage

MAIN = config.PATTERN_SENSORS
PARTS = config.RESULTS_DIR / "quarter_test_parts"
VERSION = "v1"                       # change when the forecaster changes, so old saved parts are not reused
TUNE_DAYS = 14                       # the nudge is chosen on the last 2 weeks BEFORE the cut


def run() -> None:
    stations = storage.load_stations()
    names = stations.set_index("sensor_id")["name"]
    hourly = with_outside_data(factors.build(storage.load_readings(), storage.load_outdoor_weather(ALL_SENSORS),
                                             ALL_SENSORS, start=None), stations.set_index("sensor_id"))
    main_days = hourly.loc[hourly["sensor_id"].isin(MAIN), "local"].dt.normalize()
    first, last = main_days.min(), main_days.max()
    cut = (first + config.LEARN_SHARE * (last - first)).normalize()
    tune_from = cut - pd.Timedelta(days=TUNE_DAYS)
    end = last + pd.Timedelta(days=1)
    print(f"Days {first:%d %b} - {last:%d %b}. Nudge chosen on {tune_from:%d %b} - {cut:%d %b}; "
          f"test {cut:%d %b} - {last:%d %b}\n", flush=True)

    def stage(name, learn_until, test_from, test_until):
        """Learn before `learn_until`, then guess every hour in [test_from, test_until). Saved."""
        path = PARTS / f"{VERSION}_{name}.pkl"
        if path.exists():
            print(f"{name}: already done, loading the saved guesses", flush=True)
            return pd.read_pickle(path)
        print(f"{name}: learn before {learn_until:%d %b}, guess {test_from:%d %b} - {test_until:%d %b} ...", flush=True)
        known = hourly[hourly["local"] < test_until]
        pushes = PatternFinder().fit(known[known["local"] < learn_until]).weigh(known)
        learn, check = {}, {}
        for ahead in HOURS_AHEAD:
            t = predictor_table.build(known, pushes, stations, ahead=ahead)
            target_time = t["issued"] + pd.Timedelta(hours=ahead)
            learn[ahead] = t[target_time < learn_until]                     # answer known before the cut
            made_at = t["issued"] + pd.Timedelta(hours=1)                   # the row is known 1 h later
            check[ahead] = t[(made_at >= test_from) & (made_at < test_until) & t["sensor_id"].isin(MAIN)]
        guesses = QuarterForecaster().fit(learn, MAIN).guesses(check)
        PARTS.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(guesses, path)
        return guesses

    # 1. choose the nudge on the 2 weeks before the cut (never on the test)
    tune = stage("tune", tune_from, tune_from, cut)
    tried = {n: score(updates(tune, n)[1], "model")["F1"] for n in NUDGES}
    nudge = max(tried, key=tried.get)
    print(f"\nNudge chosen on the 2 weeks before the test: {nudge}   (F1 there: {tried})\n", flush=True)

    # 2. the test
    test = stage("test", cut, cut, end)
    sensor_weeks = len(MAIN) * (end - cut).days / 7
    rows = []
    for label, n in [(f"WITH nudge {nudge} (chosen before the test)", nudge), ("new reading only (no nudge)", 0.0)]:
        hours, u = updates(test, n)
        rows += score_table(u, hours, label, names, sensor_weeks)
        if n == nudge:
            chosen_hours, chosen_u = hours, u
    if nudge == 0.0:                   # both labels are the same model then; keep the first
        rows = [r for r in rows if not r["version"].startswith("new reading")]
    scores = pd.DataFrame(rows)
    storage.save_result("quarter_test.csv", scores)
    storage.save_result("quarter_updates.csv", chosen_u.assign(sensor=chosen_u["sensor_id"].map(names)))
    examples = stories(chosen_hours, chosen_u, names)
    (config.RESULTS_DIR / "quarter_examples.txt").write_text(examples, encoding="utf-8")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["version", "group", "method", "answers", "dirty answers", "caught %", "right %", "F1", "TSS"]
    print(scores[scores["sensor"] == "MAIN 5"][show].to_string(index=False))
    print("\nPer dirty quarter (the model):")
    q = scores[scores["group"] == "per dirty quarter"]
    print(q.drop(columns=[c for c in q.columns if q[c].isna().all()]).to_string(index=False))
    print("\nF1 per sensor, all updates:")
    per = scores[(scores["sensor"] != "MAIN 5") & (scores["group"] == "all updates") & (scores["method"] == "model")]
    print(per[["version", "sensor", "dirty answers", "caught %", "right %", "F1"]].to_string(index=False))
    print("\n" + examples[:6000])


# ── scores ─────────────────────────────────────────────────────────────────────
def score(u: pd.DataFrame, method: str) -> dict:
    """caught %, right %, F1 and TSS of one way of answering, over a set of updates."""
    dirty = u["dirty"].to_numpy(bool)
    warn = {"model": u["warn"].to_numpy(bool),
            "stays as now": (u["pm_now"] >= config.ORANGE_LINE).to_numpy(),
            "always yes": np.ones(len(u), bool)}[method]
    hits, misses, false = (warn & dirty).sum(), (~warn & dirty).sum(), (warn & ~dirty).sum()
    caught = hits / max(hits + misses, 1)
    right = hits / max(hits + false, 1)
    false_rate = false / max((~dirty).sum(), 1)
    f1 = 2 * hits / max(2 * hits + misses + false, 1)
    return {"answers": len(u), "dirty answers": int(dirty.sum()), "caught %": round(100 * caught),
            "right %": round(100 * right) if hits + false else None, "F1": round(f1, 2),
            "TSS": round(caught - false_rate, 2)}       # caught share minus false-alarm share of clean answers


def score_table(u, hours, label, names, sensor_weeks) -> list:
    groups = {"all updates": u, "early updates (clean when asked)": u[u["clean_now"]],
              "quarter-start updates only": u[u["first"]]}
    rows = []
    for group, part in groups.items():
        for method in ["model", "stays as now", "always yes"]:
            rows.append({"version": label, "group": group, "method": method, "sensor": "MAIN 5", **score(part, method)})
    for name, part in u.groupby(u["quarter"].dt.hour):
        rows.append({"version": label, "group": f"all updates, quarter {name:02d}-{name + 6:02d}", "method": "model",
                     "sensor": "MAIN 5", **score(part, "model")})
        rows.append({"version": label, "group": f"all updates, quarter {name:02d}-{name + 6:02d}",
                     "method": "stays as now", "sensor": "MAIN 5", **score(part, "stays as now")})
    for sensor_id, part in u.groupby("sensor_id"):
        rows.append({"version": label, "group": "all updates", "method": "model", "sensor": names[sensor_id],
                     **score(part, "model")})
    # how far ahead each single hour is guessed right (hour-level, 1..6 hours ahead)
    for ahead, part in hours.groupby("ahead"):
        dirty = (part["pm_later"] >= config.ORANGE_LINE).to_numpy()
        for method, warn in [("model", (part["guess"] >= config.ORANGE_LINE).to_numpy()),
                             ("stays as now", (part["pm_now"] >= config.ORANGE_LINE).to_numpy())]:
            hits, misses, false = (warn & dirty).sum(), (~warn & dirty).sum(), (warn & ~dirty).sum()
            rows.append({"version": label, "group": f"single hour, {ahead} h ahead", "method": method, "sensor": "MAIN 5",
                         "answers": len(part), "dirty answers": int(dirty.sum()),
                         "caught %": round(100 * hits / max(hits + misses, 1)),
                         "right %": round(100 * hits / max(hits + false, 1)) if hits + false else None,
                         "F1": round(2 * hits / max(2 * hits + misses + false, 1), 2)})
    rows.append({"version": label, "group": "per dirty quarter", "method": "model", "sensor": "MAIN 5",
                 **per_quarter(u, hours, sensor_weeks)})
    return rows


def per_quarter(u, hours, sensor_weeks) -> dict:
    """One line per quarter instead of per update: warned before its first unhealthy hour?"""
    first_dirty = (hours[hours["pm_later"] >= config.ORANGE_LINE]
                   .groupby(["sensor_id", "quarter"])["target"].min().rename("first_dirty"))
    q = u.merge(first_dirty, on=["sensor_id", "quarter"], how="left")
    dirty_q = q.dropna(subset=["first_dirty"])
    in_time = dirty_q[(dirty_q["made_at"] <= dirty_q["first_dirty"]) & dirty_q["warn"] & dirty_q["clean_now"]]
    before = in_time.groupby(["sensor_id", "quarter"]).agg(made=("made_at", "min"), hit=("first_dirty", "first"))
    lead = (before["hit"] - before["made"]).dt.total_seconds() / 3600
    n_dirty = dirty_q.groupby(["sensor_id", "quarter"]).ngroups
    ever_warn = q.groupby(["sensor_id", "quarter"]).agg(warned=("warn", "any"), dirty=("first_dirty", "count"))
    false_q = int((ever_warn["warned"] & (ever_warn["dirty"] == 0)).sum())
    flips = q.sort_values("made_at").groupby(["sensor_id", "quarter"])["warn"].apply(
        lambda w: int((w.astype(int).diff().abs() == 1).sum()))
    return {"dirty quarters": n_dirty,
            "warned before 1st unhealthy hour": len(before),
            "warned before %": round(100 * len(before) / max(n_dirty, 1)),
            "median warning time h": round(float(lead.median()), 1) if len(lead) else None,
            "caught at some point %": round(100 * q[q["first_dirty"].notna()].groupby(["sensor_id", "quarter"])["warn"].any().mean()),
            "false-alarm quarters": false_q,
            "false-alarm quarters per sensor-week": round(false_q / sensor_weeks, 1),
            "quarters that flip-flopped": int((flips >= 2).sum())}


# ── examples ───────────────────────────────────────────────────────────────────
def stories(hours, u, names, n_each=4) -> str:
    """Hour-by-hour stories of real test quarters: early catches, misses, false alarms."""
    q = u.groupby(["sensor_id", "quarter"]).agg(dirty=("dirty", "max"), warned=("warn", "any"),
                                               early=("warn", lambda w: bool((w & u.loc[w.index, "clean_now"]).any())),
                                               worst=("truth_max", "max")).reset_index()
    picks = {"EARLY CATCHES (warned while the air was still clean)": q[q["dirty"] & q["early"]].nlargest(n_each, "worst"),
             "MISSES (unhealthy, never warned)": q[q["dirty"] & ~q["warned"]].nlargest(n_each, "worst"),
             "FALSE ALARMS (warned, stayed clean)": q[~q["dirty"] & q["warned"]].head(n_each)}
    out = []
    for title, sel in picks.items():
        out.append(f"=== {title} ===")
        for _, s in sel.iterrows():
            out.append(f"\n{names[s['sensor_id']]}, quarter {s['quarter']:%d %b %H:%M}-{s['quarter'] + pd.Timedelta(hours=6):%H:%M}"
                       f" (worst real hour: {s['worst']:.0f})")
            real = hours[(hours["sensor_id"] == s["sensor_id"]) & (hours["quarter"] == s["quarter"]) & (hours["ahead"] == 1)]
            real = real.set_index("target")["pm_later"]
            steps = u[(u["sensor_id"] == s["sensor_id"]) & (u["quarter"] == s["quarter"])].sort_values("made_at")
            for _, r in steps.iterrows():
                h = hours[(hours["sensor_id"] == s["sensor_id"]) & (hours["made_at"] == r["made_at"])].sort_values("target")
                plan = ", ".join(f"{t:%H}h {gs:.0f}" for t, gs in zip(h["target"], h["guess"]))
                flag = "WARN " if r["warn"] else "     "
                out.append(f"  {r['made_at']:%H:%M}  last hour {r['pm_now']:5.0f}  {flag} guesses: {plan}")
            if len(real):
                out.append("  really: " + ", ".join(f"{t:%H}h {v:.0f}" for t, v in real.items()))
        out.append("")
    return "\n".join(out)
