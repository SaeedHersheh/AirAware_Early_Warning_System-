"""A month of days: real 24-hour average vs the 6-hour quarters, real and predicted (28 Nov 2026).

Shows whether the exposure rule "a 6-hour quarter averaging 30 or more" marks days that
really break the WHO 24-hour guideline (15 ug/m3), and how well the model predicts those
6-hour averages at the start of the quarter and after 1 and 2 hourly fixes.

Uses the saved November test guesses (models learned before 30 October, never saw the month).
Writes results/exposure_month.xlsx:
  How to read   every column explained
  Summary       the main checks (WHO link, model scores, by quarter, by sensor)
  Days          one row per sensor per day: 24-h average and all four quarters
Run:  python checks/exposure_month_sheet.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from airaware_ml.model.quarter_forecaster import updates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exposure_month.xlsx"
NAMES = {5: "Hijjawi", 10: "Beit Iba", 1: "Tulkarem Municipality", 13: "Anabta", 11: "Ya'bad"}
QNAME = {0: "Night 00-06", 6: "Morning 06-12", 12: "Afternoon 12-18", 18: "Evening 18-24"}
EXPOSURE, WHO = 30, 15


def main() -> None:
    g = pd.read_pickle(ROOT / "results" / "quarter_test_parts" / "v1_test.pkl")
    hours, _ = updates(g)
    real = hours[hours["ahead"] == 1][["sensor_id", "quarter", "target", "pm_later"]].drop_duplicates(["sensor_id", "target"])

    # the model's 6-hour average at the start of the quarter and after 1 and 2 hourly fixes:
    # (hours already measured + guesses for the hours left) / 6
    est = {}
    for (s, q, m), x in hours.groupby(["sensor_id", "quarter", "made_at"]):
        k = int((m - q).total_seconds() // 3600)
        if k > 2:
            continue
        seen = real[(real["sensor_id"] == s) & (real["quarter"] == q) & (real["target"] < m)]["pm_later"]
        if len(seen) + len(x) == 6:
            est[(s, q, k)] = (seen.sum() + x["guess"].sum()) / 6

    q = real.groupby(["sensor_id", "quarter"]).agg(n=("pm_later", "size"), real6=("pm_later", "mean"),
                                                    worst=("pm_later", "max")).reset_index()
    q = q[q["n"] == 6]
    for k in range(3):
        q[f"model{k}"] = [est.get((s, qq, k), np.nan) for s, qq in zip(q["sensor_id"], q["quarter"])]
    q["day"] = q["quarter"].dt.normalize()
    q["qh"] = q["quarter"].dt.hour
    day = real.assign(day=real["target"].dt.normalize()).groupby(["sensor_id", "day"]).agg(
        hours=("pm_later", "size"), avg24=("pm_later", "mean")).reset_index()
    day = day[day["hours"] >= 22]
    full = q.groupby(["sensor_id", "day"]).filter(lambda x: len(x) == 4)
    full = full.merge(day, on=["sensor_id", "day"])

    # ── Days sheet: one row per sensor-day ─────────────────────────────────────
    rows = []
    for (s, d), x in full.groupby(["sensor_id", "day"]):
        r = {"Sensor": NAMES[s], "Date": d.strftime("%a %d %b"), "Real 24-h average": round(x["avg24"].iloc[0], 1),
             "Over WHO 15?": "yes" if x["avg24"].iloc[0] > WHO else ""}
        for _, z in x.sort_values("qh").iterrows():
            tag = QNAME[z["qh"]]
            r[f"{tag}: real 6-h avg"] = round(z["real6"], 1)
            r[f"{tag}: model at start"] = round(z["model0"], 1)
            r[f"{tag}: model after 1 h"] = round(z["model1"], 1)
            r[f"{tag}: model after 2 h"] = round(z["model2"], 1)
        r["Any quarter real 30+?"] = "yes" if (x["real6"] >= EXPOSURE).any() else ""
        rows.append(r)
    days = pd.DataFrame(rows).sort_values(["Sensor", "Date"], key=lambda c: c if c.name == "Sensor" else
                                         pd.to_datetime(c + " 2026", format="%a %d %b %Y"))

    # ── Summary ────────────────────────────────────────────────────────────────
    dd = full.groupby(["sensor_id", "day"]).agg(mx=("real6", "max"), a24=("avg24", "first")).reset_index()
    with30, without = dd[dd["mx"] >= EXPOSURE], dd[dd["mx"] < EXPOSURE]
    lines = [
        ("Sensor-days in the month (5 sensors, complete days)", len(dd)),
        ("Sensor-days over the WHO 24-h guideline (15)", int((dd["a24"] > WHO).sum())),
        ("Sensor-days with at least one 6-h quarter averaging 30+", len(with30)),
        ("   ... of them over WHO 15 (24-h average)", f"{int((with30['a24'] > WHO).sum())} ({100 * (with30['a24'] > WHO).mean():.0f}%)"),
        ("   ... their median 24-h average", round(with30["a24"].median(), 1)),
        ("Sensor-days with no 30+ quarter", len(without)),
        ("   ... of them over WHO 15", f"{int((without['a24'] > WHO).sum())} ({100 * (without['a24'] > WHO).mean():.0f}%)"),
    ]
    summary1 = pd.DataFrame(lines, columns=["Check", "Result"])

    bad = q["real6"] >= EXPOSURE
    score_rows = []
    for k, label in enumerate(["at the start of the quarter", "after 1 hourly fix", "after 2 hourly fixes"]):
        ok = q[f"model{k}"].notna()
        y, p = bad[ok], q.loc[ok, f"model{k}"] >= EXPOSURE
        score_rows.append({"Model's 6-h average": label, "Quarters": int(ok.sum()), "Really 30+": int(y.sum()),
                           "Caught %": round(100 * recall_score(y, p)), "Right %": round(100 * precision_score(y, p)),
                           "F1": round(f1_score(y, p), 2),
                           "Average miss (ug/m3)": round(float((q.loc[ok, f"model{k}"] - q.loc[ok, "real6"]).abs().mean()), 1)})
    summary2 = pd.DataFrame(score_rows)

    by_q = q.groupby("qh").agg(quarters=("real6", "size"), real30=("real6", lambda v: int((v >= EXPOSURE).sum())),
                               avg_real=("real6", "mean")).reset_index()
    by_q["Quarter"] = by_q["qh"].map(QNAME)
    summary3 = by_q[["Quarter", "quarters", "real30", "avg_real"]].rename(columns={
        "quarters": "Quarters", "real30": "Real 6-h avg 30+", "avg_real": "Average real 6-h avg"}).round(1)

    by_s = dd.groupby("sensor_id").agg(days=("a24", "size"), who=("a24", lambda v: int((v > WHO).sum())),
                                       d30=("mx", lambda v: int((v >= EXPOSURE).sum()))).reset_index()
    by_s["Sensor"] = by_s["sensor_id"].map(NAMES)
    summary4 = by_s[["Sensor", "days", "who", "d30"]].rename(columns={
        "days": "Days", "who": "Days over WHO 15", "d30": "Days with a 30+ quarter"})

    how = pd.DataFrame({"Column": [
        "Real 24-h average", "Over WHO 15?", "<quarter>: real 6-h avg", "<quarter>: model at start",
        "<quarter>: model after 1 h / 2 h", "Any quarter real 30+?", "Caught % / Right % / F1",
        "The data", "The quarters"],
        "Meaning": [
        "The real average PM2.5 of that day, 00:00-24:00 (ug/m3), from the sensor.",
        "yes = the day's 24-h average was above the WHO 2021 guideline of 15 ug/m3.",
        "The real average of the 6 hours of that quarter. 30 or more = the exposure rule says 'bad'.",
        "The model's guess of that 6-h average at the start of the quarter (all 6 hours guessed).",
        "The same after 1 or 2 hourly fixes: (hours already measured + guesses for the rest) / 6.",
        "yes = at least one quarter of that day really averaged 30 or more.",
        "For the rule 'model's 6-h average >= 30': of the quarters really 30+, how many it flagged; of the ones it flagged, how many really were; and both together (0-1).",
        "November test: 30 Oct - 26 Nov 2026, 5 sensors. The models learned only on days before 30 October.",
        "Night 00-06, Morning 06-12, Afternoon 12-18, Evening 18-24 (local time)."]})

    with pd.ExcelWriter(OUT, engine="openpyxl") as xl:
        how.to_excel(xl, sheet_name="How to read", index=False)
        summary1.to_excel(xl, sheet_name="Summary", index=False, startrow=1)
        summary2.to_excel(xl, sheet_name="Summary", index=False, startrow=len(summary1) + 4)
        summary3.to_excel(xl, sheet_name="Summary", index=False, startrow=len(summary1) + len(summary2) + 7)
        summary4.to_excel(xl, sheet_name="Summary", index=False,
                          startrow=len(summary1) + len(summary2) + len(summary3) + 10)
        ws = xl.book["Summary"]
        ws.cell(row=1, column=1, value="1. Do 30+ quarters mark days over the WHO 24-h guideline?")
        ws.cell(row=len(summary1) + 4, column=1, value="2. How well does the model predict a 6-h average of 30+?")
        ws.cell(row=len(summary1) + len(summary2) + 7, column=1, value="3. Which quarter is the bad one?")
        ws.cell(row=len(summary1) + len(summary2) + len(summary3) + 10, column=1, value="4. By sensor")
        days.to_excel(xl, sheet_name="Days", index=False)
        for ws in xl.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(9, width + 2), 60)
        xl.book["Days"].freeze_panes = "C2"
    print(summary1.to_string(index=False), "\n")
    print(summary2.to_string(index=False), "\n")
    print(summary3.to_string(index=False), "\n")
    print(summary4.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
