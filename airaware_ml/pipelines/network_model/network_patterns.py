"""network-patterns — PART 1: at every sensor, which winds bring dirtier air than other winds at the same time.

See core/patterns.py for the method (same-slot wind comparison + day-shift permutation test + FDR).
A finding also seen at another sensor within 15 km in the same direction is marked as
shared. Shared does NOT prove regional: the other sensor may simply be upwind. EQA sites that way are listed
for reference only.
Writes:
  results/network_patterns.csv   every sensor x 16 directions: hours, paired hours, x other winds, excess, share, p, q
  results/network_findings.csv   the clearly dirtier directions
"""
import pandas as pd

from airaware_ml.core import network, patterns
from airaware_ml.services import storage

SHARED_KM = 15.0


def analyse(tabs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = network.stations().set_index("sensor_id")
    km = network.distances_km(st.reset_index())
    pairs = network.source_pairs()
    roses = {}
    for sid, t in tabs.items():
        r = patterns.significance(t).reset_index()
        r.insert(0, "direction", [patterns.NAMES[k] for k in r["sector"]])
        r.insert(0, "station", st.loc[sid, "name"])
        r.insert(0, "sensor_id", sid)
        roses[sid] = r
    clear = {sid: set(r.loc[patterns.clearly_dirtier(r), "sector"]) for sid, r in roses.items()}

    findings = []
    for sid, r in roses.items():
        for _, x in r[patterns.clearly_dirtier(r)].sort_values("excess", ascending=False).iterrows():
            sec = int(x["sector"])
            near = {(sec + d) % patterns.SECTORS for d in (-1, 0, 1)}
            shared = [st.loc[o, "name"] for o in clear if o != sid and km.loc[sid, o] <= SHARED_KM and clear[o] & near]
            findings.append({
                "sensor_id": sid, "station": st.loc[sid, "name"], "city": st.loc[sid, "city"],
                "wind from": x["direction"], "hours": int(x["hours"]), "paired hours": int(x["paired"]),
                "x other winds": round(float(x["times_other"]), 2), "excess ug/m3": round(float(x["excess"]), 1),
                "raised share": round(float(x["share"]), 2), "usual share": round(float(x["usual"]), 2),
                "q": round(float(x["q"]), 3),
                "also seen at (<= 15 km)": ", ".join(shared) or "only here",
                "EQA sites that way (reference, <= 3 km)": patterns.describe_sources(
                    patterns.sites_that_way(sid, sec, pairs)),
            })
    return pd.concat(roses.values(), ignore_index=True), pd.DataFrame(findings)


def run() -> None:
    tabs = network.tables(storage.load_readings())
    print(f"Part 1 - wind patterns at {len(tabs)} sensors (each wind vs other winds at the same time of day and half-month, "
          f"{patterns.SHIFTS} day-shift permutations each)\n")
    roses, findings = analyse(tabs)
    storage.save_result("network_patterns.csv", roses)
    storage.save_result("network_findings.csv", findings)
    for sid in tabs:
        f = findings[findings.sensor_id == sid] if len(findings) else findings
        name = roses.loc[roses.sensor_id == sid, "station"].iloc[0]
        if f.empty:
            print(f"{name}: no wind direction is clearly dirtier than the others")
            continue
        print(f"{name}:")
        for _, x in f.iterrows():
            print(f"   from {x['wind from']:4s} {x['x other winds']:.2f}x other winds at the same time "
                  f"({x['excess ug/m3']:+} ug/m3, {x['paired hours']} paired h, q={x['q']}) "
                  f"| also: {x['also seen at (<= 15 km)']} | EQA that way: {x['EQA sites that way (reference, <= 3 km)']}")
