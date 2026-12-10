#!/usr/bin/env python3
"""Merge the no-timeline chunk sweep (swpnt_* tags) and the three main-line
runs into results_s521/, mirroring the timelineON layout.  Also count
eviction events from each run's scheduler_timestamps."""
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "results_s521")
NT = os.path.join(BASE, "fixedchunk_noTimeline")
MAINS = os.path.join(BASE, "mains_v1")
for d in (os.path.join(NT, "fcfs"), os.path.join(NT, "sjf"),
          os.path.join(NT, "logs"), os.path.join(NT, "traces"), MAINS):
    os.makedirs(d, exist_ok=True)


def evict_count(tag):
    total = 0
    for f in glob.glob(os.path.join(HERE, "runs", tag + "_gpu*",
                                    "scheduler_timestamps")):
        try:
            h = json.load(open(f))
        except Exception:
            continue
        total += sum(1 for evs in h.values() for e in evs
                     if "Request_evicted_from_running_queue_time" in e)
    return total


rows = []
for p in sorted(glob.glob(os.path.join(
        HERE, "sched_*", "result_chunk5120", "result_*swpnt_*.json"))):
    d = json.load(open(p))
    tag = "swpnt_%s_%s" % (d["scheme"], d["config"])
    ev = evict_count(tag)
    out = {
        "config": d["config"], "scheme": d["scheme"], "size": 5120,
        "workers": 2, "policy": "jsq", "arrival_seed": 0,
        "timeline_admission": "off (engine mode v1: scheme scoring only, "
                              "native vLLM watermark admission)",
        "evictions_total": ev,
        "source": os.path.relpath(p, HERE),
        "results": d["results"],
    }
    name = "merged_%s_%s.json" % (d["scheme"], d["config"])
    json.dump(out, open(os.path.join(
        NT, d["scheme"], name), "w"), indent=1)
    for j in sorted(d["results"], key=float):
        r = d["results"][j]
        rows.append([d["scheme"], d["config"], j, "%.3f" % r["mean"],
                     "%.3f" % r["p50"], "%.3f" % r["p95"],
                     "%.3f" % r["p99"], "%.3f" % r["makespan"], ev])

with open(os.path.join(NT, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "config", "jps", "mean", "p50", "p95", "p99",
                "makespan", "evictions_total_run"])
    w.writerows(rows)

# three main lines (phase-2 pool, various engine modes)
for tag, src in [("mainForeStage", "sched_longcap_fcfs/result_chunk5120/"
                  "result_dynamic_chunk_longcap_fcfsmainForeStage_5120.json"),
                 ("mainFCFSnochunk", "sched_fcfs/result_chunk5120/"
                  "result_nochunk_fcfsmainFCFSnochunk_5120.json"),
                 ("mainLCnochunk", "sched_longcap_fcfs/result_chunk5120/"
                  "result_longcap_nochunk_longcap_fcfsmainLCnochunk_5120.json")]:
    try:
        d = json.load(open(os.path.join(HERE, src)))
    except Exception as e:
        print("MISSING", tag, e)
        continue
    d["evictions_total"] = evict_count(tag)
    json.dump(d, open(os.path.join(MAINS, tag + ".json"), "w"), indent=1)

print("== noTimeline sweep (per run: evictions) ==")
seen = set()
for r in rows:
    key = (r[0], r[1])
    if key not in seen:
        seen.add(key)
        print("%s+%s evictions=%s" % (r[0], r[1].replace("chunk", ""), r[8]))
print("== mains ==")
for f in sorted(glob.glob(os.path.join(MAINS, "*.json"))):
    d = json.load(open(f))
    print(os.path.basename(f), "evictions=%s" % d.get("evictions_total"),
          "jps=%s" % sorted(d["results"], key=float))
