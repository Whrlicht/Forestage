#!/usr/bin/env python3
"""Merge the timeline-ON chunk sweep (original swp_* + resume swp_*r result
files) into one canonical file per (scheme, chunk) under
results_s521_timelineON/, plus a summary CSV.  Raw files stay in place."""
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_s521_timelineON")
os.makedirs(OUT, exist_ok=True)

merged = {}
sources = {}
for p in sorted(glob.glob(os.path.join(
        HERE, "sched_*", "result_chunk5120", "result_*swp_*.json"))):
    d = json.load(open(p))
    key = (d["scheme"], d["config"])
    merged.setdefault(key, {}).update(d["results"])
    sources.setdefault(key, []).append(os.path.relpath(p, HERE))

for (scheme, config), results in sorted(merged.items()):
    out = {
        "config": config, "scheme": scheme, "size": 5120,
        "workers": 2, "policy": "jsq", "arrival_seed": 0,
        "timeline_admission": "on",
        "note": ("fixed-chunk sweep WITH LICHTV2/V3 timeline admission "
                 "(ablation dataset, 2026-11-24); sjf+chunk16384 jps 15/20 "
                 "DNF (worker NPU OOM, activation memory)"),
        "merged_from": sources[(scheme, config)],
        "results": results,
    }
    name = "merged_%s_%s.json" % (scheme, config)
    json.dump(out, open(os.path.join(OUT, name), "w"), indent=1)

with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "config", "jps", "mean", "p50", "p95", "p99",
                "makespan"])
    for (scheme, config), results in sorted(merged.items()):
        for j in sorted(results, key=float):
            r = results[j]
            w.writerow([scheme, config, j, "%.3f" % r["mean"],
                        "%.3f" % r["p50"], "%.3f" % r["p95"],
                        "%.3f" % r["p99"], "%.3f" % r["makespan"]])

print("merged %d configs -> %s" % (len(merged), OUT))
for k in sorted(merged):
    print("  %s+%s: jps=%s" % (k[0], k[1].replace("chunk", ""),
                               sorted(merged[k], key=float)))
