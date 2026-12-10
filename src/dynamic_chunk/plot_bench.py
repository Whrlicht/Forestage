#!/usr/bin/env python3
"""Plot real-vLLM benchmark results (result_<config>_<size>.json)."""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 64
CONFIGS = [("nochunk", "no-chunk", "#7f7f7f", "o"),
           ("chunk512", "chunk 512", "#fdae6b", "s"),
           ("chunk1024", "chunk 1024", "#fd8d3c", "^"),
           ("chunk2048", "chunk 2048", "#e6550d", "D"),
           ("chunk5120", "chunk 5120", "#a63603", "v")]
JPS = [2, 3, 4, 5, 6]
data = {}
for c, *_ in CONFIGS:
    p = os.path.join(HERE, "result_chunk%d" % SIZE, "result_%s_%d.json" % (c, SIZE))
    if os.path.exists(p):
        data[c] = json.load(open(p))["results"]

plt.rcParams.update({"font.size": 11, "font.family": "sans-serif",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linestyle": "--", "axes.titlesize": 11,
    "axes.titleweight": "bold", "figure.dpi": 140})
fig, ax = plt.subplots(1, 4, figsize=(21, 5))
for met, axi, ttl in [("sum", 0, "Σ total latency"), ("p50", 1, "p50 latency"),
                      ("p95", 2, "p95 latency"), ("makespan", 3, "makespan (trace time)")]:
    for c, lab, col, mk in CONFIGS:
        if c not in data:
            continue
        ys = [data[c][str(j)][met] for j in JPS]
        ax[axi].plot(JPS, ys, mk + "-", color=col, lw=2, ms=6, label=lab)
    ax[axi].set_xlabel("arrival rate jps (req/s)")
    ax[axi].set_ylabel("%s (s)" % met)
    ax[axi].set_title("(%s) %s vs load" % ("abcd"[axi], ttl))
    ax[axi].set_xticks(JPS)
    if axi == 0:
        ax[axi].legend(fontsize=9)
fig.suptitle("Real-vLLM prefill scheduling: no-chunk vs chunk sizes  "
             "[size=%d, synthetic-history workload, licht timeline + log(LC+C^2)]" % SIZE,
             fontsize=12, fontweight="bold", y=1.0)
plt.tight_layout()
out = os.path.join(HERE, "result_chunk%d" % SIZE, "bench_%d.png" % SIZE)
plt.savefig(out, bbox_inches="tight")
print("saved", out)
