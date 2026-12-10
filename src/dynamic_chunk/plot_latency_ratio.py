#!/usr/bin/env python3
"""Per-C-bin latency of each chunk config as % of no-chunk, per jps.
<100% = chunk better than no-chunk at that C; >100% = worse.
Usage: python plot_latency_ratio.py <scheme> <size> [C|L]
"""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEME, SIZE = sys.argv[1], int(sys.argv[2])
XAX = sys.argv[3] if len(sys.argv) > 3 else "C"
JPS = [2, 3, 4, 5, 6]
CHUNKS = [("chunk512", "c512", "#fdae6b"), ("chunk1024", "c1024", "#fd8d3c"),
          ("chunk2048", "c2048", "#e6550d"), ("chunk5120", "c5120", "#1f77b4")]

wl = json.load(open(os.path.join(HERE, "workloads.json")))[str(SIZE)]
C = np.array(wl["C"], float); L = np.array(wl["L"], float)
x = C if XAX == "C" else L

def load(c):
    p = os.path.join(HERE, "sched_%s" % SCHEME, "result_chunk%d" % SIZE, "result_%s_%d.json" % (c, SIZE))
    return json.load(open(p))["results"] if os.path.exists(p) else None

base = load("nochunk")
cfgs = [(c, lab, col, load(c)) for c, lab, col in CHUNKS if load(c) is not None]

edges = np.unique(np.percentile(x, np.linspace(0, 100, 9)))
ctr = 0.5 * (edges[:-1] + edges[1:])
idx = np.clip(np.digitize(x, edges) - 1, 0, len(ctr) - 1)

def binmean(lat):
    return np.array([lat[idx == b].mean() if (idx == b).any() else np.nan for b in range(len(ctr))])

plt.rcParams.update({"font.size": 10.5, "font.family": "sans-serif", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 130})
fig, ax = plt.subplots(1, len(JPS), figsize=(4.6 * len(JPS), 4.6), sharey=True)
for k, jps in enumerate(JPS):
    ax2 = ax[k].twinx(); ax2.hist(x, bins=40, color="#bbbbbb", alpha=0.4, zorder=0)
    ax2.set_yticks([]) if k != len(JPS)-1 else ax2.set_ylabel("count", color="#888")
    ax[k].set_zorder(2); ax[k].patch.set_visible(False)
    nb = binmean(np.array(base[str(jps)]["lat"], float))
    ax[k].axhline(100, color="#7f7f7f", ls="--", lw=1.5, label="no-chunk=100%")
    for c, lab, col, res in cfgs:
        r = binmean(np.array(res[str(jps)]["lat"], float)) / nb * 100.0
        ax[k].plot(ctr, r, "o-", color=col, lw=1.8, ms=4, label=lab)
    ax[k].set_xlabel("%s (tokens)" % XAX); ax[k].set_title("jps=%d" % jps)
    if k == 0:
        ax[k].set_ylabel("latency as %% of no-chunk"); ax[k].legend(fontsize=8, loc="upper left")
fig.suptitle("%s size=%d : chunk latency relative to no-chunk vs %s (<100%%=better)"
             % (SCHEME, SIZE, XAX), fontsize=12, fontweight="bold", y=1.0)
plt.tight_layout()
out = os.path.join(HERE, "sched_%s" % SCHEME, "latency_ratio_%s_%d.png" % (XAX, SIZE))
plt.savefig(out, bbox_inches="tight")
print("saved", out)
