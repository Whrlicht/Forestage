#!/usr/bin/env python3
"""Construct prefill workloads at 4 sizes (64/256/512/1024) and save to one
file (workloads.json).  Smaller sizes are nested prefixes of the 1024 set.

Distribution (agreed):
  C (new tokens) : lognormal, mode ~500, right-skew, long tail to ~24000.
  L (history KV) : deep lognormal (median ~13000), tail to ~64000.
  joint          : big-C  <->  shallow-L  (fresh big inputs have little
                   history); small-C <-> deep-L (agent multi-turn).
Each entry = (C, L): a prefill round computing C new tokens that attend to L
cached history tokens.  Block-aligned to 16.
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED  = 0
BLOCK = 16
SIZES = [64, 256, 512, 1024]
MAXN  = max(SIZES)

# C: lognormal, mode = exp(mu - sigma^2) ~= 500, clip [64, 24000]
C_MU, C_SIGMA, C_MIN, C_MAX = 7.425, 1.10, 64, 24000
# L: deep lognormal, median 13000, clip [0, 64000]
L_MEDIAN, L_SIGMA, L_MAX = 13000, 0.75, 64000
# freshness: P(shallow L) grows with C (big C -> fresh, small L)
def p_fresh(C):
    return np.clip(C / 16000.0, 0.0, 0.80)
FRESH_L_HI = 2000

def gen(n, seed=SEED):
    rng = np.random.default_rng(seed)
    C = np.clip(np.exp(rng.normal(C_MU, C_SIGMA, n)), C_MIN, C_MAX)
    L = np.clip(np.exp(rng.normal(math.log(L_MEDIAN), L_SIGMA, n)), 0, L_MAX)
    fresh = rng.random(n) < p_fresh(C)
    L[fresh] = rng.uniform(0, FRESH_L_HI, int(fresh.sum()))
    # remove the unrealistic "big C AND big L" combo: real big-C inputs are
    # fresh (L~0), so no request has both extreme C and extreme L at once
    # (that footprint=L+C monster was a generator artifact, not real traffic).
    both_big = (C > 8000) & (L > 8000)
    L[both_big] = rng.uniform(0, FRESH_L_HI, int(both_big.sum()))
    C = (C.astype(int) // BLOCK * BLOCK).clip(BLOCK)
    L = (L.astype(int) // BLOCK * BLOCK)
    return C, L

# generate the largest once; smaller sizes are nested prefixes
C_all, L_all = gen(MAXN)
out = {}
for n in SIZES:
    out[str(n)] = {"C": C_all[:n].tolist(), "L": L_all[:n].tolist()}

json.dump(out, open(os.path.join(HERE, "workloads.json"), "w"))

# brief stats
def pct(x, p): return int(np.percentile(x, p))
print("saved workloads.json  (nested: 64 ⊂ 256 ⊂ 512 ⊂ 1024)\n")
print("%-6s | %-32s | %-32s" % ("size", "C: median/p90/p95/max", "L: median/p90/p95/max"))
for n in SIZES:
    C = np.array(out[str(n)]["C"]); L = np.array(out[str(n)]["L"])
    nlongC = int((C > 4000).sum()); nshallowL = int((L < 2000).sum())
    print("%-6d | %5d /%6d /%6d /%6d        | %5d /%6d /%6d /%6d        "
          "  longC(>4k)=%d  shallowL(<2k)=%d" % (
        n, pct(C,50), pct(C,90), pct(C,95), C.max(),
        pct(L,50), pct(L,90), pct(L,95), L.max(), nlongC, nshallowL))
