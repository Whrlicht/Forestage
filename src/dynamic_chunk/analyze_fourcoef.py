#!/usr/bin/env python3
"""Offline analysis for calibrate_fourcoef.py runs.

Replays the deterministic (seed 0) probe plan to reconstruct the issued
sequence, then matches it against the persisted steps.jsonl and runs the
same estimators and gates.  No engine, instant.

Usage: python3 analyze_fourcoef.py [steps.jsonl] [out.json]
"""
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D_LO = int(os.environ.get("CAL4_D_LO", "8192"))
D_HI = int(os.environ.get("CAL4_D_HI", "122752"))
PAIR_CS = [int(x) for x in os.environ.get("CAL4_PAIR_CS", "1024,2048,3072").split(",")]
N_PAIRS = int(os.environ.get("CAL4_PAIRS", "40"))
SWEEP_CS = [int(x) for x in
            os.environ.get("CAL4_SWEEP_CS", "512,1024,2048,4096,8192").split(",")]
SWEEP_REPS = int(os.environ.get("CAL4_SWEEP_REPS", "10"))
D_SWEEP = int(os.environ.get("CAL4_D_SWEEP", "8192"))
A_SLOPE_CS = [int(x) for x in os.environ.get("CAL4_A_SLOPE_CS", "2048,4096,8192").split(",")]
T0_RES_CS = [int(x) for x in os.environ.get("CAL4_T0_RES_CS", "512,1024,2048").split(",")]

PROBE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "brb_cache", "native107_fourcoef.json.steps.jsonl")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    HERE, "brb_cache", "native107_fourcoef.json")


def theil_sen(xs, ys):
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    slopes = [(y[j] - y[i]) / (x[j] - x[i])
              for i in range(len(x)) for j in range(i + 1, len(x))
              if x[j] != x[i]]
    s = float(np.median(slopes))
    return float(np.median(y - s * x)), s

def sweep_med_of(samples):
    """Median step time at each swept C, at the fixed sweep prefix length."""
    return {c: float(np.median(samples[("sweep", c, D_SWEEP)]))
            for c in SWEEP_CS if samples[("sweep", c, D_SWEEP)]}


def _fit(med, sweep_med):
    """Estimate (beta, b, t0, a, e) from the two stages.

    Stage P: differencing a probe pair at the same C cancels every term that
    does not depend on D, leaving (beta + b*C)*dD.  Least squares over C.
    Stage S: at fixed D, subtract the calibrated beta*D and b*C*D, then fit
    t0 + a*C + e*C^2 jointly over the WHOLE swept range.  The e*C^2 term is
    the chunk's own causal self-attention (expect e ~ b/2); without it the
    quadratic growth of the sweep is absorbed into the intercept and t0 comes
    out negative.
    """
    dD = float(D_HI - D_LO)
    x = np.asarray(PAIR_CS, dtype=float)
    y = np.asarray([med[c] for c in PAIR_CS], dtype=float)
    co = np.linalg.lstsq(np.column_stack([np.ones_like(x), x]), y,
                         rcond=None)[0]
    beta_hat, b_hat = co[0] / dD, co[1] / dD

    cs = sorted(sweep_med)
    C = np.asarray(cs, dtype=float)
    T = np.asarray([sweep_med[c] for c in cs], dtype=float)
    resid = T - beta_hat * D_SWEEP - b_hat * C * D_SWEEP
    co2 = np.linalg.lstsq(np.column_stack([np.ones_like(C), C, C ** 2]),
                          resid, rcond=None)[0]
    t0_hat, a_hat, e_hat = (float(v) for v in co2)
    return float(beta_hat), float(b_hat), t0_hat, a_hat, e_hat



def replay_plan():
    """Mirror of main()'s rng consumption; returns ordered (tag, c, d)."""
    rng = random.Random(0)
    issued = []

    def draw(n):
        for _ in range(n):
            rng.randint(100, 30000)

    draw(D_LO)                      # pre_lo tokens
    draw(D_HI)                      # pre_hi tokens
    # builds consume no extra draws
    for c in sorted(set(PAIR_CS + SWEEP_CS)):     # warm @ lo
        draw(c)
        issued.append(("warm", c, D_LO))
    for c in PAIR_CS:                              # warm @ hi
        draw(c)
        issued.append(("warm", c, D_HI))
    for _ in range(N_PAIRS):                       # stage P
        for c in PAIR_CS:
            if rng.random() < 0.5:
                draw(c)
                issued.append(("plo", c, D_LO))
                draw(c)
                issued.append(("phi", c, D_HI))
            else:
                draw(c)
                issued.append(("phi", c, D_HI))
                draw(c)
                issued.append(("plo", c, D_LO))
    draw(D_SWEEP)                                  # pre_sw tokens
    for c in sorted(set(SWEEP_CS)):                # warm2
        draw(c)
        issued.append(("warm2", c, D_SWEEP))
    for _ in range(SWEEP_REPS):                    # sweep
        order = list(SWEEP_CS)
        rng.shuffle(order)
        for c in order:
            draw(c)
            issued.append(("sweep", c, D_SWEEP))
    return issued


def main():
    issued = replay_plan()
    rows = [json.loads(l) for l in open(PROBE) if l.strip()]
    rows = [r for r in rows if r.get("n_sched", 0) > 0 and r.get("dt", 0) > 0]
    probe_keys = {(c, d) for _, c, d in issued}
    rows = [r for r in rows
            if (int(r["sum_c"]), int(r["sum_ctx"])) in probe_keys]
    print("rows=%d issued=%d" % (len(rows), len(issued)))

    from collections import defaultdict, deque
    want = defaultdict(deque)
    for tag, c, d in issued:
        want[(c, d)].append(tag)
    samples = defaultdict(list)
    for r in rows:
        key = (int(r["sum_c"]), int(r["sum_ctx"]))
        if want[key]:
            tag = want[key].popleft()
            samples[(tag, key[0], key[1])].append(float(r["dt"]) * 1000.0)

    dD = float(D_HI - D_LO)
    diffs = {}
    for c in PAIR_CS:
        lo = samples[("plo", c, D_LO)]
        hi = samples[("phi", c, D_HI)]
        n = min(len(lo), len(hi))
        print("pairs c=%d n=%d" % (c, n))
        if n < 5:
            print("FAILED: too few pairs for c=%d" % c)
            sys.exit(2)
        diffs[c] = [hi[k] - lo[k] for k in range(n)]
    med = {c: float(np.median(diffs[c])) for c in PAIR_CS}
    beta_hat, b_hat, t0_hat, a_hat, e_hat = _fit(med, sweep_med_of(samples))

    boots = []
    _rng = np.random.default_rng(0)
    for _ in range(4000):
        dm = {c: float(np.median(_rng.choice(diffs[c], len(diffs[c]))))
              for c in PAIR_CS}
        sm = {c: float(np.median(_rng.choice(
                  samples[("sweep", c, D_SWEEP)],
                  len(samples[("sweep", c, D_SWEEP)]))))
              for c in SWEEP_CS if samples[("sweep", c, D_SWEEP)]}
        try:
            boots.append(_fit(dm, sm))
        except Exception:
            pass
    def _ci(i):
        v = [x[i] for x in boots]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    beta_ci, b_ci, t0_ci, a_ci, e_ci = (_ci(i) for i in range(5))
    sweep_med = sweep_med_of(samples)
    floor_ms = sweep_med.get(min(SWEEP_CS))

    brb = beta_hat / b_hat if b_hat > 0 else float("nan")

    result = {
        "schema": "native_fourcoef_v1",
        "dtype": os.environ.get("LICHT_CAL_DTYPE", "float16"),
        "chunk_attention_mode": "flash_prefix_v2",
        "design": {"D_lo": D_LO, "D_hi": D_HI, "pair_cs": PAIR_CS,
                   "n_pairs": N_PAIRS, "sweep_cs": SWEEP_CS,
                   "sweep_reps": SWEEP_REPS, "d_sweep": D_SWEEP},
        "t0_ms": t0_hat, "a_ms_per_tok": a_hat,
        "beta_r_ms_per_tok": beta_hat, "b_ms_per_c_ctx": b_hat, "brb": brb,
        "e_ms_per_c_sq": e_hat,
        "beta_ci95": beta_ci, "b_ci95": b_ci,
        "t0_ci95": t0_ci, "a_ci95": a_ci, "e_ci95": e_ci,
        "pair_diff_median_ms": {str(c): med[c] for c in PAIR_CS},
        "sweep_median_ms": {str(c): v for c, v in sweep_med.items()},
        "floor_ms_at_min_c": floor_ms,
        "derived": {"delta1_tok": (t0_hat / beta_hat) if beta_hat > 0 else None,
                    "delta2_tok": (a_hat / b_hat) if b_hat > 0 else None,
                    "e_over_b_half": (e_hat / (b_hat / 2.0))
                    if b_hat > 0 else None},
    }
    print(json.dumps(result, indent=1))
    ok = beta_hat > 0 and t0_hat > 0 and b_hat > 0 and a_hat > 0
    if not ok:
        print("CAL4 FAILED GATES: beta=%.3g t0=%.3g a=%.3g b=%.3g"
              % (beta_hat, t0_hat, a_hat, b_hat))
        sys.exit(2)
    json.dump(result, open(OUT, "w"), indent=1)
    print("CAL4 OK -> " + OUT)
    print("CAL4 brb=%.3f beta=%.4g [%.3g,%.3g] b=%.4g t0=%.2fms a=%.4g"
          % (brb, beta_hat, beta_ci[0], beta_ci[1], b_hat, t0_hat, a_hat))


if __name__ == "__main__":
    main()
