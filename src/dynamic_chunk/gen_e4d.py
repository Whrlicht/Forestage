#!/usr/bin/env python3
"""E4-D (s523 final v2): composition-drift workload, wave-shaped pressure.

5 blocks x 1024 requests.  Per segment both knobs move (reviewer: "mixed
workload with changing ratios"):
  - D:C ratio k (L = k*C, block-aligned, cap 56K)
  - long-request count share (solved numerically to hit the target intensity)
Intensity targets (relative per-request cost vs the original 5.2.1 workload's
model cost 251 ms, whose MEASURED capacity is 10.2 rps):
  [1.00, 1.15, 0.75, 1.15, 1.00]  -> average ~1.0 == existing workload level,
  mid-trace valley, mild peaks; true rho@jps10 == intensity.
S3 (k=16, 0% long) is compute-light but KV-heavy (~17xC resident/request).
"""
import json
import numpy as np

T0, A, B = 31.9, 0.057, 5.7e-6
BASE_MS = 251.0          # original workload model cost (measured cap 10.2 rps)
BLOCK, L_CAP, SEED = 128, 57344, 42
PER = 1024
PLAN = [  # (name, k, long_share or None=solve, target_intensity)
    ("S1_k0",  0,  0.12, 1.00),
    ("S2_k4",  4,  None, 1.15),
    ("S3_k16", 16, 0.00, 0.75),
    ("S4_k8",  8,  None, 1.15),
    ("S5_k0",  0,  0.12, 1.00),
]
rng = np.random.default_rng(SEED)


def t_ms(c, l):
    return T0 + A * c + B * c * (l + c)


def sample(n, long_share, sscale=1.0):
    kind = rng.random(n) < long_share
    short = np.clip(rng.lognormal(np.log(2048 * sscale), 0.6, n), 256, 8192)
    longr = np.clip(rng.lognormal(np.log(12288), 0.8, n), 4096, 40960)
    return np.where(kind, longr, short).astype(int)


def seg_cost(k, long_share, cscale, sscale=1.0, n=20000):
    st = rng.bit_generator.state
    c = np.clip((sample(n, long_share, sscale) * cscale).astype(int), 128, 40960)
    l = np.minimum(c * k, L_CAP) // BLOCK * BLOCK if k else np.zeros_like(c)
    rng.bit_generator.state = st
    return t_ms(c, l).mean()


def main():
    # global C scale: anchor S1 (k=0, 12% long) at BASE_MS
    cscale = 1.0
    for _ in range(30):
        m = seg_cost(0, 0.12, cscale)
        if abs(m / BASE_MS - 1) < 0.004:
            break
        cscale *= BASE_MS / m
    print(f"global C scale = {cscale:.3f}  (S1 cost {seg_cost(0,0.12,cscale):.0f} ms)")

    C_all, L_all, SEG, meta = [], [], [], []
    for name, k, share, target in PLAN:
        sscale = 1.0
        if share is None:                      # solve long share by bisection
            lo, hi = 0.0, 0.30
            for _ in range(40):
                share = (lo + hi) / 2
                m = seg_cost(k, share, cscale)
                if m < target * BASE_MS:
                    lo = share
                else:
                    hi = share
        else:                                  # fixed share: tune short scale if needed
            m = seg_cost(k, share, cscale)
            if abs(m / (target * BASE_MS) - 1) > 0.03:
                for _ in range(30):
                    m = seg_cost(k, share, cscale, sscale)
                    r = target * BASE_MS / m
                    if abs(r - 1) < 0.01:
                        break
                    sscale *= r ** 0.8
        c = np.clip((sample(PER, share, sscale) * cscale).astype(int), 128, 40960)
        c = np.maximum((c // 16) * 16, 128)
        l = (np.minimum(c * k, L_CAP) // BLOCK * BLOCK).astype(int) if k else np.zeros(PER, dtype=int)
        mm = t_ms(c, l).mean()
        C_all.extend(int(x) for x in c); L_all.extend(int(x) for x in l)
        SEG.extend([name] * PER)
        meta.append({"name": name, "k": k, "long_share": round(float(share), 3),
                     "sscale": round(sscale, 3),
                     "meanC": float(c.mean()), "meanL": float(l.mean()),
                     "eff_DC": round(float((l / np.maximum(c, 1)).mean()), 1),
                     "mean_ms": round(float(mm), 1),
                     "intensity": round(float(mm / BASE_MS), 2),
                     "maxLC": int((c + l).max()),
                     "kv_tokens_per_req": int((c + l).mean())})
    print(f"{'seg':8s} {'k':>3} {'long%':>6} {'meanC':>6} {'meanL':>7} {'effDC':>5} "
          f"{'inten':>5} {'KV/req':>7} {'maxL+C':>7}  true-rho @5/9/10/15")
    tot = 0.0
    for m in meta:
        rhos = "/".join(f"{m['intensity'] * r / 10.2:.2f}" for r in [5, 9, 10, 15])
        print(f"{m['name']:8s} {m['k']:>3} {100*m['long_share']:>5.0f}% {m['meanC']:>6.0f} "
              f"{m['meanL']:>7.0f} {m['eff_DC']:>5} {m['intensity']:>5} "
              f"{m['kv_tokens_per_req']:>7} {m['maxLC']:>7}  {rhos}")
        tot += m["intensity"]
    print(f"average intensity = {tot/len(meta):.2f} (target ~1.0)")
    out = {"5120": {"C": C_all, "L": L_all, "SEG": SEG,
                    "META": {"segments": meta, "seed": SEED,
                             "base_ms": BASE_MS, "anchor": "S1==original workload cost"}}}
    json.dump(out, open("workloads_e4d.json", "w"))
    print("wrote workloads_e4d.json")


if __name__ == "__main__":
    main()
