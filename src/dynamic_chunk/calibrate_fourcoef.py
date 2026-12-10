#!/usr/bin/env python3
"""Four-coefficient step-time calibration, drift-immune, no reference files.

Model:  T(c, D) = t0 + a*c + beta*D + b*c*D   (ms)

Design
  Stage P (paired, drift-cancelling):  back-to-back (D_lo, D_hi) probe pairs
    at small c in {128, 256}.  Pair difference dT = (beta + b*c)*dD cancels
    slow machine drift (thermal/DVFS/cache), which is what buried beta in the
    grouped-by-D grid design.  Two c values separate beta from b.
  Stage S (c-sweep inside one time block): T vs c at fixed D_lo.  Theil-Sen
    over small c gives intercept I = t0 + beta*D_lo and slope S = a + b*D_lo.

Gates: beta > 0, t0 > 0, b > 0, a > 0, else exit(2) with diagnostics.
Output: brb_cache/native107_fourcoef.json (native measurements only).

Usage: python3 calibrate_fourcoef.py <gpu>
"""
import asyncio
import json
import os
import random
import sys

GPU = sys.argv[1] if len(sys.argv) > 1 else "0"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = GPU
os.environ["VLLM_USE_V1"] = "1"
os.environ.setdefault("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN", "flash_prefix_v2")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get(
    "LICHT_CAL_MODEL",
    "/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct")
DTYPE = os.environ.get("LICHT_CAL_DTYPE", "float16")
GMU = float(os.environ.get("CAL4_GMU", "0.9"))
MAX_MODEL_LEN = int(os.environ.get("CAL4_MAX_MODEL_LEN", "131072"))
MAX_BATCHED = int(os.environ.get("CAL4_MAX_BATCHED", "180224"))
CHUNK_THR = int(os.environ.get("CAL4_PREFIX_FILL", "8192"))

D_LO = int(os.environ.get("CAL4_D_LO", "65536"))
D_HI = int(os.environ.get("CAL4_D_HI", "122752"))
PAIR_CS = [int(x) for x in os.environ.get("CAL4_PAIR_CS", "256,512,1024").split(",")]
N_PAIRS = int(os.environ.get("CAL4_PAIRS", "40"))
SWEEP_CS = [int(x) for x in
            os.environ.get("CAL4_SWEEP_CS", "512,1024,2048,4096,8192").split(",")]
SWEEP_REPS = int(os.environ.get("CAL4_SWEEP_REPS", "10"))
D_SWEEP = int(os.environ.get("CAL4_D_SWEEP", "8192"))
A_SLOPE_CS = [int(x) for x in os.environ.get("CAL4_A_SLOPE_CS", "2048,4096,8192").split(",")]
T0_RES_CS = [int(x) for x in os.environ.get("CAL4_T0_RES_CS", "512,1024,2048").split(",")]

OUT = os.path.join(HERE, "brb_cache", "native107_fourcoef.json")
PROBE = OUT + ".steps.jsonl"


def theil_sen(xs, ys):
    import numpy as np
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



def main_sync():
    asyncio.run(main())


async def main():
    import numpy as np
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    open(PROBE, "w").close()
    os.environ["LICHT_BRB_PROBE"] = PROBE

    eargs = dict(
        model=MODEL, gpu_memory_utilization=GMU, tensor_parallel_size=1,
        pipeline_parallel_size=1, max_num_batched_tokens=MAX_BATCHED,
        enforce_eager=True, dtype=DTYPE, trust_remote_code=True,
        enable_chunked_prefill=True, enable_prefix_caching=True,
        long_prefill_token_threshold=CHUNK_THR, licht_v2=True,
        max_model_len=MAX_MODEL_LEN,
        additional_config={"ascend_scheduler_config": {
            "enabled": True, "enable_chunked_prefill": True}},
    )
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**eargs))
    print(f"ENGINE UP cal4 gpu={GPU} dtype={DTYPE} D_lo={D_LO} D_hi={D_HI} "
          f"pairs={N_PAIRS}x{PAIR_CS} sweep={SWEEP_CS}x{SWEEP_REPS}", flush=True)

    rng = random.Random(0)
    params = SamplingParams(max_tokens=1, temperature=0.0)
    reqno = 0
    issued = []          # ordered (tag, c, d) for every probe issued

    async def gen(tokens, rid):
        async for _ in engine.generate(
                TokensPrompt(prompt_token_ids=tokens), params, rid):
            pass

    async def probe(prefix, c, d, tag):
        nonlocal reqno
        suffix = [rng.randint(100, 30000) for _ in range(c)]
        await gen(prefix + suffix, f"cal4_{tag}_{reqno}_d{d}_c{c}")
        reqno += 1
        issued.append((tag, c, d))
        await asyncio.sleep(0.04)

    async def build(prefix, d):
        nonlocal reqno
        await gen(prefix, f"cal4_prefix_{reqno}_d{d}")
        reqno += 1
        await asyncio.sleep(0.2)

    pre_lo = [rng.randint(100, 30000) for _ in range(D_LO)]
    pre_hi = [rng.randint(100, 30000) for _ in range(D_HI)]
    print("building prefixes...", flush=True)
    await build(pre_lo, D_LO)
    await build(pre_hi, D_HI)

    # warm every probe shape once (op compile caches)
    print("warmup...", flush=True)
    for c in sorted(set(PAIR_CS + SWEEP_CS)):
        await probe(pre_lo, c, D_LO, "warm")
    for c in PAIR_CS:
        await probe(pre_hi, c, D_HI, "warm")

    # Stage P: strictly interleaved lo/hi pairs, random order inside each pair
    print("stage P: paired probes...", flush=True)
    for i in range(N_PAIRS):
        for c in PAIR_CS:
            if rng.random() < 0.5:
                await probe(pre_lo, c, D_LO, "plo")
                await probe(pre_hi, c, D_HI, "phi")
            else:
                await probe(pre_hi, c, D_HI, "phi")
                await probe(pre_lo, c, D_LO, "plo")

    # Stage S: fresh cache, rebuild D_lo, randomized c sweep in one block
    print("stage S: c-sweep...", flush=True)
    await engine.reset_prefix_cache()
    await asyncio.sleep(0.2)
    pre_sw = [rng.randint(100, 30000) for _ in range(D_SWEEP)]
    await build(pre_sw, D_SWEEP)
    for c in sorted(set(SWEEP_CS)):             # re-warm after reset
        await probe(pre_sw, c, D_SWEEP, "warm2")
    for _ in range(SWEEP_REPS):
        order = list(SWEEP_CS)
        rng.shuffle(order)
        for c in order:
            await probe(pre_sw, c, D_SWEEP, "sweep")

    await asyncio.sleep(0.5)
    engine.shutdown()

    # ---- match step rows to issued probes ---------------------------------
    rows = [json.loads(l) for l in open(PROBE) if l.strip()]
    rows = [r for r in rows if r.get("n_sched", 0) > 0 and r.get("dt", 0) > 0]
    probe_keys = {(c, d) for _, c, d in issued}
    rows = [r for r in rows
            if (int(r["sum_c"]), int(r["sum_ctx"])) in probe_keys]
    if len(rows) != len(issued):
        print(f"WARN row/issue mismatch rows={len(rows)} issued={len(issued)}",
              flush=True)
    from collections import defaultdict, deque
    want = defaultdict(deque)
    for tag, c, d in issued:
        want[(c, d)].append(tag)
    samples = defaultdict(list)       # (tag, c, d) -> [ms]
    for r in rows:
        key = (int(r["sum_c"]), int(r["sum_ctx"]))
        if want[key]:
            tag = want[key].popleft()
            samples[(tag, key[0], key[1])].append(float(r["dt"]) * 1000.0)

    # ---- Stage P analysis: beta and b from pair differences ---------------
    dD = float(D_HI - D_LO)
    diffs = {}
    for c in PAIR_CS:
        lo = samples[("plo", c, D_LO)]
        hi = samples[("phi", c, D_HI)]
        n = min(len(lo), len(hi))
        if n < 5:
            print(f"FAILED: too few pairs for c={c} (n={n})", flush=True)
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
        "model": MODEL, "dtype": DTYPE, "device": GPU,
        "chunk_attention_mode": os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"],
        "design": {"D_lo": D_LO, "D_hi": D_HI, "pair_cs": PAIR_CS,
                   "n_pairs": N_PAIRS, "sweep_cs": SWEEP_CS,
                   "sweep_reps": SWEEP_REPS,
                   "estimator": "paired OLS + joint OLS with e*C^2"},
        "t0_ms": t0_hat,
        "a_ms_per_tok": a_hat,
        "beta_r_ms_per_tok": beta_hat,
        "b_ms_per_c_ctx": b_hat,
        "brb": brb,
        "e_ms_per_c_sq": e_hat,
        "beta_ci95": beta_ci, "b_ci95": b_ci,
        "t0_ci95": t0_ci, "a_ci95": a_ci, "e_ci95": e_ci,
        "pair_diff_median_ms": {str(c): float(np.median(diffs[c]))
                                for c in PAIR_CS},
        "pair_diff_raw_ms": {str(c): diffs[c] for c in PAIR_CS},
        "sweep_median_ms": {str(c): v for c, v in sweep_med.items()},
        "floor_ms_at_min_c": floor_ms,
        "sweep_fit_full": {"intercept_ms": I_full, "slope_ms_per_tok": S_full},
        "derived": {"delta1_tok": (t0_hat / beta_hat) if beta_hat > 0 else None,
                    "delta2_tok": (a_hat / b_hat) if b_hat > 0 else None,
                    "e_over_b_half": (e_hat / (b_hat / 2.0))
                    if b_hat > 0 else None},
    }
    print(json.dumps({k: v for k, v in result.items()
                      if k != "pair_diff_raw_ms"}, indent=1), flush=True)

    ok = beta_hat > 0 and t0_hat > 0 and b_hat > 0 and a_hat > 0
    if not ok:
        print("CAL4 FAILED GATES: beta=%.3g t0=%.3g a=%.3g b=%.3g"
              % (beta_hat, t0_hat, a_hat, b_hat), flush=True)
        sys.exit(2)
    json.dump(result, open(OUT, "w"), indent=1)
    print("CAL4 OK -> " + OUT, flush=True)
    print("CAL4 brb=%.3f beta=%.4g [%.3g,%.3g] b=%.4g t0=%.2fms a=%.4g"
          % (brb, beta_hat, beta_ci[0], beta_ci[1], b_hat, t0_hat, a_hat),
          flush=True)


if __name__ == "__main__":
    import numpy as np  # noqa: F401  (fail fast if missing)
    main_sync()
