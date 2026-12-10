#!/usr/bin/env python3
"""Exact replication of the paper's Appendix BRB microbenchmark protocol.

Protocol (per appendix):
  C in {256,512,1024,2048,4096}, D in {16384,32768,49152,65536,81920}
  bfloat16, prefix-v2 path.  Per D group: build prefix once, probe all
  (C, rep) in randomized order (1 warmup + 5 measured per cell), reset
  prefix cache between D groups.  Two-stage Theil-Sen:
    s(C) = TS slope of cell medians over D;   s(C) ~ beta + b*C.

Usage: python3 appendix_brb.py <gpu>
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
DTYPE = os.environ.get("LICHT_CAL_DTYPE", "bfloat16")
CS = [int(x) for x in os.environ.get("APPX_CS", "256,512,1024,2048,4096").split(",")]
DS = [int(x) for x in os.environ.get("APPX_DS",
     "16384,32768,49152,65536,81920").split(",")]
REPS, WARMUP = 5, 1
OUT = os.path.join(HERE, "brb_cache", "appendix_replication_107.json")
PROBE = OUT + ".steps.jsonl"


def theil_sen(xs, ys):
    import numpy as np
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    sl = [(y[j] - y[i]) / (x[j] - x[i])
          for i in range(len(x)) for j in range(i + 1, len(x)) if x[j] != x[i]]
    s = float(np.median(sl))
    return float(np.median(y - s * x)), s


async def main():
    import numpy as np
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    open(PROBE, "w").close()
    os.environ["LICHT_BRB_PROBE"] = PROBE
    eargs = dict(
        model=MODEL, gpu_memory_utilization=0.9, tensor_parallel_size=1,
        pipeline_parallel_size=1, max_num_batched_tokens=180224,
        enforce_eager=True, dtype=DTYPE, trust_remote_code=True,
        enable_chunked_prefill=True, enable_prefix_caching=True,
        long_prefill_token_threshold=8192, licht_v2=True,
        max_model_len=131072,
        additional_config={"ascend_scheduler_config": {
            "enabled": True, "enable_chunked_prefill": True}},
    )
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**eargs))
    print(f"ENGINE UP appendix-replication gpu={GPU} dtype={DTYPE} "
          f"C={CS} D={DS}", flush=True)

    rng = random.Random(0)
    params = SamplingParams(max_tokens=1, temperature=0.0)
    reqno = 0

    async def gen(tokens, rid):
        async for _ in engine.generate(
                TokensPrompt(prompt_token_ids=tokens), params, rid):
            pass

    order_log = []          # chronological (c, d) of probes
    for d in DS:
        prefix = [rng.randint(100, 30000) for _ in range(d)]
        await gen(prefix, f"appx_prefix_{reqno}_d{d}")
        reqno += 1
        await asyncio.sleep(0.2)
        plan = [(c, r) for c in CS for r in range(WARMUP + REPS)]
        rng.shuffle(plan)                       # randomized probe order
        for c, _ in plan:
            suffix = [rng.randint(100, 30000) for _ in range(c)]
            await gen(prefix + suffix, f"appx_{reqno}_d{d}_c{c}")
            reqno += 1
            order_log.append((c, d))
            await asyncio.sleep(0.04)
        await engine.reset_prefix_cache()
        print(f"D group {d} done", flush=True)
    await asyncio.sleep(0.5)
    engine.shutdown()

    rows = [json.loads(l) for l in open(PROBE) if l.strip()]
    rows = [r for r in rows if r.get("n_sched", 0) > 0 and r.get("dt", 0) > 0]
    keyset = {(c, d) for c in CS for d in DS}
    cells = {}
    for r in rows:
        key = (int(r["sum_c"]), int(r["sum_ctx"]))
        if key in keyset:
            cells.setdefault(key, []).append(float(r["dt"]) * 1000.0)

    med = {}
    for key, vals in cells.items():
        take = vals[-(WARMUP + REPS):]          # this D-group's probes
        med[key] = float(np.median(take[WARMUP:]))   # drop chronological warmup

    slopes, r2s = {}, {}
    for c in CS:
        pts = [(d, med[(c, d)]) for d in DS if (c, d) in med]
        if len(pts) < 4:
            continue
        i0, s = theil_sen([p[0] for p in pts], [p[1] for p in pts])
        pred = [i0 + s * p[0] for p in pts]
        y = [p[1] for p in pts]
        ssr = sum((a - b) ** 2 for a, b in zip(y, pred))
        sst = sum((a - np.mean(y)) ** 2 for a in y)
        slopes[c], r2s[c] = s, 1 - ssr / sst if sst > 0 else float("nan")

    xs = sorted(slopes)
    beta, b = theil_sen(xs, [slopes[c] for c in xs])
    brb = beta / b if b > 0 else float("nan")

    print("\n=== cell medians (ms) ===")
    for c in CS:
        print("C=%-5d " % c + "  ".join(
            "%8.1f" % med.get((c, d), float("nan")) for d in DS)
            + "   s=%.4e R2=%.4f" % (slopes.get(c, float("nan")),
                                     r2s.get(c, float("nan"))))
    print("\nimplied beta per C:")
    for c in xs:
        print("  C=%-5d s-bC = %+.3e" % (c, slopes[c] - b * c))
    print("\nAPPX RESULT beta=%.4e  b=%.4e  brb=%.3f" % (beta, b, brb))
    result = {
        "schema": "appendix_replication_v1", "model": MODEL, "dtype": DTYPE,
        "protocol": {"CS": CS, "DS": DS, "reps": REPS, "warmup": WARMUP,
                     "order": "randomized_within_D_group",
                     "fit": "two_stage_theil_sen"},
        "cell_median_ms": {f"c{c}_d{d}": med[(c, d)]
                           for (c, d) in sorted(med)},
        "slopes_ms_per_tok": {str(c): slopes[c] for c in xs},
        "slope_r2": {str(c): r2s[c] for c in xs},
        "beta_r_ms_per_tok": beta, "b_ms_per_c_ctx": b, "brb": brb,
    }
    json.dump(result, open(OUT, "w"), indent=1)
    print("WROTE " + OUT, flush=True)
    print("APPX " + ("OK beta>0" if beta > 0 else "NEGATIVE-BETA"), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
