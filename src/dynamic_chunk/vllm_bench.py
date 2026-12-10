#!/usr/bin/env python3
"""Real-vLLM prefill scheduling benchmark — one (config) per process.

Usage:  python vllm_bench.py <config> <size> <scheme> <gpu>
  config: nochunk | cachehit_nochunk | prefixv2_nochunk | chunk512 | chunk1024 | chunk2048 | chunk5120
  size  : key into workloads.json (e.g. 256)
  scheme: guard | sjf | hunger | fcfs   (admission/priority strategy, env-gated)
  gpu   : CUDA device id

All configs run under the LICHT timeline scheduler (licht_v2) so the only
difference is the chunk size; nochunk = long_prefill_token_threshold=0 (each
request prefilled in one step).  This removes the no-chunk-vs-chunk scheduler
confound — every config uses the same `scheme` for ordering/admission.

Synthetic history: request_id "exp_{i}_L{L}_..." => scheduler treats first L
prompt tokens as already-computed (L+C blocks resident = real memory pressure),
forwards only the last C tokens.  max_tokens=1 (pure prefill).

Poisson arrivals at rate jps in {2,3,4,5,6}.  Per-request latency = arrival->
finish.  Writes sched_<scheme>/result_chunk<size>/result_<config>_<size>.json
"""
import os, sys, json, asyncio, time, random

CONFIG, SIZE, SCHEME, GPU = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
# Protocol default (rerun_plan_s521.md §1): flash_prefix_v2 for EVERY config —
# the ascend default (splitfuse) benchmarks the wrong operator and is slow.
# Config branches below may still force/pop it (e.g. cachehit_nochunk A/B),
# and an explicit caller env always wins over this setdefault.
os.environ.setdefault("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN", "flash_prefix_v2")
# ``longcap_*`` is a scheduling policy, not merely a bundle of tuning
# variables.  Keep the familiar ``... fcfs ...`` CLI spelling for the
# explicit longcap configs.  ``dynamic_chunk fcfs`` must remain *pure FCFS*
# so scheduler-algorithm A/B experiments are not silently converted to
# longcap_fcfs.
if (CONFIG in ("longcap_nochunk", "longcap_legacy_nochunk",
               "dynamic_legacy_reservations")
        and SCHEME == "fcfs"):
    SCHEME = "longcap_fcfs"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = GPU
os.environ["VLLM_USE_V1"] = "1"
os.environ["LICHT_SCHED_SCHEME"] = SCHEME
# LAPS baseline: dual-queue short/long scheduling, no dynamic chunking or
# LICHT longcap policy.  The scheduler classifies by effective prefill work
# (total prompt tokens minus predicted KV hits).
if SCHEME == "laps":
    os.environ["LICHT_LAPS_ENABLE"] = "1"
    os.environ.setdefault("LICHT_LAPS_THRESHOLD", "256")
    for _k in ("LICHT_DYN_CHUNK", "LICHT_DYN_KMAX",
               "LICHT_DYN_CHUNK_ALIGN", "LICHT_LONGCAP_ORDER",
               "LICHT_LONG_THETA", "LICHT_LONG_C", "LICHT_LONG_RESV",
               "LICHT_LONGCAP_FCFS_BREAK", "LICHT_LONGCAP_FOOTPRINT"):
        os.environ.pop(_k, None)
# FlowPrefill-approx baseline: strict short-first with chunk-boundary
# preemption of running longs (operator-level preemption approximated at
# chunk granularity).  Pair with a fixed-chunk config (e.g. chunk2048); the
# chunk size is the preemption-latency knob.  No LICHT timeline admission,
# no longcap, no dynamic chunking.
if SCHEME == "flowprefill":
    os.environ["LICHT_FLOW_ENABLE"] = "1"
    os.environ.setdefault("LICHT_FLOW_THR", "5120")
    os.environ["LICHT_SCHED_HIT_PRED"] = "1"
    os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = "flash_prefix_v2"
    for _k in ("LICHT_DYN_CHUNK", "LICHT_DYN_KMAX",
               "LICHT_DYN_CHUNK_ALIGN", "LICHT_LONGCAP_ORDER",
               "LICHT_LONG_THETA", "LICHT_LONG_C", "LICHT_LONG_RESV",
               "LICHT_LONGCAP_FCFS_BREAK", "LICHT_LONGCAP_FOOTPRINT",
               "LICHT_LAPS_ENABLE"):
        os.environ.pop(_k, None)

# Keep scheduler/phase traces isolated per run.  These files are the source
# of truth for separating arrival->admit queue delay from actual execution
# time; sharing the old default path made concurrent NPU runs overwrite each
# other's evidence.
_trace_tag = os.environ.get("LICHT_OUT_TAG", "run")
_trace_root = os.path.join(HERE if "HERE" in globals() else
                           os.path.dirname(os.path.abspath(__file__)),
                           "runs", "%s_gpu%s" % (_trace_tag, GPU))
os.makedirs(_trace_root, exist_ok=True)
os.environ["RUN_OUTPUT_DIR"] = _trace_root
os.environ["LICHT_TRACE"] = os.path.join(_trace_root, "request_trace.jsonl")
os.environ["LICHT_V3_KQUEUE_ACTUAL_LOG"] = os.path.join(
    _trace_root, "kqueue_actual.jsonl")
os.environ["LICHT_STEP_PHASE_TRACE"] = "1"

# optional 5th arg: comma-separated jps list (default full sweep 2-6)
def _parse_jps(value: str):
    parsed = float(value)
    return int(parsed) if parsed.is_integer() else parsed


JPS_LIST = ([_parse_jps(x) for x in sys.argv[5].split(",")]
            if len(sys.argv) > 5 else [2, 3, 4, 5, 6])


def _jps_label(jps) -> str:
    return f"{float(jps):g}"
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get(
    "LICHT_BENCH_MODEL",
    "/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct")
# Defaults frozen to the 5.2 rerun protocol (rerun_plan_s521.md §1): the
# production prefill launcher's engine config.  Every value stays overridable
# so an explicit sweep can move one knob without touching the rest.
MAX_MODEL_LEN = int(os.environ.get("LICHT_BENCH_MAX_MODEL_LEN", "125440"))
MAX_BATCHED_TOKENS = int(
    os.environ.get("LICHT_BENCH_MAX_BATCHED_TOKENS", "125440"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("LICHT_BENCH_GMU", "0.75"))
BENCH_DTYPE = os.environ.get("LICHT_BENCH_DTYPE", "bfloat16")
# Materializing every historical prefix consumes the finite KV cache (the
# 1024-request workload has far more prefix tokens than fit concurrently).
# Keep it opt-in for small prefix-reuse smoke tests; the scheduling comparison
# uses full prompts by default so all requests can make progress.
REAL_PREFIX = os.environ.get("LICHT_BENCH_REAL_PREFIX", "1") == "1"
SYNTHETIC_PREFIX = os.environ.get("LICHT_BENCH_SYNTHETIC_PREFIX", "1") == "1"
SYNTHETIC_WARMUP = os.environ.get("LICHT_BENCH_SYNTHETIC_WARMUP", "0") == "1"
if SYNTHETIC_PREFIX:
    os.environ["LICHT_SYNTHETIC_PREFIX_KV"] = "1"
    REAL_PREFIX = SYNTHETIC_WARMUP
# dynamic chunk (nochunk base + LICHT_DYN_CHUNK=<mode>).
#   dynamic_chunk = the chosen formula C; dynA/dynB/dynC/dynD = the 4 variants.
if CONFIG in ("dynamic_chunk", "dynamic_legacy_reservations",
              "longcap_nochunk", "longcap_legacy_nochunk"):
    os.environ["LICHT_DYN_CHUNK"] = "C"
    os.environ["LICHT_DYN_KMAX"] = os.environ.get("LICHT_BENCH_DYN_KMAX", "16")
    os.environ["LICHT_DYN_CHUNK_ALIGN"] = "128"
    os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = "flash_prefix_v2"
    os.environ.setdefault("LICHT_DYN_BRB_FILE", os.path.join(
        HERE, "brb_cache", "brb_30a03a7af2d60cb0.json"))
    os.environ["LICHT_DYN_PIN_CAP"] = "0"
    os.environ["LICHT_SCHED_HIT_PRED"] = "1"
    # Longcap admission/reservation knobs are enabled only for an explicit
    # longcap scheme.  In particular, dynamic_chunk + fcfs/sjf/... must be a
    # clean ordering A/B and must not inherit longcap behavior implicitly.
    if SCHEME in ("longcap_sjf", "longcap_fcfs"):
        os.environ["LICHT_LONGCAP_ORDER"] = os.environ.get(
            "LICHT_BENCH_LONGCAP_ORDER", "long")
        os.environ["LICHT_LONG_THETA"] = os.environ.get(
            "LICHT_BENCH_LONG_THETA", "0.3")
        os.environ["LICHT_SHORT_RESERVE"] = "0.2"
        os.environ["LICHT_LONG_C"] = os.environ.get(
            "LICHT_BENCH_LONG_C", "5120")
        os.environ["LICHT_LONGCAP_FOOTPRINT"] = "1"
        os.environ["LICHT_LONG_RESV"] = "1"
        os.environ["LICHT_LONGCAP_FCFS_BREAK"] = "1"
        os.environ["LICHT_LONG_THETA_RELAX"] = "1"
        os.environ["LICHT_LONG_THETA_RELAX_CAP"] = os.environ.get(
            "LICHT_BENCH_LONG_THETA_RELAX_CAP", "0.8")
    if CONFIG in ("dynamic_legacy_reservations", "longcap_legacy_nochunk"):
        os.environ["LICHT_RESERVATION_LEGACY"] = "1"
    if CONFIG in ("longcap_nochunk", "longcap_legacy_nochunk"):
        # Production --prefill-opt + --no-chunk: retain longcap/reservation
        # admission, but run each accepted prefill in one scheduler step.
        os.environ.pop("LICHT_DYN_CHUNK", None)
        os.environ.pop("LICHT_DYN_KMAX", None)
        os.environ.pop("LICHT_DYN_CHUNK_ALIGN", None)
        CHUNK_THR = MAX_MODEL_LEN
    else:
        CHUNK_THR = 0
elif CONFIG.startswith("dyn"):
    os.environ["LICHT_DYN_CHUNK"] = CONFIG[3:]          # dynA -> A
    if os.environ["LICHT_DYN_CHUNK"] == "C":
        os.environ["LICHT_DYN_KMAX"] = "8"
        os.environ["LICHT_DYN_CHUNK_ALIGN"] = "128"
    CHUNK_THR = 0
else:
    os.environ.pop("LICHT_DYN_CHUNK", None)
    os.environ.pop("LICHT_DYN_KMAX", None)
    os.environ.pop("LICHT_DYN_CHUNK_ALIGN", None)
    # vLLM expands threshold=0 to its native 4% threshold (3600 here), so
    # use max_model_len to make this benchmark's `nochunk` truly one-shot.
    CHUNK_THR = (MAX_MODEL_LEN if CONFIG in ("nochunk", "cachehit_nochunk", "prefixv2_nochunk", "nochunk_strict", "laps_nochunk")
                 else int(CONFIG.replace("chunk", "")))

# Fixed-chunk longcap runs (chunk512, chunk1024, ...) use the same longcap
# admission/reservation policy as dynamic_chunk.  Historically the block
# above only enabled these knobs for dynamic/longcap_nochunk configs, which
# meant passing ``longcap_fcfs`` with a fixed chunk silently ran without the
# longcap policy.  Keep explicit environment overrides intact while filling
# in the production defaults for fixed chunks.
if (CONFIG.startswith("chunk")
        and SCHEME in ("longcap_sjf", "longcap_fcfs")):
    # Match the dynamic/longcap_nochunk policy path: hit prediction enables
    # short-request backfill after a long-lane admission rejection, while
    # PrefixV2 keeps fixed-chunk and dynamic-chunk attention comparable.
    os.environ["LICHT_SCHED_HIT_PRED"] = "1"
    os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = "flash_prefix_v2"
    os.environ["LICHT_LONGCAP_ORDER"] = os.environ.get(
        "LICHT_BENCH_LONGCAP_ORDER", "long")
    os.environ["LICHT_LONG_THETA"] = os.environ.get(
        "LICHT_BENCH_LONG_THETA", "0.3")
    os.environ["LICHT_SHORT_RESERVE"] = os.environ.get(
        "LICHT_BENCH_SHORT_RESERVE", "0.2")
    os.environ["LICHT_LONG_C"] = os.environ.get(
        "LICHT_BENCH_LONG_C", "5120")
    os.environ["LICHT_LONGCAP_FOOTPRINT"] = os.environ.get(
        "LICHT_BENCH_LONGCAP_FOOTPRINT", "1")
    os.environ["LICHT_LONG_RESV"] = os.environ.get(
        "LICHT_BENCH_LONG_RESV", "1")
    os.environ["LICHT_LONGCAP_FCFS_BREAK"] = os.environ.get(
        "LICHT_BENCH_LONGCAP_FCFS_BREAK", "1")
    os.environ["LICHT_LONG_THETA_RELAX"] = os.environ.get(
        "LICHT_BENCH_LONG_THETA_RELAX", "1")
    os.environ["LICHT_LONG_THETA_RELAX_CAP"] = os.environ.get(
        "LICHT_BENCH_LONG_THETA_RELAX_CAP", "0.8")

if CONFIG in ("nochunk", "cachehit_nochunk", "prefixv2_nochunk", "nochunk_strict", "laps_nochunk", "longcap_nochunk",
              "longcap_legacy_nochunk"):
    # Match --prefill-fcfs --no-chunk: FCFS priority with real hit prediction,
    # no longcap stack, and a threshold above every prompt length.
    os.environ["LICHT_SCHED_HIT_PRED"] = "1"
    # Correct partial-prefix path for no-chunk A/B: use PrefixV2 when the
    # effective prefix is 128-aligned, otherwise attention_v1 falls back to FIA.
    # Match the production launcher switch: legacy qlens is opt-in for the
    # no-chunk A/B; the default no-chunk path forces PrefixV2 for aligned hits.
    _legacy_qlens = os.environ.get("LICHT_FORCE_LEGACY_QLENS", "0") == "1"
    _force_prefix_cachehit = (CONFIG in ("nochunk", "prefixv2_nochunk", "laps_nochunk")
                               and not _legacy_qlens)
    if CONFIG == "cachehit_nochunk" or _legacy_qlens:
        os.environ.pop("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN", None)
        os.environ.pop("LICHT_FORCE_PREFIX_FOR_CACHEHIT", None)
    else:
        os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = "flash_prefix_v2"
        os.environ.pop("LICHT_FORCE_PREFIX_FOR_CACHEHIT", None)
    if CONFIG in ("nochunk", "cachehit_nochunk", "prefixv2_nochunk", "nochunk_strict"):
        for key in ("LICHT_LONGCAP_ORDER", "LICHT_LONG_THETA",
                    "LICHT_SHORT_RESERVE", "LICHT_LONG_C", "LICHT_LONG_RESV",
                    "LICHT_LONGCAP_FCFS_BREAK", "LICHT_DYN_CHUNK",
                    "LICHT_DYN_KMAX", "LICHT_DYN_CHUNK_ALIGN"):
            os.environ.pop(key, None)
    # Diagnostic A/B: keep one-shot scheduling but route a partial prefix
    # through the correct PrefixV2 path instead of the legacy qlens path.
    if (CONFIG in ("longcap_nochunk", "longcap_legacy_nochunk")
            and os.environ.get("LICHT_FORCE_PREFIX_FOR_CACHEHIT") == "1"):
        os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = "flash_prefix_v2"
    if CONFIG == "nochunk_strict":
        os.environ["LICHT_FCFS_STRICT"] = "1"

# PrefixV2 needs the Ascend scheduler capability enabled even in a logical
# no-chunk run.  ``CHUNK_THR == MAX_MODEL_LEN`` keeps every prompt in one
# scheduler step; this flag only selects the correctness-preserving PrefixV2
# metadata/attention path instead of the legacy PrefillCacheHit qlens path.
ENABLE_CHUNKED_PREFILL = CONFIG not in ("nochunk", "cachehit_nochunk", "nochunk_strict")
# LAPS is logically nochunk but intentionally keeps the Ascend chunked
# scheduler capability enabled so the PrefixV2 kernel path matches serving.
if SCHEME == "laps":
    ENABLE_CHUNKED_PREFILL = True
ASCEND_ADDITIONAL_CONFIG = (
    {"ascend_scheduler_config": {
        "enabled": True,
        "enable_chunked_prefill": True,
    }} if ENABLE_CHUNKED_PREFILL else {})

EFFECTIVE_MAX_BATCHED_TOKENS = MAX_BATCHED_TOKENS
# Concurrency cap knob (TetriInfer PrefillSchedBatch-style) for the cap
# sweep / killer figure.  Default 256 = historical behavior (effectively
# uncapped for this workload).
EFFECTIVE_MAX_NUM_SEQS = int(os.environ.get("LICHT_BENCH_MAX_NUM_SEQS", "256"))

# Engine mode: which LICHT flag the engine is built with.  Two modes
# (see rerun_plan_s521.md §1b):
#   v3 = --licht-v3 (LICHTV2 timeline admission).  DEFAULT for everything.
#        This is the "normal" historical state (bench used to hardcode
#        licht_v3=True).  The longcap short-backfill / strict-FCFS logic is
#        gated only on LICHT_SCHED_SCHEME + HIT_PRED + FCFS_BREAK (NOT on
#        engine mode), so v1 and v3 pick requests identically; v3 adds the
#        timeline admission on top.
#   v1 = --licht (score-based picker) with NATIVE vLLM watermark admission
#        (no timeline).  Used ONLY to run the tuned-fixed-chunk baselines
#        WITHOUT timeline, so "fixed chunk + native admission" (main-figure
#        envelope) can be contrasted with "fixed chunk + timeline" (v3,
#        admission ablation).
# Default = v3 for ALL lines.  Fixed-chunk no-timeline runs set
# LICHT_BENCH_ENGINE_MODE=v1 explicitly.
ENGINE_MODE = os.environ.get("LICHT_BENCH_ENGINE_MODE", "v3")

import numpy as np
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm import SamplingParams

# Allow benchmark callers to select an alternate workload manifest (for
# example workloads_swebench.json) without replacing the repository default.
_workload_file = os.environ.get("LICHT_BENCH_WORKLOAD", "workloads.json")
if not os.path.isabs(_workload_file):
    _workload_file = os.path.join(HERE, _workload_file)
wl = json.load(open(_workload_file))[str(SIZE)]
Cs, Ls = wl["C"], wl["L"]
# Diagnostic mode: replay an explicit subset as one simultaneous arrival
# batch. This is used to reproduce a scheduler trace step with its original
# mixed L/C shapes without changing the normal benchmark behavior.
_indices = os.environ.get("LICHT_BENCH_INDICES")
if _indices:
    _selected = [int(x) for x in _indices.split(",")]
    Cs = [Cs[i] for i in _selected]
    Ls = [Ls[i] for i in _selected]
N = len(Cs)
BURST_ARRIVALS = os.environ.get("LICHT_BENCH_BURST") == "1"
if BURST_ARRIVALS:
    os.environ["LICHT_BENCH_BURST_EXPECTED"] = str(N)
_max_inflight_raw = os.environ.get("LICHT_BENCH_MAX_INFLIGHT", "256")
MAX_INFLIGHT = int(_max_inflight_raw) if _max_inflight_raw else 0

def _build_engine():
    args = AsyncEngineArgs(
        model=MODEL, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=EFFECTIVE_MAX_BATCHED_TOKENS,
        max_num_seqs=EFFECTIVE_MAX_NUM_SEQS, enforce_eager=True,
        dtype=BENCH_DTYPE,
        trust_remote_code=True, enable_chunked_prefill=ENABLE_CHUNKED_PREFILL,
        long_prefill_token_threshold=CHUNK_THR,
        licht=(ENGINE_MODE == "v1"), licht_v3=(ENGINE_MODE == "v3"),
        additional_config=ASCEND_ADDITIONAL_CONFIG)
    engine = AsyncLLM.from_engine_args(args)
    print("ENGINE UP config=%s size=%d scheme=%s gpu=%s thr=%d mode=%s"
          % (CONFIG, SIZE, SCHEME, GPU, CHUNK_THR, ENGINE_MODE), flush=True)
    return engine


def _build_prompts():
    # Keep the RNG consumption order identical to the historical inline code
    # so request content is bit-identical between single-GPU main() runs and
    # router/serve-mode workers.
    rng = random.Random(0)
    common = [rng.randint(100, 30000) for _ in range(max(Ls))]
    if SYNTHETIC_PREFIX:
        # Unique histories, matching the old CUDA synthetic workload.  The
        # scheduler creates physical zero-content prefix slots from _L in the
        # request id; no L-token prefill is executed.
        prompts = [[rng.randint(100, 60000) for _ in range(Ls[i] + Cs[i])]
                   for i in range(N)]
    else:
        # Shared real-prefix mode for end-to-end CPU-arena experiments.
        prompts = [common[:Ls[i]] +
                   [rng.randint(30001, 60000) for _ in range(Cs[i])]
                   for i in range(N)]
    return common, prompts


async def _warm_common(engine, common):
    # One max-L warmup populates every 128-token block of the common
    # prefix.  Per-request warmups turn an FCFS nochunk run into hundreds
    # of simultaneously resident 64k contexts and can deadlock KV.
    async for _ in engine.generate(
            TokensPrompt(prompt_token_ids=common),
            SamplingParams(max_tokens=1, temperature=0.0),
            "warm_common_L%d" % len(common)):
        pass


async def serve_main():
    """Worker mode for router_bench.py (multi-prefill-worker runs).

    One engine on one NPU.  All CONFIG/SIZE/SCHEME env plumbing above applies
    unchanged; arrivals/dispatch/latency live in the router, which sends
    workload indices over the unix socket at LICHT_SERVE_SOCK.  Prompts are
    rebuilt locally from the shared deterministic seed, so only {i, rid}
    crosses the pipe.
    """
    engine = _build_engine()
    common, prompts = _build_prompts()
    if REAL_PREFIX:
        await _warm_common(engine, common)
    reader, writer = await asyncio.open_unix_connection(
        os.environ["LICHT_SERVE_SOCK"])

    async def _send(obj):
        writer.write((json.dumps(obj) + "\n").encode())
        await writer.drain()

    await _send({"ev": "up", "gpu": GPU})
    pending = set()

    async def do_gen(i, rid):
        async for _ in engine.generate(
                TokensPrompt(prompt_token_ids=prompts[i]),
                SamplingParams(max_tokens=1, temperature=0.0), rid):
            pass
        await _send({"ev": "done", "i": i, "rid": rid})

    while True:
        line = await reader.readline()
        if not line:
            break
        msg = json.loads(line)
        if msg.get("op") == "gen":
            task = asyncio.create_task(do_gen(msg["i"], msg["rid"]))
            pending.add(task)
            task.add_done_callback(pending.discard)
        elif msg.get("op") == "quit":
            break
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    try:
        await _send({"ev": "bye"})
    except Exception:
        pass
    engine.shutdown()


async def main():
    engine = _build_engine()
    common, prompts = _build_prompts()
    if REAL_PREFIX:
        await _warm_common(engine, common)
    results = {}
    inflight_sem = (asyncio.Semaphore(MAX_INFLIGHT)
                    if MAX_INFLIGHT > 0 else None)
    # Repetition support: LICHT_BENCH_ARRIVAL_SEED=k (default 0) selects an
    # independent Poisson arrival sequence per seed while keeping the request
    # mix fixed.  Seed 0 reproduces the historical arrival streams exactly.
    _arrival_seed = int(os.environ.get("LICHT_BENCH_ARRIVAL_SEED", "0"))
    for jps in JPS_LIST:
        arng = random.Random(1000 + _arrival_seed * 1000003
                             + int(round(float(jps) * 1000)))
        arr, t = [], 0.0
        if BURST_ARRIVALS:
            arr = [0.0] * N
        else:
            for _ in range(N):
                t += arng.expovariate(jps); arr.append(t)
        lat = [None] * N

        async def run(i):
            await asyncio.sleep(arr[i])
            # In explicit burst mode, let every coroutine submit its request
            # before the engine's first scheduler tick.  Without this barrier
            # the first request can be executed alone, which defeats exact
            # same-step reproduction experiments.
            if BURST_ARRIVALS:
                await asyncio.sleep(0.10)
            t0 = time.perf_counter()
            # Synthetic-history mode must use the scheduler's benchmark gate
            # (`exp_..._L<N>_...`); this makes the first L tokens logically
            # computed while the kernel still attends over the full L+C KV
            # span.  Normal/real-prefix runs retain ordinary request IDs.
            if SYNTHETIC_PREFIX:
                rid = "exp_%d_L%d_j%s" % (i, Ls[i], _jps_label(jps))
            else:
                rid = "bench_%d_L%d_j%s" % (i, Ls[i], _jps_label(jps))
            if inflight_sem is None:
                stream = engine.generate(
                    TokensPrompt(prompt_token_ids=prompts[i]),
                    SamplingParams(max_tokens=1, temperature=0.0), rid)
                async for _ in stream:
                    pass
            else:
                # Hold the permit until the request finishes so the server
                # never has more than MAX_INFLIGHT submitted requests.
                async with inflight_sem:
                    async for _ in engine.generate(
                            TokensPrompt(prompt_token_ids=prompts[i]),
                            SamplingParams(max_tokens=1, temperature=0.0), rid):
                        pass
            lat[i] = time.perf_counter() - t0

        ts = time.perf_counter()
        if BURST_ARRIVALS:
            # Submit all requests through AsyncLLM.add_request first, then
            # drain their output queues.  Calling generate()+iterating it
            # inline lets the scheduler run after the first submission and
            # splits an intended reproduction burst across multiple steps.
            engine._run_output_handler()
            req_specs = []
            for i in range(N):
                rid = "exp_%d_L%d_j%s" % (i, Ls[i], _jps_label(jps))
                req_specs.append((rid, i))
            queues = await asyncio.gather(*[
                engine.add_request(
                    rid,
                    TokensPrompt(prompt_token_ids=prompts[i]),
                    SamplingParams(max_tokens=1, temperature=0.0),
                    tokenization_kwargs={})
                for rid, i in req_specs])

            async def drain(q):
                while True:
                    out = q.get_nowait() or await q.get()
                    if out.finished:
                        return
            await asyncio.gather(*(drain(q) for q in queues))
            mk = time.perf_counter() - ts
            lat = [mk] * N
            a = np.array(lat, dtype=float)
            results[_jps_label(jps)] = dict(
                sum=float(a.sum()), mean=float(a.mean()),
                p50=float(np.percentile(a, 50)),
                p95=float(np.percentile(a, 95)),
                p99=float(np.percentile(a, 99)), makespan=float(mk),
                lat=a.tolist())
            print("[%s/%s] burst jps=%s Σ=%.0f p50=%.2f makespan=%.2f"
                  % (SCHEME, CONFIG, _jps_label(jps), results[_jps_label(jps)]["sum"],
                     results[_jps_label(jps)]["p50"], mk), flush=True)
            # Continue to the common incremental result writer below.
            _result_root = os.environ.get("LICHT_BENCH_RESULT_DIR")
            if _result_root:
                outdir = _result_root
            else:
                outdir = os.path.join(HERE, "sched_%s" % SCHEME,
                                      "result_chunk%d" % SIZE)
            os.makedirs(outdir, exist_ok=True)
            tag = os.environ.get("LICHT_OUT_TAG", "")
            out = os.path.join(outdir, "result_%s_%s%s_%d.json" %
                               (CONFIG, SCHEME, tag, SIZE))
            json.dump({"config": CONFIG, "size": SIZE, "scheme": SCHEME,
                       "results": results}, open(out, "w"))
            continue
        await asyncio.gather(*[run(i) for i in range(N)])
        mk = time.perf_counter() - ts
        a = np.array(lat, dtype=float)
        results[_jps_label(jps)] = dict(
            sum=float(a.sum()), mean=float(a.mean()),
            p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)),
            p99=float(np.percentile(a, 99)), makespan=float(mk), lat=a.tolist())
        print("[%s/%s] jps=%s Σ=%.0f p50=%.2f p95=%.2f makespan=%.0f"
              % (SCHEME, CONFIG, _jps_label(jps), results[_jps_label(jps)]["sum"],
                 results[_jps_label(jps)]["p50"], results[_jps_label(jps)]["p95"], mk), flush=True)
        # incremental save after EACH jps so an external kill never loses
        # already-completed sweeps.
        _result_root = os.environ.get("LICHT_BENCH_RESULT_DIR")
        if _result_root:
            outdir = _result_root
        else:
            outdir = os.path.join(HERE, "sched_%s" % SCHEME, "result_chunk%d" % SIZE)
        os.makedirs(outdir, exist_ok=True)
        tag = os.environ.get("LICHT_OUT_TAG", "")   # distinguish theta/param sweeps
        out = os.path.join(outdir, "result_%s_%s%s_%d.json" %
                           (CONFIG, SCHEME, tag, SIZE))
        json.dump({"config": CONFIG, "size": SIZE, "scheme": SCHEME,
                   "results": results}, open(out, "w"))

    print("DONE -> %s" % out, flush=True)
    engine.shutdown()

if os.environ.get("LICHT_BENCH_SERVE_MODE") == "1":
    asyncio.run(serve_main())
else:
    asyncio.run(main())
