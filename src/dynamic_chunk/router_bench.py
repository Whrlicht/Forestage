#!/usr/bin/env python3
"""Multi-prefill-worker router benchmark.

Usage:  python router_bench.py <config> <size> <scheme> <gpu1,gpu2[,...]> [jps_list]

Spawns one vllm_bench.py serve-mode worker per GPU (identical CONFIG/SIZE/
SCHEME env plumbing as single-GPU runs), holds the single global Poisson
arrival stream, and dispatches each request to a worker at its arrival
instant.  Queueing happens inside the workers' engines, matching the
"global router + local scheduler" model.

Dispatch policy (LICHT_ROUTE_POLICY):
  jsq    join-shortest-queue by outstanding uncached tokens (default)
  split  length split: short -> first half of GPUs, long -> second half,
         classified by C_i > LICHT_ROUTE_SPLIT_THR (default 5120).
         LICHT_ROUTE_SPLIT_DYNAMIC=1 (default) lets an idle pool absorb the
         other pool's arrivals (LAPS-style load-adaptive instance roles).
  rr     round robin (debug only)

Latency = arrival -> prefill finish, measured at the router; identical
semantics to vllm_bench.py.  Results use the same json schema/location, with
worker count+policy recorded; per-request assignment goes to
runs/<tag>_router/router_trace.jsonl.
"""
import os, sys, json, asyncio, time, random, signal, subprocess, contextlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG, SIZE, SCHEME = sys.argv[1], int(sys.argv[2]), sys.argv[3]
GPUS = sys.argv[4].split(",")
W = len(GPUS)


def _parse_jps(value: str):
    parsed = float(value)
    return int(parsed) if parsed.is_integer() else parsed


JPS_LIST = ([_parse_jps(x) for x in sys.argv[5].split(",")]
            if len(sys.argv) > 5 else [2, 3, 4, 5, 6])


def _jps_label(jps) -> str:
    try:
        return f"{float(jps):g}"
    except (TypeError, ValueError):
        return str(jps)          # trace-replay mode uses the label "trace"


POLICY = os.environ.get("LICHT_ROUTE_POLICY", "jsq")
SPLIT_THR = int(os.environ.get("LICHT_ROUTE_SPLIT_THR", "5120"))
SPLIT_DYNAMIC = os.environ.get("LICHT_ROUTE_SPLIT_DYNAMIC", "1") == "1"
SYNTHETIC_PREFIX = os.environ.get("LICHT_BENCH_SYNTHETIC_PREFIX", "1") == "1"
# Backpressure: cap the requests submitted to each worker's engine at once,
# reproducing the single-GPU LICHT_BENCH_MAX_INFLIGHT gate per engine (each
# worker is one single-card engine; the paper-era bound of 256 is a per-engine
# property — it keeps the admission loop's O(admits * queue) cost bounded).
# 0 (or empty) disables it, matching vllm_bench.py.
MAX_INFLIGHT = int(os.environ.get("LICHT_BENCH_MAX_INFLIGHT", "256") or "0")

_workload_file = os.environ.get("LICHT_BENCH_WORKLOAD", "workloads.json")
if not os.path.isabs(_workload_file):
    _workload_file = os.path.join(HERE, _workload_file)
wl = json.load(open(_workload_file))[str(SIZE)]
Cs, Ls = wl["C"], wl["L"]
_indices = os.environ.get("LICHT_BENCH_INDICES")
if _indices:
    _selected = [int(x) for x in _indices.split(",")]
    Cs = [Cs[i] for i in _selected]
    Ls = [Ls[i] for i in _selected]
N = len(Cs)

TAG = os.environ.get("LICHT_OUT_TAG", "run")
RUN_DIR = os.path.join(HERE, "runs", "%s_router" % TAG)
os.makedirs(RUN_DIR, exist_ok=True)
SOCK = os.path.join(RUN_DIR, "router.sock")


class Worker:
    def __init__(self, idx, gpu):
        self.idx, self.gpu = idx, gpu
        self.proc = None
        self.writer = None
        self.outstanding = 0      # uncached tokens dispatched, not yet done
        self.dispatched = 0
        self.inflight = {}        # rid -> future
        self.sem = None           # per-engine backpressure (set in main)


async def main():
    workers = [Worker(i, g) for i, g in enumerate(GPUS)]
    if MAX_INFLIGHT > 0:
        for wk in workers:
            wk.sem = asyncio.Semaphore(MAX_INFLIGHT)
    all_up = asyncio.Event()
    up_seen = set()

    async def handle_conn(reader, writer):
        line = await reader.readline()
        if not line:
            return
        hello = json.loads(line)
        wk = next(x for x in workers if x.gpu == str(hello.get("gpu")))
        wk.writer = writer
        up_seen.add(wk.idx)
        print("WORKER UP gpu=%s (%d/%d)" % (wk.gpu, len(up_seen), W),
              flush=True)
        if len(up_seen) == W:
            all_up.set()
        while True:
            line = await reader.readline()
            if not line:
                break
            ev = json.loads(line)
            if ev.get("ev") == "done":
                fut = wk.inflight.pop(ev["rid"], None)
                if fut is not None and not fut.done():
                    fut.set_result(None)

    if os.path.exists(SOCK):
        os.unlink(SOCK)
    server = await asyncio.start_unix_server(handle_conn, SOCK)

    for wk in workers:
        env = dict(os.environ)
        env["LICHT_BENCH_SERVE_MODE"] = "1"
        env["LICHT_SERVE_SOCK"] = SOCK
        log = open(os.path.join(RUN_DIR, "worker_gpu%s.log" % wk.gpu), "w")
        wk.proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "vllm_bench.py"),
             CONFIG, str(SIZE), SCHEME, wk.gpu],
            env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)

    def _kill_all():
        for wk in workers:
            if wk.proc and wk.proc.poll() is None:
                try:
                    os.killpg(wk.proc.pid, signal.SIGKILL)
                except OSError:
                    pass

    try:
        # Engine construction takes minutes; abort early if a worker dies.
        while not all_up.is_set():
            for wk in workers:
                rc = wk.proc.poll()
                if rc is not None:
                    raise RuntimeError(
                        "worker gpu=%s exited rc=%s during startup "
                        "(see runs/%s_router/worker_gpu%s.log)"
                        % (wk.gpu, rc, TAG, wk.gpu))
            try:
                await asyncio.wait_for(all_up.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
        print("ALL WORKERS UP policy=%s workers=%d" % (POLICY, W), flush=True)

        rr_next = 0

        def pick_worker(i):
            nonlocal rr_next
            if POLICY == "rr":
                wk = workers[rr_next % W]
                rr_next += 1
                return wk
            if POLICY == "split":
                is_long = Cs[i] > SPLIT_THR
                half = max(1, W // 2)
                pool = workers[half:] if is_long else workers[:half]
                other = workers[:half] if is_long else workers[half:]
                cand = min(pool, key=lambda w: (w.outstanding, w.idx))
                if SPLIT_DYNAMIC and cand.outstanding > 0:
                    idle = [w for w in other if w.outstanding == 0]
                    if idle:
                        return idle[0]
                return cand
            # jsq
            return min(workers, key=lambda w: (w.outstanding, w.idx))

        results = {}
        trace_f = open(os.path.join(RUN_DIR, "router_trace.jsonl"), "a")
        out = None
        # Same arrival-seed convention as vllm_bench.py: seed 0 reproduces
        # the historical streams; k>0 gives independent repetitions.
        _arrival_seed = int(os.environ.get("LICHT_BENCH_ARRIVAL_SEED", "0"))
        # Trace-replay mode (E4/s523): if the workload manifest carries an
        # explicit per-request arrival schedule ("ARR"), replay it verbatim in
        # a single pass instead of generating Poisson arrivals.  Deterministic
        # across comparator lines -> perfectly paired comparison.
        _trace_arr = wl.get("ARR")
        if _trace_arr is not None:
            assert len(_trace_arr) == N, "ARR length != workload length"
            _sweep = ["trace"]
        else:
            _sweep = JPS_LIST
        for jps in _sweep:
            if _trace_arr is not None:
                arr = list(_trace_arr)
            else:
                arng = random.Random(1000 + _arrival_seed * 1000003
                                     + int(round(float(jps) * 1000)))
                arr, t = [], 0.0
                for _ in range(N):
                    t += arng.expovariate(jps)
                    arr.append(t)
            lat = [None] * N
            assign = [None] * N

            async def run(i):
                await asyncio.sleep(arr[i])
                t0 = time.perf_counter()
                prefix = "exp" if SYNTHETIC_PREFIX else "bench"
                rid = "%s_%d_L%d_j%s" % (prefix, i, Ls[i], _jps_label(jps))
                wk = pick_worker(i)
                assign[i] = wk.idx
                # Count the request as outstanding the moment it is routed (it
                # is queued at that worker even while waiting for a free engine
                # slot), so concurrent arrivals' JSQ sees the true load.
                wk.outstanding += Cs[i]
                wk.dispatched += 1
                # Backpressure: hold a per-engine permit from submit to finish,
                # so each worker's engine never has more than MAX_INFLIGHT
                # requests in flight.  t0 was taken before acquiring, so the
                # wait counts toward latency (client-side timing), identical to
                # vllm_bench.py's inflight_sem.
                cm = wk.sem if wk.sem is not None else contextlib.nullcontext()
                async with cm:
                    fut = asyncio.get_running_loop().create_future()
                    wk.inflight[rid] = fut
                    wk.writer.write(
                        (json.dumps({"op": "gen", "i": i, "rid": rid}) + "\n")
                        .encode())
                    await wk.writer.drain()
                    await fut
                wk.outstanding -= Cs[i]
                lat[i] = time.perf_counter() - t0

            ts = time.perf_counter()
            await asyncio.gather(*[run(i) for i in range(N)])
            mk = time.perf_counter() - ts
            a = np.array(lat, dtype=float)
            label = _jps_label(jps)
            results[label] = dict(
                sum=float(a.sum()), mean=float(a.mean()),
                p50=float(np.percentile(a, 50)),
                p95=float(np.percentile(a, 95)),
                p99=float(np.percentile(a, 99)), makespan=float(mk),
                lat=a.tolist())
            per_worker = {wk.gpu: sum(1 for x in assign if x == wk.idx)
                          for wk in workers}
            print("[%s/%s] jps=%s Σ=%.0f p50=%.2f p95=%.2f makespan=%.0f "
                  "assign=%s"
                  % (SCHEME, CONFIG, label, results[label]["sum"],
                     results[label]["p50"], results[label]["p95"], mk,
                     per_worker), flush=True)
            for i in range(N):
                trace_f.write(json.dumps(dict(
                    jps=label, i=i, L=Ls[i], C=Cs[i], arr=arr[i],
                    worker=assign[i], lat=lat[i])) + "\n")
            trace_f.flush()
            # incremental save after EACH jps, same schema as vllm_bench.py
            _result_root = os.environ.get("LICHT_BENCH_RESULT_DIR")
            outdir = _result_root or os.path.join(
                HERE, "sched_%s" % SCHEME, "result_chunk%d" % SIZE)
            os.makedirs(outdir, exist_ok=True)
            out = os.path.join(outdir, "result_%s_%s%s_%d.json"
                               % (CONFIG, SCHEME, TAG, SIZE))
            json.dump({"config": CONFIG, "size": SIZE, "scheme": SCHEME,
                       "workers": W, "gpus": GPUS, "policy": POLICY,
                       "split_thr": SPLIT_THR if POLICY == "split" else None,
                       "arrival_seed": _arrival_seed,
                       "results": results}, open(out, "w"))

        for wk in workers:
            try:
                wk.writer.write(b'{"op": "quit"}\n')
                await wk.writer.drain()
            except Exception:
                pass
        for wk in workers:
            try:
                await asyncio.get_running_loop().run_in_executor(
                    None, wk.proc.wait, 180)
            except subprocess.TimeoutExpired:
                os.killpg(wk.proc.pid, signal.SIGKILL)
        print("DONE -> %s" % out, flush=True)
    finally:
        _kill_all()
        server.close()


asyncio.run(main())
