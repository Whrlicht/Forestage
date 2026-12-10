#!/usr/bin/env python3
"""Replay the 1024-request workload with one warmed shared prefix."""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import aiohttp
import numpy as np


def percentile(values, p):
    return float(np.percentile(np.asarray(values, dtype=float), p))


def make_payload(model, tokens, job_id, round_id, is_last_step):
    return {
        "model": model,
        "prompt": tokens,
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
        "vllm_xargs": {
            "job_id": job_id,
            "traj_id": job_id,
            "agent_round": round_id,
            "is_last_step": is_last_step,
        },
    }


async def post(session, url, payload):
    started = time.perf_counter()
    async with session.post(
            url, json=payload,
            timeout=aiohttp.ClientTimeout(total=3600)) as response:
        body = await response.text()
        elapsed = time.perf_counter() - started
        if response.status >= 300:
            raise RuntimeError(f"HTTP {response.status}: {body[:1000]}")
        return body, elapsed


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="sharedprefix_j5")
    ap.add_argument("--num-requests", type=int, default=1024)
    ap.add_argument("--jps", type=float, default=5.0)
    ap.add_argument("--model", default="/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct")
    ap.add_argument("--workload", default=str(Path(__file__).with_name("workloads.json")))
    args = ap.parse_args()

    workload = json.loads(Path(args.workload).read_text())["1024"]
    Cs = workload["C"][:args.num_requests]
    Ls = workload["L"][:args.num_requests]
    max_l = max(Ls)
    rng = random.Random(0)
    common = [rng.randint(100, 30000) for _ in range(max_l)]
    # Keep every C tail disjoint from the common prefix and from other tails.
    suffixes = []
    for i, c in enumerate(Cs):
        srng = random.Random(1000003 + i)
        suffixes.append([srng.randint(30001, 60000) for _ in range(c)])

    url = args.proxy.rstrip("/") + "/v1/completions"
    timeout = aiohttp.ClientTimeout(total=3600)
    connector = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # This request is deliberately outside the measured interval.
        warm_body, warm_latency = await post(
            session, url,
            make_payload(args.model, common, f"{args.tag}_warmup", 0, False))
        warmup = {
            "tokens": max_l,
            "latency_s": warm_latency,
            "response_prefix": warm_body[:200],
        }
        print(f"WARMUP_DONE tokens={max_l} latency={warm_latency:.3f}s",
              flush=True)

        arrivals = []
        elapsed = 0.0
        arng = random.Random(1005)
        for _ in range(len(Cs)):
            elapsed += arng.expovariate(args.jps)
            arrivals.append(elapsed)

        results = [None] * len(Cs)
        wall_start = time.perf_counter()

        async def one(i):
            await asyncio.sleep(arrivals[i])
            arrival_wall = time.perf_counter()
            dispatch_wall = time.perf_counter()
            body, _ = await post(
                session, url,
                make_payload(args.model, common[:Ls[i]] + suffixes[i],
                             f"{args.tag}_req_{i}", 1, True))
            request_end = time.perf_counter()
            results[i] = {
                "index": i,
                "L": Ls[i],
                "C": Cs[i],
                "arrival_s": arrivals[i],
                "start_s": arrival_wall - wall_start,
                "dispatch_s": dispatch_wall - wall_start,
                "client_queue_s": dispatch_wall - arrival_wall,
                "end_s": request_end - wall_start,
                "latency_s": request_end - arrival_wall,
                "response_prefix": body[:500],
            }

        await asyncio.gather(*(one(i) for i in range(len(Cs))))

    latencies = [r["latency_s"] for r in results]
    out = {
        "tag": args.tag,
        "num_requests": len(results),
        "jps": args.jps,
        "warmup_excluded": True,
        "warmup": warmup,
        "p50_s": percentile(latencies, 50),
        "p95_s": percentile(latencies, 95),
        "p99_s": percentile(latencies, 99),
        "mean_s": float(np.mean(latencies)),
        "makespan_s": max(r["end_s"] for r in results),
        "requests": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in (
        "num_requests", "p50_s", "p95_s", "p99_s", "mean_s", "makespan_s")}),
          flush=True)


if __name__ == "__main__":
    asyncio.run(main())
