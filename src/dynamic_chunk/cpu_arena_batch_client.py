#!/usr/bin/env python3
"""Drive real unique-prefix CPU-arena reuse through the production proxy."""
import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp


def percentile(values, p):
    return float(__import__("numpy").percentile(values, p))


async def post(session, url, payload):
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=1800)) as r:
        body = await r.text()
        if r.status >= 300:
            raise RuntimeError(f"HTTP {r.status}: {body[:500]}")
        return body


def payload(model, tokens, job_id, round_id, is_last_step):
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


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-requests", type=int, default=1024)
    ap.add_argument("--stage-token-budget", type=int, default=120000)
    ap.add_argument("--jps", type=float, default=5.0)
    ap.add_argument("--model", default="/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct")
    ap.add_argument("--workload", default=str(Path(__file__).with_name("workloads.json")))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    workload = json.loads(Path(args.workload).read_text())["1024"]
    Cs, Ls = workload["C"], workload["L"]
    rng = random.Random(0)
    reqs = []
    for i, (c, l) in enumerate(zip(Cs, Ls)):
        if i >= args.num_requests:
            break
        # Every request owns a unique prefix. No shared-token shortcut.
        prefix = [rng.randint(100, 30000) for _ in range(l)]
        suffix = [rng.randint(30001, 60000) for _ in range(c)]
        reqs.append((prefix, suffix))

    url = args.proxy.rstrip("/") + "/v1/completions"
    all_results = []
    async with aiohttp.ClientSession() as session:
        for batch_start in range(0, len(reqs), args.batch_size):
            batch = reqs[batch_start:batch_start + args.batch_size]
            # Producer phase: unique prefix -> CPU arena. Submit waves whose
            # total L fits HBM, so the prefill worker forms real batches but
            # never has to retain an entire 256-request batch in HBM.
            wave, wave_tokens = [], 0
            async def stage_wave(items):
                await asyncio.gather(*[
                    post(session, url, payload(
                        args.model, prefix,
                        f"{args.tag}_req_{batch_start + offset}", 0, False))
                    for offset, prefix in items
                ])
            for offset, (prefix, _) in enumerate(batch):
                if wave and wave_tokens + len(prefix) > args.stage_token_budget:
                    await stage_wave(wave)
                    wave, wave_tokens = [], 0
                wave.append((offset, prefix))
                wave_tokens += len(prefix)
            if wave:
                await stage_wave(wave)

            arrivals, now = [], 0.0
            arng = random.Random(1000 + batch_start)
            for _ in batch:
                now += arng.expovariate(args.jps)
                arrivals.append(now)
            lat = [None] * len(batch)

            async def consume(offset, prefix, suffix):
                await asyncio.sleep(arrivals[offset])
                idx = batch_start + offset
                jid = f"{args.tag}_req_{idx}"
                t0 = time.perf_counter()
                await post(session, url, payload(args.model, prefix + suffix, jid, 1, True))
                lat[offset] = time.perf_counter() - t0

            await asyncio.gather(*[
                consume(i, prefix, suffix)
                for i, (prefix, suffix) in enumerate(batch)
            ])
            all_results.extend(lat)
            print(f"batch {batch_start // args.batch_size}: p50={statistics.median(lat):.3f}s", flush=True)

    result = {
        "tag": args.tag, "n": len(all_results), "jps": args.jps,
        "mean": statistics.mean(all_results), "p50": percentile(all_results, 50),
        "p95": percentile(all_results, 95), "p99": percentile(all_results, 99),
        "lat": all_results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in result if k != "lat"}), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
