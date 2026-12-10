#!/usr/bin/env python3
"""Profile one Ascend prefill path with a controlled (C, D) shape.

Modes:
  no_cache:   C new tokens with no cached context (PrefillNoCache)
  qlens:      C new tokens after a D-token prefix hit (PrefillCacheHit)
  splitfuse:  C new tokens after a D-token prefix hit (ChunkedPrefill)
  prefixv2_nochunk: no-chunk scheduler state forced onto Prefix V2

The profiler is enabled only for the final request. Prefix construction and
warmup requests are intentionally outside the captured region.
"""

import argparse
import asyncio
import json
import os
import random
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("no_cache", "full_reference", "qlens",
        "splitfuse", "prefixv2_nochunk"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--c", type=int, default=1024)
    parser.add_argument("--d", type=int, default=49152)
    parser.add_argument("--profile-dir", required=True)
    parser.add_argument(
        "--model",
        default=("/root/work/huggingface/"
                 "models--meta-llama--Llama-3.1-8B-Instruct"))
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=120000)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--direct-mask", action="store_true")
    parser.add_argument(
        "--chunk-attention",
        choices=("splitfuse", "flash_prefix_v2"),
        default="splitfuse")
    return parser.parse_args()


async def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if args.c <= 1:
        raise ValueError("C must be >1 to avoid the DecodeOnly path")
    if args.mode != "no_cache" and args.d <= 0:
        raise ValueError("full_reference/qlens/splitfuse require D>0")
    if args.d + args.c >= args.max_model_len:
        raise ValueError("D+C must be smaller than max-model-len")

    profile_dir = os.path.abspath(args.profile_dir)
    os.makedirs(profile_dir, exist_ok=True)
    step_log = os.path.join(profile_dir, "steps.jsonl")
    open(step_log, "w").close()

    # These must be set before importing vLLM/torch_npu.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = args.device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_TORCH_PROFILER_DIR"] = profile_dir
    os.environ["LICHT_BRB_PROBE"] = step_log
    if args.mode == "prefixv2_nochunk":
        os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = "flash_prefix_v2"
    if args.direct_mask:
        os.environ[
            "VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK"] = "1"
    if args.chunk_attention != "splitfuse":
        os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = \
            args.chunk_attention

    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    chunked = args.mode == "splitfuse"
    enable_prefix = args.mode in ("qlens", "splitfuse", "prefixv2_nochunk")
    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=(args.max_num_batched_tokens
                                or args.max_model_len),
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        trust_remote_code=True,
        enable_prefix_caching=enable_prefix,
        enable_chunked_prefill=chunked,
        long_prefill_token_threshold=args.max_model_len,
        additional_config={
            "ascend_scheduler_config": {
                "enabled": True,
                "enable_chunked_prefill": chunked,
            }
        },
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    rng = random.Random(20260717)

    async def generate(token_ids, request_id):
        last_output = None
        async for output in engine.generate(
                TokensPrompt(prompt_token_ids=token_ids), params, request_id):
            last_output = output
        if last_output is None or not last_output.outputs:
            return {"token_ids": [], "top_logprobs": []}
        result = last_output.outputs[0]
        top_logprobs = []
        for position in (result.logprobs or []):
            top_logprobs.append({
                str(token_id): float(item.logprob)
                for token_id, item in position.items()
            })
        return {"token_ids": list(result.token_ids),
                "top_logprobs": top_logprobs}

    async def generate_batch(prompts, request_prefix):
        return await asyncio.gather(*(
            generate(prompt, f"{request_prefix}_{i}")
            for i, prompt in enumerate(prompts)))

    if enable_prefix:
        prefix = [rng.randint(100, 30000) for _ in range(args.d)]
        await generate(prefix, "profile_prefix_fill")
        # Warm up the exact operator shape while retaining the shared prefix.
        warm_suffix = [rng.randint(100, 30000) for _ in range(args.c)]
        warm_started = time.perf_counter()
        warm_tokens = await generate(prefix + warm_suffix, "profile_warmup")
        warm_wall_ms = (time.perf_counter() - warm_started) * 1000.0
        measured_prompts = [
            prefix + [rng.randint(100, 30000) for _ in range(args.c)]
            for _ in range(args.batch_size)]
    elif args.mode == "full_reference":
        # Reproduce the measured prompt from the prefix-cache modes exactly:
        # consume the same prefix and warm-suffix RNG draws, then run the full
        # prefix + measured suffix through the no-cache flash-attention path.
        prefix = [rng.randint(100, 30000) for _ in range(args.d)]
        warm_suffix = [rng.randint(100, 30000) for _ in range(args.c)]
        warm_started = time.perf_counter()
        warm_tokens = await generate(prefix + warm_suffix, "profile_warmup")
        warm_wall_ms = (time.perf_counter() - warm_started) * 1000.0
        measured_prompts = [
            prefix + [rng.randint(100, 30000) for _ in range(args.c)]
            for _ in range(args.batch_size)]
    else:
        warm_started = time.perf_counter()
        warm_tokens = await generate(
            [rng.randint(100, 30000) for _ in range(args.c)],
            "profile_warmup")
        warm_wall_ms = (time.perf_counter() - warm_started) * 1000.0
        measured_prompts = [
            [rng.randint(100, 30000) for _ in range(args.c)]
            for _ in range(args.batch_size)]

    await asyncio.sleep(0.2)
    await engine.start_profile()
    started = time.perf_counter()
    measured_tokens = await generate_batch(measured_prompts, "profile_measured")
    wall_ms = (time.perf_counter() - started) * 1000.0
    await engine.stop_profile()
    # A separate request after stopping profiling gives an end-to-end latency
    # unaffected by profiler collection overhead. It uses the same prefix and
    # shape, but a fresh suffix so it cannot hit the suffix KV from above.
    if enable_prefix or args.mode == "full_reference":
        post_suffix = [rng.randint(100, 30000) for _ in range(args.c)]
        post_prompts = [
            prefix + [rng.randint(100, 30000) for _ in range(args.c)]
            for _ in range(args.batch_size)]
    else:
        post_prompts = [
            [rng.randint(100, 30000) for _ in range(args.c)]
            for _ in range(args.batch_size)]
    post_started = time.perf_counter()
    post_tokens = await generate_batch(post_prompts, "profile_post")
    unprofiled_wall_ms = (time.perf_counter() - post_started) * 1000.0
    await asyncio.sleep(0.5)
    engine.shutdown()

    rows = [json.loads(line) for line in open(step_log) if line.strip()]
    measured = [r for r in rows if r.get("sum_c", 0) > 0]
    summary = {
        "mode": args.mode,
        "chunk_attention": args.chunk_attention,
        "requested_c": args.c,
        "requested_d": 0 if args.mode == "no_cache" else args.d,
        "batch_size": args.batch_size,
        "wall_ms": wall_ms,
        "warm_wall_ms": warm_wall_ms,
        "unprofiled_wall_ms": unprofiled_wall_ms,
        "warm_token_ids": [x["token_ids"] for x in warm_tokens]
        if isinstance(warm_tokens, list) else warm_tokens["token_ids"],
        "measured_token_ids": [x["token_ids"] for x in measured_tokens],
        "measured_top_logprobs": [x["top_logprobs"] for x in measured_tokens],
        "post_token_ids": [x["token_ids"] for x in post_tokens]
        if isinstance(post_tokens, list) else post_tokens["token_ids"],
        "profile_dir": profile_dir,
        "last_steps": measured[-3:],
    }
    summary_path = os.path.join(profile_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
