#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import statistics
import time

parser = argparse.ArgumentParser(
    description="Compare Ascend prefix attention paths on one prefix-hit request.")
parser.add_argument("mode", choices=("cachehit", "prefixv2", "prefixv2_nochunk",
                                      "nochunk", "nocache"))
parser.add_argument("gpu", nargs="?", default="0")
parser.add_argument("--prefix-tokens", type=int, default=8192)
parser.add_argument("--new-tokens", type=int, default=8192)
parser.add_argument("--reps", type=int, default=5)
parser.add_argument("--chunks", type=int, default=1,
                    help="number of aligned chunks for prefixv2 mode")
parser.add_argument("--batch-size", type=int, default=1,
                    help="number of same-shape requests measured together")
cli_args = parser.parse_args()

# Keep "nochunk" as an alias for the previously intended baseline.
force_prefix_nochunk = cli_args.mode == "prefixv2_nochunk"
mode = "cachehit" if cli_args.mode in ("nochunk", "nocache") else "prefixv2" if force_prefix_nochunk else cli_args.mode
no_cache = cli_args.mode == "nocache"
gpu = cli_args.gpu
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = gpu
os.environ["CUDA_VISIBLE_DEVICES"] = gpu
os.environ["VLLM_USE_V1"] = "1"

L, C = cli_args.prefix_tokens, cli_args.new_tokens
MAX_MODEL_LEN = L + C + 1
if mode == "prefixv2" and cli_args.chunks > 1:
    chunk_tokens = ((C + cli_args.chunks - 1) // cli_args.chunks + 127) // 128 * 128
else:
    chunk_tokens = MAX_MODEL_LEN
if mode == "prefixv2":
    os.environ["VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN"] = "flash_prefix_v2"
    os.environ["LICHT_DYN_CHUNK_ALIGN"] = "128"
    enable_chunked_prefill = cli_args.chunks > 1 and not force_prefix_nochunk
    ascend_chunked_prefill = True if not force_prefix_nochunk else False
    if force_prefix_nochunk:
        os.environ["LICHT_FORCE_PREFIX_FOR_CACHEHIT"] = "1"
else:
    os.environ.pop("VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN", None)
    enable_chunked_prefill = False
    ascend_chunked_prefill = False

from vllm.v1.engine.async_llm import AsyncLLM
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm import SamplingParams

MODEL = "/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct"
tokens = list(range(100, 100 + L + C))

async def main():
    engine_args = AsyncEngineArgs(model=MODEL, gpu_memory_utilization=0.9,
        max_model_len=MAX_MODEL_LEN, max_num_batched_tokens=MAX_MODEL_LEN,
        enforce_eager=True, dtype="float16",
        enable_chunked_prefill=enable_chunked_prefill,
        enable_prefix_caching=not no_cache,
        long_prefill_token_threshold=MAX_MODEL_LEN,
        licht_v3=True, additional_config={"ascend_scheduler_config":
            {"enabled": True,
             "enable_chunked_prefill": ascend_chunked_prefill}})
    if mode == "prefixv2" and cli_args.chunks > 1 and not force_prefix_nochunk:
        engine_args.long_prefill_token_threshold = chunk_tokens
    engine = AsyncLLM.from_engine_args(engine_args)
    if not no_cache:
        # Materialize exactly one reusable L-token prefix; it fits in KV cache.
        async for _ in engine.generate(TokensPrompt(prompt_token_ids=tokens[:L]),
            SamplingParams(max_tokens=1, temperature=0.0), "warm_prefix"):
            pass
    vals=[]
    output_token_ids=[]
    output_logprobs=[]
    for i in range(cli_args.reps):
        t=time.perf_counter()
        async def one(j):
            async for _ in engine.generate(
                    TokensPrompt(prompt_token_ids=tokens),
                    SamplingParams(max_tokens=1, temperature=0.0,
                                   logprobs=20),
                    f"measure_{mode}_{i}_{j}"):
                if _.outputs:
                    output_token_ids.append(_.outputs[0].token_ids)
                    output_logprobs.append([
                        {str(token_id): item.logprob
                         for token_id, item in position.items()}
                        for position in (_.outputs[0].logprobs or [])
                    ])
        await asyncio.gather(*(one(j) for j in range(cli_args.batch_size)))
        vals.append(time.perf_counter()-t)
    out={"mode":cli_args.mode,"prefix_tokens":L,"new_tokens":C,
        "max_model_len":MAX_MODEL_LEN,
        "prefix_cache_enabled":not no_cache,
         "requested_chunks":cli_args.chunks,
         "batch_size":cli_args.batch_size,
         "chunk_tokens":chunk_tokens,
         "enable_chunked_prefill":enable_chunked_prefill,
         "ascend_enable_chunked_prefill":ascend_chunked_prefill,
         "samples_s":vals,
         "output_token_ids":output_token_ids,
         "output_logprobs":output_logprobs,
         "mean_s":statistics.mean(vals),"p50_s":statistics.median(vals)}
    print(json.dumps(out), flush=True)
    engine.shutdown()

asyncio.run(main())
