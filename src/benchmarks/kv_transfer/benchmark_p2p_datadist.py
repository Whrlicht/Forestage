# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import multiprocessing as mp
import time
from typing import Any


def _rank_table(server_id: str, prefill_ip: str,
                decode_ip: str) -> dict[str, Any]:
    return {
        "version": "1.2",
        "server_count": "1",
        "status": "completed",
        "server_list": [{
            "server_id": server_id,
            "device": [{
                "device_id": "0",
                "device_ip": prefill_ip,
                "rank_id": "0",
            }, {
                "device_id": "1",
                "device_ip": decode_ip,
                "rank_id": "1",
            }],
        }],
    }


def _worker(rank: int, args: argparse.Namespace, barrier: mp.Barrier,
            results: mp.Queue) -> None:
    import llm_datadist
    import torch
    from llm_datadist import (BlocksCacheKey, CacheDesc, LLMConfig,
                              LLMDataDist, LLMRole)

    device_id = rank
    cluster_id = rank + 1
    role = LLMRole.PROMPT if rank == 0 else LLMRole.DECODER
    torch.npu.set_device(device_id)
    datadist = LLMDataDist(role, cluster_id)
    config = LLMConfig()
    config.device_id = device_id
    config.sync_kv_timeout = args.timeout_ms
    config.enable_switch_role = True
    config.enable_cache_manager = True
    config.enable_remote_cache_accessible = True
    datadist.init(config.generate_options())

    if args.split_kv:
        cache_shape = (args.num_blocks, 64, 8, 128)
        num_tensors = args.layers * 2
        block_dim = 0
    else:
        cache_shape = (2, args.num_blocks, 64, 8, 128)
        num_tensors = args.layers
        block_dim = 1
    caches = [
        torch.empty(cache_shape,
                    dtype=torch.bfloat16,
                    device=f"npu:{device_id}") for _ in range(num_tensors)
    ]
    if rank == 0:
        for layer, cache in enumerate(caches):
            cache.fill_(layer + 1)
    else:
        for cache in caches:
            cache.zero_()
    torch.npu.synchronize(device_id)

    desc = CacheDesc(num_tensors,
                     list(caches[0].shape),
                     llm_datadist.DataType.DT_BF16,
                     batch_dim_index=block_dim)
    cache = datadist.cache_manager.register_blocks_cache(
        desc, [tensor.data_ptr() for tensor in caches],
        BlocksCacheKey(cluster_id=cluster_id),
        remote_accessible=True)
    barrier.wait()

    table = _rank_table(args.server_id, args.prefill_device_ip,
                        args.decode_device_ip)
    comm_id = datadist.link("p2p_datadist_benchmark", {
        1: 0,
        2: 1,
    }, json.dumps(table))
    deadline = time.time() + args.timeout_ms / 1000.0
    while True:
        status = datadist.query_register_mem_status(comm_id=comm_id)
        if status == llm_datadist.RegisterMemStatus.OK:
            break
        if status == llm_datadist.RegisterMemStatus.FAILED:
            raise RuntimeError("LLMDataDist link failed")
        if time.time() >= deadline:
            raise TimeoutError("LLMDataDist link timed out")
        time.sleep(0.05)
    barrier.wait()

    if rank == 1:
        block_ids = list(range(args.transfer_blocks))
        remote_key = BlocksCacheKey(cluster_id=1)
        for _ in range(args.warmup):
            datadist.cache_manager.pull_blocks(remote_key, cache, block_ids,
                                               block_ids)
        times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            datadist.cache_manager.pull_blocks(remote_key, cache, block_ids,
                                               block_ids)
            times.append(time.perf_counter() - started)
        sample_index = ((0, 0, 0, 0) if args.split_kv else
                        (0, 0, 0, 0, 0))
        value = float(caches[-1][sample_index].item())
        bytes_per_pull = (args.layers * 2 * args.transfer_blocks * 64 * 8
                          * 128 * 2)
        total_seconds = sum(times)
        total_bytes = bytes_per_pull * len(times)
        best = min(times)
        results.put({
            "bytes_per_pull": bytes_per_pull,
            "iterations": len(times),
            "total_bytes": total_bytes,
            "total_gib": total_bytes / (1024**3),
            "total_seconds": total_seconds,
            "total_gib_per_s": total_bytes / total_seconds / (1024**3),
            "best_seconds": best,
            "average_seconds": total_seconds / len(times),
            "best_gib_per_s": bytes_per_pull / best / (1024**3),
            "sample_value": value,
        })
    barrier.wait()
    datadist.finalize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefill-device-ip", required=True)
    parser.add_argument("--decode-device-ip", required=True)
    parser.add_argument("--server-id", default="127.0.0.1")
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--transfer-blocks", type=int, default=2)
    parser.add_argument("--split-kv", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--total-gib", type=float)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout-ms", type=int, default=20000)
    parser.add_argument("--worker-timeout-s", type=float, default=60.0)
    args = parser.parse_args()
    if args.transfer_blocks > args.num_blocks:
        parser.error("--transfer-blocks must not exceed --num-blocks")
    if args.repeats < 1 or args.warmup < 0:
        parser.error("--repeats must be positive and --warmup non-negative")
    if args.total_gib is not None:
        bytes_per_pull = (args.layers * 2 * args.transfer_blocks * 64 * 8
                          * 128 * 2)
        args.repeats = max(1, round(args.total_gib * 1024**3 / bytes_per_pull))

    context = mp.get_context("spawn")
    barrier = context.Barrier(2)
    results = context.Queue()
    processes = [
        context.Process(target=_worker, args=(rank, args, barrier, results))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + args.worker_timeout_s
    while any(process.is_alive() for process in processes):
        for process in processes:
            process.join(timeout=0.1)
        if time.monotonic() >= deadline:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join()
            raise SystemExit("benchmark worker timed out")
        if any(process.exitcode not in (None, 0) for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join()
            raise SystemExit("benchmark worker failed")
    failed = [process.exitcode for process in processes if process.exitcode]
    if failed:
        raise SystemExit(f"benchmark workers failed: {failed}")
    print(json.dumps(results.get(), indent=2))


if __name__ == "__main__":
    main()
