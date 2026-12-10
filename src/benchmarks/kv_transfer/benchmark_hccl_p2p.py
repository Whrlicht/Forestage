# SPDX-License-Identifier: Apache-2.0

import argparse
import datetime
import json
import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-rank HCCL point-to-point throughput benchmark")
    parser.add_argument("--chunk-mib", type=int, default=256)
    parser.add_argument("--total-gib", type=float, default=4.0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--start-delay-s", type=float, default=0.0)
    args = parser.parse_args()
    if args.chunk_mib <= 0 or args.total_gib <= 0:
        parser.error("chunk and total sizes must be positive")

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 2:
        parser.error("run with exactly two torchrun ranks")
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=180))

    chunk_bytes = args.chunk_mib * 1024 * 1024
    tensor = torch.empty(chunk_bytes // 2,
                         dtype=torch.bfloat16,
                         device=f"npu:{local_rank}")
    if local_rank == 0:
        tensor.fill_(1)
    iterations = max(1, round(args.total_gib * 1024 / args.chunk_mib))

    def transfer() -> None:
        if local_rank == 0:
            dist.send(tensor, dst=1)
        else:
            dist.recv(tensor, src=0)

    for _ in range(args.warmup):
        transfer()
    dist.barrier()
    if local_rank == 0 and args.start_delay_s:
        print("READY_FOR_HCCS_SAMPLE", flush=True)
    if args.start_delay_s:
        time.sleep(args.start_delay_s)
    torch.npu.synchronize(local_rank)
    started = time.perf_counter()
    for _ in range(iterations):
        transfer()
    torch.npu.synchronize(local_rank)
    elapsed = time.perf_counter() - started
    dist.barrier()
    if local_rank == 1:
        transferred = chunk_bytes * iterations
        print(
            json.dumps({
                "chunk_mib": args.chunk_mib,
                "iterations": iterations,
                "total_gib": transferred / 1024**3,
                "seconds": elapsed,
                "gib_per_s": transferred / elapsed / 1024**3,
                "sample": float(tensor[0].item()),
            },
                       indent=2),
            flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
