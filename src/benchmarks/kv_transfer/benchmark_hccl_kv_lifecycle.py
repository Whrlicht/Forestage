# SPDX-License-Identifier: Apache-2.0

import argparse
import ctypes
import datetime
import json
import os
import time

import torch
import torch.distributed as dist
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.hccl_wrapper import (
    P2pHcclLibrary)
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
    hcclUniqueId)


def _phase_add(phases, name, started):
    phases[name] = phases.get(name, 0.0) + (time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",
                        choices=("baseline", "pipeline", "fused",
                                 "fused_pipeline", "fused_layer_pipeline"),
                        default="baseline")
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--physical-blocks", type=int, default=2)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--chunk-layers", type=int, default=4)
    parser.add_argument("--chunk-blocks", type=int, default=8)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2:
        parser.error("run with torchrun and exactly two ranks")
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))
    hccl = P2pHcclLibrary()
    if local_rank == 0:
        unique_id = hccl.hcclGetUniqueId()
        unique_bytes = bytes(unique_id.internal)
        unique_tensor = torch.tensor(list(unique_bytes), dtype=torch.uint8)
    else:
        unique_tensor = torch.empty(ctypes.sizeof(hcclUniqueId),
                                    dtype=torch.uint8)
    dist.broadcast(unique_tensor, src=0)
    if local_rank != 0:
        unique_id = hcclUniqueId()
        unique_bytes = bytes(unique_tensor.tolist())
        ctypes.memmove(ctypes.byref(unique_id), unique_bytes,
                       len(unique_bytes))
    with torch.npu.device(local_rank):
        comm = hccl.hcclCommInitRank(2, unique_id, local_rank)
    device = f"npu:{local_rank}"
    shape = (2, args.physical_blocks, 64, 8, 128)
    source = [torch.empty(shape, dtype=torch.bfloat16, device=device)
              for _ in range(args.layers)]
    destination = [torch.zeros_like(t) for t in source]
    block_ids = torch.arange(args.physical_blocks, device=device,
                             dtype=torch.int64)
    layer_numel = source[0].numel()
    request_bytes = args.layers * layer_numel * 2
    phases = {}
    live_source_leases = set()

    if args.mode == "pipeline":
        if args.layers % args.chunk_layers:
            parser.error("layers must be divisible by chunk-layers")
        chunk_numel = args.chunk_layers * layer_numel
        send_buffers = [torch.empty(chunk_numel, dtype=torch.bfloat16,
                                    device=device) for _ in range(2)]
        recv_buffers = [torch.empty_like(send_buffers[0]) for _ in range(2)]
        gather_tmps = [torch.empty_like(source[0])
                       for _ in range(args.layers)]
        gather_stream = torch.npu.Stream(device=local_rank)
        comm_stream = torch.npu.Stream(device=local_rank)
        scatter_stream = torch.npu.Stream(device=local_rank)
        gather_done = [torch.npu.Event() for _ in range(2)]
        send_done = [torch.npu.Event() for _ in range(2)]
        recv_done = [torch.npu.Event() for _ in range(2)]
        scatter_done = [torch.npu.Event() for _ in range(2)]
    elif args.mode in ("fused", "fused_pipeline", "fused_layer_pipeline"):
        from vllm.v1.core.sched.licht_v3.fused_scatter import (
            get_gather, get_scatter)
        fused_gather = get_gather("npu")
        fused_scatter = get_scatter("npu")
        if fused_gather is None or fused_scatter is None:
            raise RuntimeError("NPU fused gather/scatter extension is unavailable")
        if args.mode == "fused_pipeline":
            if args.physical_blocks % args.chunk_blocks:
                parser.error("physical-blocks must divide evenly by chunk-blocks")
            staging_shape = (args.chunk_blocks, args.layers, 2, 64, 8, 128)
            send_fused_buffers = [
                torch.empty(staging_shape,
                            dtype=torch.bfloat16,
                            device=device) for _ in range(2)
            ]
            recv_fused_buffers = [torch.empty_like(send_fused_buffers[0])
                                  for _ in range(2)]
            gather_stream = torch.npu.Stream(device=local_rank)
            scatter_stream = torch.npu.Stream(device=local_rank)
            gather_done = [torch.npu.Event() for _ in range(2)]
            send_done = [torch.npu.Event() for _ in range(2)]
            recv_done = [torch.npu.Event() for _ in range(2)]
            scatter_done = [torch.npu.Event() for _ in range(2)]
        elif args.mode == "fused_layer_pipeline":
            if args.layers % args.chunk_layers:
                parser.error("layers must divide evenly by chunk-layers")
            staging_shape = (args.physical_blocks, args.chunk_layers, 2, 64,
                             8, 128)
            send_fused_buffers = [
                torch.empty(staging_shape,
                            dtype=torch.bfloat16,
                            device=device) for _ in range(2)
            ]
            recv_fused_buffers = [torch.empty_like(send_fused_buffers[0])
                                  for _ in range(2)]
            gather_stream = torch.npu.Stream(device=local_rank)
            scatter_stream = torch.npu.Stream(device=local_rank)
            gather_done = [torch.npu.Event() for _ in range(2)]
            send_done = [torch.npu.Event() for _ in range(2)]
            recv_done = [torch.npu.Event() for _ in range(2)]
            scatter_done = [torch.npu.Event() for _ in range(2)]
        else:
            staging_shape = (args.physical_blocks, args.layers, 2, 64, 8, 128)
            send_fused = torch.empty(staging_shape,
                                     dtype=torch.bfloat16,
                                     device=device)
            recv_fused = torch.empty_like(send_fused)
        comm_stream = torch.npu.Stream(device=local_rank)

    ack = torch.zeros(1, dtype=torch.int32)
    dist.barrier()
    total_start = time.perf_counter()

    for request_id in range(args.requests):
        started = time.perf_counter()
        if local_rank == 0:
            lease = (request_id, tuple(range(args.physical_blocks)))
            live_source_leases.add(lease)
            for layer in source:
                layer.fill_(request_id + 1)
            torch.npu.synchronize(local_rank)
            _phase_add(phases, "prefill_write", started)

        if args.mode == "baseline":
            if local_rank == 0:
                for layer in source:
                    started = time.perf_counter()
                    gathered = layer.index_select(1, block_ids)
                    _phase_add(phases, "prefill_gather", started)
                    comm_started = time.perf_counter()
                    stream = torch.npu.current_stream(local_rank)
                    hccl.hcclSend(gathered, 1, comm, stream)
                    stream.synchronize()
                    _phase_add(phases, "hccl", comm_started)
            else:
                for layer in destination:
                    comm_started = time.perf_counter()
                    received = torch.empty(shape,
                                           dtype=torch.bfloat16,
                                           device=device)
                    stream = torch.npu.current_stream(local_rank)
                    hccl.hcclRecv(received, 0, comm, stream)
                    stream.synchronize()
                    _phase_add(phases, "hccl", comm_started)
                    scatter_started = time.perf_counter()
                    layer.index_copy_(1, block_ids, received)
                    _phase_add(phases, "decode_scatter", scatter_started)
        elif args.mode == "pipeline":
            chunks = args.layers // args.chunk_layers
            if local_rank == 0:
                for chunk_id in range(chunks):
                    slot = chunk_id % 2
                    started = time.perf_counter()
                    with torch.npu.stream(gather_stream):
                        if chunk_id >= 2:
                            gather_stream.wait_event(send_done[slot])
                        for offset in range(args.chunk_layers):
                            layer_id = chunk_id * args.chunk_layers + offset
                            torch.index_select(source[layer_id], 1,
                                               block_ids,
                                               out=gather_tmps[layer_id])
                            begin = offset * layer_numel
                            send_buffers[slot][begin:begin + layer_numel].copy_(
                                gather_tmps[layer_id].reshape(-1))
                        gather_done[slot].record(gather_stream)
                    _phase_add(phases, "prefill_gather", started)
                    with torch.npu.stream(comm_stream):
                        comm_stream.wait_event(gather_done[slot])
                        hccl.hcclSend(send_buffers[slot], 1, comm, comm_stream)
                        send_done[slot].record(comm_stream)
                comm_stream.synchronize()
            else:
                for chunk_id in range(chunks):
                    slot = chunk_id % 2
                    started = time.perf_counter()
                    with torch.npu.stream(comm_stream):
                        if chunk_id >= 2:
                            comm_stream.wait_event(scatter_done[slot])
                        hccl.hcclRecv(recv_buffers[slot], 0, comm, comm_stream)
                        recv_done[slot].record(comm_stream)
                    with torch.npu.stream(scatter_stream):
                        scatter_stream.wait_event(recv_done[slot])
                        for offset in range(args.chunk_layers):
                            layer_id = chunk_id * args.chunk_layers + offset
                            begin = offset * layer_numel
                            destination[layer_id].index_copy_(
                                1, block_ids,
                                recv_buffers[slot][
                                    begin:begin + layer_numel].view(shape))
                        scatter_done[slot].record(scatter_stream)
                    _phase_add(phases, "decode_scatter", started)
                scatter_stream.synchronize()
        elif args.mode == "fused":
            if local_rank == 0:
                started = time.perf_counter()
                fused_gather(send_fused, block_ids, source,
                             args.physical_blocks, args.layers, 1,
                             source[0].shape[1], 64 * 8 * 128)
                torch.npu.current_stream(local_rank).synchronize()
                _phase_add(phases, "prefill_gather", started)
                comm_started = time.perf_counter()
                with torch.npu.stream(comm_stream):
                    hccl.hcclSend(send_fused, 1, comm, comm_stream)
                comm_stream.synchronize()
                _phase_add(phases, "hccl", comm_started)
            else:
                comm_started = time.perf_counter()
                with torch.npu.stream(comm_stream):
                    hccl.hcclRecv(recv_fused, 0, comm, comm_stream)
                comm_stream.synchronize()
                _phase_add(phases, "hccl", comm_started)
                scatter_started = time.perf_counter()
                fused_scatter(recv_fused, block_ids, destination,
                              args.physical_blocks, args.layers, 1,
                              destination[0].shape[1], 64 * 8 * 128)
                torch.npu.current_stream(local_rank).synchronize()
                _phase_add(phases, "decode_scatter", scatter_started)
        elif args.mode == "fused_pipeline":
            chunks = args.physical_blocks // args.chunk_blocks
            if local_rank == 0:
                for chunk_id in range(chunks):
                    slot = chunk_id % 2
                    chunk_idx = block_ids[chunk_id * args.chunk_blocks:
                                          (chunk_id + 1) * args.chunk_blocks]
                    started = time.perf_counter()
                    with torch.npu.stream(gather_stream):
                        if chunk_id >= 2:
                            gather_stream.wait_event(send_done[slot])
                        fused_gather(send_fused_buffers[slot], chunk_idx,
                                     source, args.chunk_blocks, args.layers, 1,
                                     source[0].shape[1], 64 * 8 * 128)
                        gather_done[slot].record(gather_stream)
                    _phase_add(phases, "prefill_gather", started)
                    with torch.npu.stream(comm_stream):
                        comm_stream.wait_event(gather_done[slot])
                        hccl.hcclSend(send_fused_buffers[slot], 1, comm,
                                      comm_stream)
                        send_done[slot].record(comm_stream)
                comm_stream.synchronize()
            else:
                for chunk_id in range(chunks):
                    slot = chunk_id % 2
                    chunk_idx = block_ids[chunk_id * args.chunk_blocks:
                                          (chunk_id + 1) * args.chunk_blocks]
                    started = time.perf_counter()
                    with torch.npu.stream(comm_stream):
                        if chunk_id >= 2:
                            comm_stream.wait_event(scatter_done[slot])
                        hccl.hcclRecv(recv_fused_buffers[slot], 0, comm,
                                      comm_stream)
                        recv_done[slot].record(comm_stream)
                    with torch.npu.stream(scatter_stream):
                        scatter_stream.wait_event(recv_done[slot])
                        fused_scatter(recv_fused_buffers[slot], chunk_idx,
                                      destination, args.chunk_blocks,
                                      args.layers, 1,
                                      destination[0].shape[1], 64 * 8 * 128)
                        scatter_done[slot].record(scatter_stream)
                    _phase_add(phases, "decode_scatter", started)
                scatter_stream.synchronize()
        else:
            chunks = args.layers // args.chunk_layers
            if local_rank == 0:
                for chunk_id in range(chunks):
                    slot = chunk_id % 2
                    layer_start = chunk_id * args.chunk_layers
                    selected_layers = source[layer_start:
                                             layer_start + args.chunk_layers]
                    started = time.perf_counter()
                    with torch.npu.stream(gather_stream):
                        if chunk_id >= 2:
                            gather_stream.wait_event(send_done[slot])
                        fused_gather(send_fused_buffers[slot], block_ids,
                                     selected_layers, args.physical_blocks,
                                     args.chunk_layers, 1,
                                     source[0].shape[1], 64 * 8 * 128)
                        gather_done[slot].record(gather_stream)
                    _phase_add(phases, "prefill_gather", started)
                    with torch.npu.stream(comm_stream):
                        comm_stream.wait_event(gather_done[slot])
                        hccl.hcclSend(send_fused_buffers[slot], 1, comm,
                                      comm_stream)
                        send_done[slot].record(comm_stream)
                comm_stream.synchronize()
            else:
                for chunk_id in range(chunks):
                    slot = chunk_id % 2
                    layer_start = chunk_id * args.chunk_layers
                    selected_layers = destination[
                        layer_start:layer_start + args.chunk_layers]
                    started = time.perf_counter()
                    with torch.npu.stream(comm_stream):
                        if chunk_id >= 2:
                            comm_stream.wait_event(scatter_done[slot])
                        hccl.hcclRecv(recv_fused_buffers[slot], 0, comm,
                                      comm_stream)
                        recv_done[slot].record(comm_stream)
                    with torch.npu.stream(scatter_stream):
                        scatter_stream.wait_event(recv_done[slot])
                        fused_scatter(recv_fused_buffers[slot], block_ids,
                                      selected_layers, args.physical_blocks,
                                      args.chunk_layers, 1,
                                      destination[0].shape[1], 64 * 8 * 128)
                        scatter_done[slot].record(scatter_stream)
                    _phase_add(phases, "decode_scatter", started)
                scatter_stream.synchronize()

        torch.npu.synchronize(local_rank)
        if local_rank == 1:
            if float(destination[-1][0, 0, 0, 0, 0].item()) != request_id + 1:
                raise RuntimeError("destination KV checksum mismatch")
            ack.fill_(request_id)
            release_started = time.perf_counter()
            dist.send(ack, dst=0)
        else:
            release_started = time.perf_counter()
            dist.recv(ack, src=1)
            live_source_leases.remove(lease)
            _phase_add(phases, "release", release_started)
            # The ACK is the release point; the real scheduler frees metadata
            # here without clearing the device tensor.

    dist.barrier()
    total_seconds = time.perf_counter() - total_start
    if local_rank == 0:
        if live_source_leases:
            raise RuntimeError("source KV leases were not fully released")
        print(json.dumps({
            "mode": args.mode,
            "requests": args.requests,
            "request_mib": request_bytes / 1024**2,
            "total_gib": request_bytes * args.requests / 1024**3,
            "total_seconds": total_seconds,
            "end_to_end_gib_per_s": request_bytes * args.requests /
            total_seconds / 1024**3,
            "released_requests": args.requests,
            "remaining_source_leases": len(live_source_leases),
            "phase_seconds_rank0": phases,
        }, indent=2), flush=True)
    else:
        print(json.dumps({
            "mode": args.mode,
            "rank": 1,
            "phase_seconds_rank1": phases,
        }, indent=2), flush=True)
    hccl.hcclCommDestroy(comm)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
