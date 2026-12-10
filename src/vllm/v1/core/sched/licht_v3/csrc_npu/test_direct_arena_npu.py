# SPDX-License-Identifier: Apache-2.0
"""Small device correctness test for mapped-host NPU scatter/gather."""
from __future__ import annotations

import ctypes
import mmap
import os
import tempfile

import torch
import torch_npu  # noqa: F401

import licht_fused_scatter_npu as ext


def main() -> None:
    torch.npu.set_device(0)
    nslots, nlayers, nblocks, width = 4, 2, 8, 16
    tensor_bytes = nslots * nlayers * 2 * width * 2
    map_bytes = max(tensor_bytes, mmap.PAGESIZE)
    fd, path = tempfile.mkstemp(prefix="licht_direct_test_", dir="/dev/shm")
    mm = None
    host_ptr = 0
    try:
        os.ftruncate(fd, map_bytes)
        mm = mmap.mmap(fd, map_bytes, mmap.MAP_SHARED,
                       mmap.PROT_READ | mmap.PROT_WRITE)
        host_ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        arena = torch.frombuffer(mm, dtype=torch.bfloat16,
                                 count=tensor_bytes // 2)
        arena = arena.view(nslots, nlayers, 2, width)
        arena.copy_(torch.arange(arena.numel(), dtype=torch.float32)
                    .view_as(arena).to(torch.bfloat16))
        expected_arena = arena.clone()

        mapped_ptr = int(ext.host_register(host_ptr, map_bytes))
        print(f"NPU_DIRECT_TEST REGISTERED host=0x{host_ptr:x} "
              f"mapped=0x{mapped_ptr:x} bytes={map_bytes}")

        layers = [torch.full((2, nblocks, width), -1,
                             dtype=torch.bfloat16, device="npu")
                  for _ in range(nlayers)]
        layer_ptrs = torch.tensor([x.data_ptr() for x in layers],
                                  dtype=torch.int64, device="npu")
        src_slots = torch.tensor([1, 3], dtype=torch.int64, device="npu")
        dst_blocks = torch.tensor([2, 5], dtype=torch.int64, device="npu")
        ext.licht_scatter_from_arena(
            host_ptr, src_slots, dst_blocks, layer_ptrs, 2, nlayers,
            1, nblocks, width)
        torch.npu.synchronize()
        for li, layer in enumerate(layers):
            got = layer.cpu()
            for j, (slot, block) in enumerate(((1, 2), (3, 5))):
                del j
                torch.testing.assert_close(
                    got[:, block], expected_arena[slot, li], rtol=0, atol=0)
        print("NPU_DIRECT_TEST SCATTER PASS")

        dst_slots = torch.tensor([0, 2], dtype=torch.int64, device="npu")
        src_blocks = torch.tensor([2, 5], dtype=torch.int64, device="npu")
        for li, layer in enumerate(layers):
            ext.licht_gather_to_arena_layer(
                host_ptr, dst_slots, src_blocks, layer.data_ptr(), 2,
                nlayers, li, 1, nblocks, width)
        torch.npu.synchronize()
        for li in range(nlayers):
            torch.testing.assert_close(
                arena[0, li], expected_arena[1, li], rtol=0, atol=0)
            torch.testing.assert_close(
                arena[2, li], expected_arena[3, li], rtol=0, atol=0)
        print("NPU_DIRECT_TEST GATHER PASS")
        ext.host_unregister(host_ptr)
        host_ptr = 0
    finally:
        if host_ptr:
            try:
                ext.host_unregister(host_ptr)
            except Exception:
                pass
        if mm is not None:
            mm.close()
        os.close(fd)
        os.unlink(path)


if __name__ == "__main__":
    main()
