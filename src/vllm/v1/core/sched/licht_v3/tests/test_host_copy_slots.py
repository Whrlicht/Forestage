# SPDX-License-Identifier: Apache-2.0

import ctypes
import mmap
from concurrent.futures import ThreadPoolExecutor

from vllm.v1.core.sched.licht_v3.round_kv_store import RoundKVStore


def _base(buf):
    return ctypes.addressof((ctypes.c_char * 1).from_buffer(buf))


def test_parallel_copy_arena_slots_both_directions():
    slot_bytes = 4096
    slots = [1, 2, 3, 7, 8]
    arena = mmap.mmap(-1, 10 * slot_bytes)
    linear = mmap.mmap(-1, len(slots) * slot_bytes)
    store = object.__new__(RoundKVStore)
    store._host_copy_chunk_bytes = 2 * slot_bytes

    for idx in range(len(slots)):
        linear[idx * slot_bytes:(idx + 1) * slot_bytes] = \
            bytes([idx + 1]) * slot_bytes

    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = store._parallel_copy_arena_slots(
            pool, _base(arena), _base(linear), slots, slot_bytes,
            arena_is_dst=True)
        assert tasks == 3  # [1,2], [3], [7,8]
        for idx, slot in enumerate(slots):
            assert arena[slot * slot_bytes] == idx + 1

        for slot in slots:
            arena[slot * slot_bytes:(slot + 1) * slot_bytes] = \
                bytes([slot + 10]) * slot_bytes
        linear[:] = b"\0" * len(linear)
        store._parallel_copy_arena_slots(
            pool, _base(arena), _base(linear), slots, slot_bytes,
            arena_is_dst=False)
        for idx, slot in enumerate(slots):
            assert linear[idx * slot_bytes] == slot + 10

    linear.close()
    arena.close()
