# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Optional dedicated NPU memory pool for large SwiGLU outputs."""

import os
from contextlib import nullcontext
from typing import Optional

import torch

_ENV = "VLLM_ASCEND_NOCHUNK_SWIGLU_MEMPOOL"
_enabled = os.environ.get(_ENV) == "1"
_runtime_enabled = False
_pool: Optional[object] = None


def enabled() -> bool:
    # The launcher flag only opts in.  Runtime use is enabled explicitly
    # after vLLM has profiled memory and fixed the KV-cache block count.
    # This prevents the profiling forward from retaining a large pool block
    # and reducing the KV-cache capacity calculation.
    return _enabled and _runtime_enabled


def enable_runtime() -> None:
    """Enable pool routing after KV-cache sizing has completed."""
    global _runtime_enabled
    _runtime_enabled = True


def get_context(device: torch.device):
    """Route SwiGLU outputs into an isolated pool when explicitly enabled."""
    if not enabled():
        return nullcontext()

    global _pool
    if _pool is None:
        import torch_npu
        _pool = torch_npu.npu.MemPool()
    import torch_npu
    return torch_npu.npu.use_mem_pool(_pool, device=device)


def prewarm(device: torch.device, num_tokens: int, intermediate_size: int,
            dtype: torch.dtype) -> int:
    """Cache one maximum-size SwiGLU output after KV cache allocation.

    The tensor is immediately released into the dedicated pool.  It remains
    unavailable to the default allocator but is reused by npu_swiglu later.
    """
    if not _enabled or num_tokens <= 0 or intermediate_size <= 0:
        return 0
    enable_runtime()
    with get_context(device):
        reserve = torch.empty((num_tokens, intermediate_size),
                              dtype=dtype,
                              device=device)
    num_bytes = reserve.numel() * reserve.element_size()
    del reserve
    return num_bytes
