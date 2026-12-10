# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-round KV-cache store (CPU/SSD) for multi-turn agent reuse.

Goal
----
In PD-disaggregated multi-turn serving, the KV produced for round N
(prompt_N + output_N) is a prefix of round N+1's prompt
(prompt_{N+1} = prompt_N + output_N + tool_result).  Persisting that KV
when round N's decode finishes lets round N+1's *prefill* skip
recomputing the shared prefix: it loads the saved blocks straight into
the GPU paged buffer and only chunk-prefills the new tool_result.

Design (incremental + fully-async, see DESIGN discussion)
---------------------------------------------------------
* INCREMENTAL store.  We keep a job's KV across rounds (NO delete on
  load) and each round only stores the *new complete blocks* since the
  last store (round N+1 appends [last, end)).  Layout per job:
      {root}/{job}/inc_{start:09d}_{end:09d}.safetensors   # block range
      {root}/{job}/manifest.json   # {"total_blocks", "token_ids"}
  This cuts the per-round write/gather from the full (growing) sequence
  to just the delta — which is what makes the async path keep up.
* FULLY ASYNC store (B + C).  The decode engine thread only ENQUEUES a
  store task (block_ids + token_ids snapshot); a pool of background
  threads does the GPU→CPU gather (on its own CUDA stream, so it never
  serialises with the engine's forward) AND the disk write.  The engine
  forward never waits.  A request's GPU blocks are released as soon as
  its gather completes (drain_done), not after the write.
* Block granularity, indexed exactly like P2pNcclConnector
  (`layer[:, blocks]` FlashAttention, `layer[blocks]` MLA/FlashInfer).
* Keyed by ``job_id`` (the agent conversation).  Cross-process via the
  filesystem; point ``storage_path`` at ``/dev/shm/...`` (RAM/"CPU") or a
  disk mount ("SSD").

Cleanup: NO delete-on-load (incremental keeps the history).  A job dir is
removed only via `delete(job_id)` (trajectory end / eviction — wired
later).  Startup clears the root.

All entry points are best-effort and never raise.
"""
from __future__ import annotations

import itertools
import json
import os
import queue
import shutil
import tempfile
import threading
import time
import sys
import traceback
from collections import defaultdict
from typing import Optional

from vllm.logger import init_logger

logger = init_logger(__name__)

# ★ LICHT_PROBE=1: master switch for stall-investigation probes (STORE-SLOW,
# ENQUEUE-BLOCK here). Default off → zero overhead. See vllm/v1/engine/core.py.
_LICHT_PROBE = os.environ.get("LICHT_PROBE") == "1"
# A targeted, wall-clock diagnostic for native NPU/HCCL stalls. It is kept
# separate from LICHT_PROBE because it intentionally logs thread stacks.
_LICHT_STALL_PROBE = os.environ.get("LICHT_STALL_PROBE") == "1"
_LICHT_STALL_TIMEOUT_S = float(
    os.environ.get("LICHT_STALL_TIMEOUT_S", "10"))

_MANIFEST = "manifest.json"
_PARTIAL_BLOCK_PAD_TOKEN = 0xFFFFFFFF


def align_blocks(num_tokens: int, block_size: int) -> int:
    """Number of COMPLETE blocks in `num_tokens` (floor).  Only complete
    blocks are reusable as a prefix (a partial last block changes as the
    next round keeps filling it)."""
    if num_tokens <= 0 or block_size <= 0:
        return 0
    return num_tokens // block_size


def blocks_for_tokens(num_tokens: int, block_size: int) -> int:
    if num_tokens <= 0 or block_size <= 0:
        return 0
    return (num_tokens + block_size - 1) // block_size


def pad_partial_block_tokens(token_ids: list[int], valid_tokens: int,
                             block_size: int) -> list[int]:
    valid_tokens = max(0, min(int(valid_tokens), len(token_ids)))
    n_blocks = blocks_for_tokens(valid_tokens, block_size)
    padded = [int(t) for t in token_ids[:valid_tokens]]
    padded.extend([_PARTIAL_BLOCK_PAD_TOKEN] *
                  (n_blocks * block_size - valid_tokens))
    return padded


def _safe_job(job_id: str) -> str:
    keep = [c if (c.isalnum() or c in "-_.") else "_" for c in str(job_id)]
    return "".join(keep)[:200]


class RoundKVStore:
    """Per-host incremental KV store with a background gather+write pool."""

    def __init__(self, storage_path: str, block_size: int):
        self.storage_path = storage_path
        self.block_size = max(int(block_size), 1)
        self._kv_caches: dict = {}            # layer_name -> paged GPU tensor
        self._device = None
        self._device_type = None
        self._is_cuda = False
        self._is_npu = False
        self._warned_event_fallback = False
        self._warned_stream_fallback = False
        try:
            os.makedirs(self.storage_path, exist_ok=True)
        except OSError as e:  # pragma: no cover
            logger.warning("RoundKVStore: cannot create %s: %s",
                           self.storage_path, e)

        # ---- async store pool (B + C) ----
        self._num_writers = int(os.environ.get("LICHT_ROUND_KV_WRITERS", "4"))
        # Multiple writers may perform CPU persistence concurrently, but NPU
        # gather/DMA streams share AIV, MTE, HBM and copy-engine resources with
        # forward. Bound only the device phase; release before arena/file I/O.
        self._npu_store_concurrency = max(int(os.environ.get(
            "LICHT_ROUND_KV_NPU_STORE_CONCURRENCY", "1")), 1)
        self._npu_store_device_gate = threading.BoundedSemaphore(
            self._npu_store_concurrency)
        # Bounded queue = high-water back-pressure.  Default high enough
        # that normal waves never block the engine; only sustained
        # overload makes enqueue wait (never drops, never OOMs).
        self._high_water = int(os.environ.get(
            "LICHT_ROUND_KV_HIGH_WATER", "256"))
        self._queue: "queue.Queue" = queue.Queue(maxsize=self._high_water)
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        # request_ids whose gather is done -> their GPU blocks may free.
        self._done: set = set()
        self._done_lock = threading.Lock()
        # per-job last-stored COMPLETE block count (decode is the only
        # writer; authoritative in-memory, mirrored to manifest for the
        # prefill process to read).
        self._last_stored: dict = {}
        # RLock permits a failed direct-DMA store to retry staged under the lock.
        self._job_locks: dict = defaultdict(threading.RLock)
        self._job_locks_guard = threading.Lock()
        self._started = False
        # ---- parallel LOAD pool (prefill side) ----
        # The reuse gap ≈ the whole prior prefix, so a wave of admits would
        # otherwise read GBs serially on the engine thread.  These workers
        # do ONLY the CPU file reads (safe_open + get_slice → CPU tensors)
        # in parallel; the H2D scatter stays on the engine (single CUDA
        # thread), so we get aggregate RAM bandwidth without multi-thread
        # CUDA risk.
        self._load_workers = int(os.environ.get(
            "LICHT_ROUND_KV_LOAD_WORKERS", "12"))
        self._host_copy_chunk_bytes = max(int(os.environ.get(
            "LICHT_ROUND_KV_HOST_COPY_CHUNK_MB", "32")), 1) * 1024 * 1024
        self._load_pool = None
        # H2D via a reusable PINNED double-buffer (async on the engine
        # stream).  cudaHostAlloc bypasses RLIMIT_MEMLOCK so large pinned is
        # fine; set LICHT_ROUND_KV_PINNED=0 to fall back to pageable copies.
        self._use_pinned = (
            os.environ.get("LICHT_ROUND_KV_PINNED", "1") == "1")
        self._pin_bufs: list = [None, None]
        self._pin_events: list = [None, None]
        self._pin_idx = 0
        # Reused Ascend ping-pong buffers.  Reallocating hundreds of MiB for
        # every Phase2 store/decode admit adds visible latency and fragments
        # the NPU allocator.  Store device work is gate-serialized and decode
        # loads run on the engine thread, so one cache per direction is safe.
        self._npu_store_stage_cache = None
        self._npu_load_stage_cache = None
        # ---- increment coalescing ----
        # Super-multi-turn jobs accumulate one inc file per round; merge
        # them into a single file once the count exceeds this, off the
        # engine (in the bg store thread).  0 disables.
        self._coalesce_threshold = int(os.environ.get(
            "LICHT_ROUND_KV_COALESCE", "24"))
        # ---- layer-wise pipelined load (LICHT_ROUND_KV_PIPELINE=1) ----
        # Instead of reading+scattering ALL layers before the forward
        # (blocking), a background driver thread reads+scatters layer by
        # layer on its own copy stream; the forward syncs per layer via
        # wait_layer(), so the load of layer i+1 overlaps the compute of
        # layer i.  Off by default (synchronous load_batch) for easy A/B.
        self._pipeline = (
            os.environ.get("LICHT_ROUND_KV_PIPELINE", "0") == "1")
        # ★ consumer(decode)也 cudaHostRegister arena → 走直读 kernel(无 GPU
        # staging). 默认开. 不开则 consumer 的复用 load 走逐请求 staging, 把整段
        # 前缀一次性搬上 GPU, 长前缀(SWE-bench 等)在 gpu-mem-util~0.95 下 OOM.
        # 代价: decode 启动多付一次 cudaHostRegister(大 arena ~分钟级) + 双向 pin.
        # LICHT_ARENA_CONSUMER_DIRECT=0 退回旧 consumer-mmap-only(省启动 register).
        self._consumer_direct = (
            os.environ.get("LICHT_ARENA_CONSUMER_DIRECT", "1") == "1")
        self._load_stream = None
        self._pl_active = False
        self._pl_gen = 0
        # layer_name -> threading.Event: set once the driver has ENQUEUED
        # that layer's scatter on the copy stream.
        self._pl_issued: dict = {}
        # layer_name -> torch.cuda.Event: fires when that layer's scatter
        # COMPLETES on the copy stream (compute stream waits on it).
        self._pl_cuda_evt: dict = {}
        self._pl_driver = None
        # ---- diagnostic profiling (LICHT_ROUND_KV_PROFILE=1) ----
        # Adds a contention probe + per-segment (pin_copy/h2d/index) timing
        # with cuda syncs to load_batch.  The syncs serialise the path (so
        # the run is slower) but give exact attribution + the *achieved* H2D
        # bandwidth at load time -> proves/quantifies HBM contention.  Off
        # by default (no syncs, no overhead).
        self._profile = (
            os.environ.get("LICHT_ROUND_KV_PROFILE", "0") == "1")
        self._probe_pin = None
        self._probe_gpu = None
        # ---- batched scatter (default ON; LICHT_ROUND_KV_BATCHED=0 -> old) ----
        # The probe shows ~21 GB/s available but per-layer scatter only gets
        # ~0.85 GB/s: it's ~32*reqs tiny serial H2Ds.  Batch each request's
        # layers into ONE big H2D (reused pinned -> reused GPU staging) then
        # GPU-tensor-indexed scatter.  Chunked to bound staging memory
        # (LICHT_ROUND_KV_STAGE_MB) since gpu-mem-util is ~0.95.
        self._batched = (
            os.environ.get("LICHT_ROUND_KV_BATCHED", "1") == "1")
        self._stage_cap_bytes = int(os.environ.get(
            "LICHT_ROUND_KV_STAGE_MB", "512")) * 1024 * 1024
        self._stage_pins: list = [None, None]   # double-buffered pinned
        self._stage_events: list = [None, None]
        self._stage_idx = 0
        self._stage_cur = 0
        self._stage_gpu = None                  # single reused GPU staging
        # Run the scatter on a dedicated copy stream (not the default/forward
        # stream) so it OVERLAPS the forward via the copy engine instead of
        # serialising behind forward kernels.  The probe shows the copy engine
        # has bandwidth during serving, so this is the real serving win.
        self._load_stream_scatter = (
            os.environ.get("LICHT_ROUND_KV_LOAD_STREAM", "1") == "1")
        self._acc_pin_ms = 0.0   # CPU pin-fill time accumulated per load_batch
        # Pipelined load: read each request DIRECTLY into one pinned buffer on
        # the pool (no separate CPU pin-fill), and scatter each request as its
        # read COMPLETES (overlap file I/O with GPU H2D/scatter).  Default on.
        self._pipelined = (
            os.environ.get("LICHT_ROUND_KV_PIPELINED", "1") == "1")
        # RAW contiguous .bin chunks (default on): store KV layer-major
        # contiguous (no safetensors); load = mmap + ONE bulk H2D per chunk +
        # GPU-side sub-range scatter.  Kills the strided get_slice + cat read
        # bottleneck (read ~1.4 GB/s -> bulk H2D ~12-24 GB/s).
        # LICHT_ROUND_KV_RAW=0 -> old safetensors path.
        self._raw = (os.environ.get("LICHT_ROUND_KV_RAW", "1") == "1")
        self._raw_pin = None   # reused pinned staging for raw H2D
        # Deferred GPU-scatter timing: CUDA events recorded on the copy stream,
        # read on the NEXT load_batch call (events done by then -> NO sync,
        # NO engine stall — unlike the profile path).  Lets us separate
        # "engine blocked by read" from "GPU scatter (async, non-blocking)".
        self._pipe_ev = None
        # ---- ASYNC load (LICHT_ROUND_KV_ASYNC=1, default on) ----
        # The load runs on a background thread (NOT the engine), so the prefill
        # engine never blocks on it.  Completion is reported via drain_loaded()
        # -> connector get_finished recving -> scheduler moves the request from
        # WAITING_FOR_REMOTE_KVS to running.  This is what makes round-kv match
        # iteration-level scheduling (engine free during the load).
        self._load_q: "queue.Queue" = queue.Queue()
        self._load_done: set = set()
        self._load_done_lock = threading.Lock()
        self._async_load_started = False

        # ---- Phase 1: save-on-preempt sync infrastructure ----
        # When a decode request is preempted, the scheduler asks us to save
        # its KV increment to arena and waits for completion (so blocks are
        # safe to free).  We reuse the existing async store pool (enqueue
        # + bg gather + write_inc) but expose a sync wait API via a per-
        # request threading.Event signalled in _mark_done.
        self._preempt_lock = threading.Lock()
        self._preempt_events: dict = {}    # request_id -> threading.Event
        # ---- Phase 2: post-store completion hook ----
        # Installed via set_done_hook by p2p_nccl_connector on the
        # producer side so it can route ARENA_SINK completions onto
        # the fast-release queue.  None = no-op.  Fires from the
        # store-pool thread inside _mark_done.
        self._done_hook = None

        # ---- RESIDENT SHARED PINNED ARENA (LICHT_ROUND_KV_ARENA=1, default) --
        # The mainstream (LMCache/Mooncake) design: KV lives in a fixed,
        # pre-registered pinned region; a load is a DIRECT H2D from it — NO
        # per-load file read, NO mmap->pinned copy, NO per-load alloc, NO
        # cross-process page faults.  We back the region with ONE big /dev/shm
        # file shared by the decode (writer) and prefill (reader) processes and
        # cudaHostRegister it ONCE (prefill side, ~2GB/s -> a one-time startup
        # cost) so the shared physical pages become DMA-able at ~24GB/s.
        #   * slot = one block's KV, block-major [nL, 2, *rest] (2.097MB here).
        #   * RING (FIFO) bump allocator at INCREMENT granularity: each stored
        #     increment is a CONTIGUOUS run of slots (load = one bulk H2D); the
        #     ring wraps -> oldest increments are overwritten (FIFO≈LRU).
        #   * a slot is still valid iff its bump_base >= next_slot - num_slots;
        #     lookup() only claims valid prefixes so the connector never asks to
        #     load an evicted block (correctness under eviction).
        # Data store replaces the per-block .bin; the per-increment INDEX is a
        # tiny inc_*.slot file holding the bump_base.  LICHT_ROUND_KV_ARENA=0
        # falls back to the .bin (raw) path.
        self._arena = (os.environ.get("LICHT_ROUND_KV_ARENA", "1") == "1")
        self._arena_gb = float(os.environ.get(
            "LICHT_ROUND_KV_ARENA_GB", "24"))
        # DIAGNOSTIC (LICHT_ROUND_KV_SYNC_FIRST=1): drain the GPU before the
        # load and time it separately, so we can tell whether the load is slow
        # because it contends with the prior step's still-running forward
        # (drain large + post-drain load fast) or because the op itself is slow
        # on the real paged cache (drain ~0 + load still slow).
        self._sync_first = (
            os.environ.get("LICHT_ROUND_KV_SYNC_FIRST", "0") == "1")
        # ---- FUSED scatter (LICHT_ROUND_KV_FUSED=1) ----
        # Replace the per-chunk nL `index_put`s with ONE custom-CUDA-kernel
        # launch (see fused_scatter.py).  Cuts per-chunk dispatches nL->1 so the
        # busy serving process can keep the GPU fed (the per-layer loop starves
        # it).  Opt-in until serving-validated; falls back to Python if the
        # kernel won't compile or the layout is unsupported.
        self._fused = (os.environ.get("LICHT_ROUND_KV_FUSED", "0") == "1")
        # Single CPU<->NPU transfer selector. The launcher validates this too,
        # but validate here so direct users cannot create an ambiguous store.
        self._npu_transfer_mode = os.environ.get(
            "LICHT_ROUND_KV_TRANSFER_MODE", "dma").strip().lower()
        _npu_transfer_modes = {
            "dma", "staging", "torch", "staging_per_layer"
        }
        if self._npu_transfer_mode not in _npu_transfer_modes:
            raise ValueError(
                "LICHT_ROUND_KV_TRANSFER_MODE must be one of "
                "dma, staging, torch, staging_per_layer; got "
                f"{self._npu_transfer_mode!r}")
        self._npu_transfer_effective_mode = self._npu_transfer_mode

        self._fused_fn = None          # compiled licht_scatter callable
        self._fused_gather_fn = None   # NPU staged licht_gather callable
        self._fused_backend = ""
        self._fused_uses_layers = False
        self._layer_ptrs = None        # int64 [nL] data_ptr() of each KV layer
        self._fused_layers = None      # keep refs alive
        self._fused_P = 0              # prod(rest)
        self._fused_NBLK = 0           # blocks per layer
        self._arena_mm = None          # python mmap over the shm arena file
        self._arena_fd = None
        self._arena_addr = 0           # base host pointer (for register)
        self._arena_device_addr = 0    # mapped NPU pointer; CUDA uses host addr
        self._npu_transfer_active_logged = set()
        self._arena_direct_calls = 0
        self._arena_direct_fallback_reason = ""
        self._arena_bytes = 0
        self._arena_view = None        # torch tensor [num_slots, nL, 2, *rest]
        self._slot_bytes = 0           # bytes per block (all layers)
        self._num_slots = 0
        self._arena_dtype = None
        self._arena_rest = None        # *rest dims of a layer block
        self._arena_dim = None         # 1 FlashAttention / 0 MLA
        self._arena_nL = 0
        self._arena_mapped = False     # mmap + slot layout derived
        self._arena_registered = False  # cudaHostRegister done (prefill)
        self._is_producer = True        # set in bind_kv_caches (role label)
        self._arena_lock = threading.Lock()   # guards the bump counter
        # ---- Phase A: arena eviction policy (job-aware + prefix-protect)
        # _slot_to_inc: physical slot_id (in [0, num_slots)) -> (job_id,
        #   inc_start_block, inc_end_block).  Updated on every successful
        #   _write_inc_arena; older mappings are overwritten when bump
        #   wraps and reuses the slot.
        # _job_to_slots: job_id -> set of slot_ids it currently occupies.
        #   Inverse of _slot_to_inc; lets delete(job_id) run in O(blocks)
        #   instead of O(num_slots).
        # _finished_jobs: job_ids the scheduler told us are done.  These
        #   jobs' slots are NOT protected (free to overwrite) and their
        #   manifests are deleted by mark_finished.
        # All three are guarded by _arena_lock.
        self._slot_to_inc: dict = {}
        self._job_to_slots: dict = {}
        self._finished_jobs: set = set()
        self._hdr_mm = None            # shm header: [0]=next_slot (int64 bump)
        self._hdr = None               # numpy int64 view over the header
        self._cudart = None            # cached ctypes libcudart
        # caches to kill the per-load `meta` cost (file I/O): .slot files are
        # write-once-immutable -> cache path->bump_base forever; the increment
        # list is cached per job and invalidated by the job dir's mtime (bumps
        # whenever decode adds/replaces an increment).
        self._slot_cache: dict = {}    # path -> bump_base (immutable)
        # job_id -> (monotonic_ts, [(s,e,path)]).  TTL-gated (C): decode writes
        # a new increment every round so dir mtime changes constantly and an
        # mtime cache never hits; a short TTL avoids re-listdir'ing for every
        # request in a wave.  Stale <= TTL only delays seeing a brand-new
        # increment (-> that sliver recomputes), never wrong data.
        self._inc_cache: dict = {}
        self._inc_ttl = float(os.environ.get("LICHT_ROUND_KV_INC_TTL", "1.0"))

        # ============================================================
        # Stage 2 LRU arena (env: LICHT_ROUND_KV_LRU=1)
        # ============================================================
        # 当开启时, arena 使用全新 slot-paged LRU 实现:
        #   - hdr 格式: mutex + bitmap + slot_state (~1MB, 含 Stage 6 预留)
        #   - 分配: bitmap first-fit
        #   - 淘汰: per-job LRU (manifest mtime) + tail-first
        #   - .slot 文件格式: per-block (slot_id, gen)
        #   - 跨进程同步: pthread_mutex_t PROCESS_SHARED + ROBUST
        #   - reader 保护: per-slot atomic pin
        #   - self-heal: evict 后 _last_stored 回退
        #
        # FIFO 代码路径不变, 不开 env 时默认仍走 FIFO bump 环.
        self._lru_enabled = (
            os.environ.get("LICHT_ROUND_KV_LRU", "0") == "1")
        self._lru_store = None    # LruArenaStore, 由 _arena_init 设置
        # 直读 kernel (arena host pinned -> paged, 无 GPU staging). prefill 端
        # arena cudaHostRegister 后可用; 由 _setup_arena_direct 设置.
        self._arena_direct_fn = None      # licht_scatter_from_arena callable
        self._arena_direct_layer_fn = None  # ★ per-layer 流水 callable
        self._arena_gather_layer_fn = None  # ★ per-layer 直写 callable (store)
        # NPU direct store is owned exclusively by the unified transfer mode.
        # CUDA retains its established direct-store behavior.
        self._store_direct = True
        self._arena_direct_layer_names = []  # 有序层名 (与 _arena_direct_layers 对齐)
        self._arena_direct_layer_ptrs = None  # int64 GPU [nL] paged data_ptr
        self._arena_direct_layers = []    # 各层 paged tensor (keep alive)
        self._arena_direct_P = 0          # prod(rest)
        self._arena_direct_NBLK = 0       # blocks per layer
        # LRU 直读 load 的 pipelined GPU timing (上一波 load 的 event, 下波读)
        self._lru_pipe_ev = None
        # ★ arena 逐层流水 load 状态. CUDA direct 和 NPU
        # staging_per_layer 共用这组生命周期字段.
        self._plr_events: dict = {}       # layer_name -> device Event
        self._plr_handle = None           # BatchLoadHandle (unpin)
        self._plr_active = False
        self._plr_pipe_ev = None          # (e0, e1, gb) 上波逐层总耗时, 下波打
        # ★ 索引 GPU tensor 必须留活到 forward 后 (copy stream 跨 32 层引用它们):
        # 否则函数返回即被 allocator 标记可复用, main stream 分配抢占覆写 → scatter
        # 读乱 slot 越界. (批量版靠全局 wait_event 顺带保护; 流水版无全局 wait.)
        self._plr_src = None
        self._plr_dst = None
        # NPU staging_per_layer 的 driver 只允许预取一层: wait_layer(i)
        # 将 compute stream 挂到 layer-i event 后, 才放行 layer i+1.
        self._plr_issued: dict = {}
        self._plr_gate = None
        self._plr_gate_released: set = set()
        self._plr_driver = None
        self._plr_generation = 0
        self._plr_error = None
        # Updated by the NPU per-layer driver. Read by wait_layer's timed
        # diagnostic loop when a layer has not been issued for 10+ seconds.
        self._plr_driver_stage = "idle"
        self._plr_driver_layer_name = None
        self._plr_driver_layer_index = -1
        self._plr_driver_stage_started = 0.0
        # post-load gen 校验失败计数 (金丝雀). 理论上恒为 0: pin+gen 双原子机制
        # 保证 (1) pin 前被 evict -> gen 变 -> try_pin 失败 -> miss 重算;
        # (2) pin 后 -> can_evict 挡住 evict -> gen 不变. 所以 load 完 gen 必与
        # pin 时一致. 此计数 > 0 == pin/evict 不变量被破坏 (严重 bug), error 报警.
        self._lru_postload_fail_count = 0

        # ============================================================
        # SSD tier (P0 骨架, env: LICHT_SSD_TIER=1)
        # ============================================================
        # 三层存储的最冷层 (ssd_tier.py): CPU arena 驱逐时 bg evictor 把活跃
        # job 的 inc 降级到 SSD (P1), lookup miss 时从 SSD promote 回 CPU
        # (P2). 账本是第二个 LruArenaStore (元数据在 shm), 数据是 SSD 上单个
        # fallocate 大文件. 默认关; 初始化失败自动禁用 (best-effort), 主路径
        # 不受影响. 实例化在 _arena_init 末尾 (需 slot_bytes, worker 侧才知).
        self._ssd_enabled = os.environ.get("LICHT_SSD_TIER", "0") == "1"
        self._ssd_path = os.environ.get("LICHT_SSD_PATH", "")
        self._ssd_gb = float(os.environ.get("LICHT_SSD_GB", "100"))
        self._ssd_meta_path = os.environ.get(
            "LICHT_SSD_META_PATH", "/dev/shm/licht_ssd_meta")
        # P1 占位: 降级写线程数 (实测该盘写并发无收益, 2 够) / 降级队列深度
        # (有限深, 盘追不上时放弃降级退化为丢弃) / O_DIRECT 开关 (A/B 用).
        self._ssd_writers = int(os.environ.get("LICHT_SSD_WRITERS", "2"))
        self._ssd_queue_depth = int(os.environ.get("LICHT_SSD_QUEUE", "64"))
        self._ssd_direct = os.environ.get("LICHT_SSD_DIRECT", "0") == "1"
        self._ssd_tier = None    # SsdTier, 由 _arena_init 设置 (worker 侧)
        # ---- P2: 升级 (promote, admit 后同步基线) ----
        # claim 时两层拼接 lookup: CPU 匹配停在 a 后续探 SSD 账本 -> [a,c)
        # 计入 claim; worker load 前把该段 pread 回 CPU 再统一上 GPU.
        # Baseline 要求完整复用历史前缀，因此 0 表示不设语义上限。若线上
        # 需要 tail-latency 策略，可显式设置正值；不能让默认值静默截断命中。
        self._ssd_promote = (
            os.environ.get("LICHT_SSD_PROMOTE", "1") == "1")
        self._ssd_promote_max_mb = int(
            os.environ.get("LICHT_SSD_PROMOTE_MAX_MB", "0"))
        # ---- P2 收益闸门: 搬 < 算 才 claim ("SSD 不劣于纯 CPU" 的数学保证).
        #   搬运估计 = 段字节 / BW_MBPS (按设备实测配: 本机 SATA 级 ~400,
        #     NVMe 到货后调 ~3000; 实测见 ssd_contention_bench)
        #   重算估计 = 段 token / RECOMPUTE_TOKS (8B@A800 真算力 ~1.2 万 tok/s)
        #   FACTOR: 搬 < 算×FACTOR 才放行; 99 = 强制放行 (功能验证用).
        # 慢盘上闸门常闭是【正确经济学】(重算比搬快), 不是缺陷.
        self._ssd_bw_mbps = float(
            os.environ.get("LICHT_SSD_BW_MBPS", "400"))
        self._ssd_recompute_toks = float(
            os.environ.get("LICHT_SSD_RECOMPUTE_TOKS", "12000"))
        self._ssd_promote_factor = float(
            os.environ.get("LICHT_SSD_PROMOTE_FACTOR", "1.0"))
        self._cpu_landing_reserve_slots = int(os.environ.get(
            "LICHT_CPU_LANDING_RESERVE_SLOTS", "0"))
        self._cpu_landing_reserve_frac = float(os.environ.get(
            "LICHT_CPU_LANDING_RESERVE_FRAC", "0.10"))
        self._ssd_promote_blocking = (
            os.environ.get("LICHT_SSD_PROMOTE_BLOCKING", "1") == "1")
        self._ssd_promote_retry_s = float(os.environ.get(
            "LICHT_SSD_PROMOTE_RETRY_S", "0.05"))
        self._ssd_promote_warn_s = float(os.environ.get(
            "LICHT_SSD_PROMOTE_WARN_S", "1.0"))
        # Serialize local landing operations from the last free-space check
        # through allocation/publication. Cross-process allocation remains
        # protected by the arena allocator mutex.
        self._landing_op_lock = threading.Lock()
        self._formal_landing_state_lock = threading.Lock()
        self._formal_landing_waiters = 0
        # ★ 收益闸门开关 (2026-07-05 用户决策): 默认【关】—— 哪怕搬比重算慢也搬.
        #   理由: 慢盘上闸门常闭 -> SSD 层等于死重, prefill 根本用不到它; 要先把
        #   "SSD 真能端到端复用" 跑通再谈经济学. 打开 (=1) 恢复 "搬<算×FACTOR
        #   才放行" 的老行为.  注意: 门一旦关, prefill claim 会把 SSD 段计入
        #   anchor -> 必须配合 scheduler 的 chunk 计划钉死 (LICHT_DYN_PIN_CAP)
        #   一起用, 否则 SSD promote 失败会污染 timeline (见 2026-07-04 复盘).
        self._ssd_gate_enabled = (
            os.environ.get("LICHT_SSD_PROMOTE_GATE", "0") == "1")
        self._ssd_lookup_store = None    # scheduler 侧 SSD 只读表 (lazy)
        self._ssd_lk_slot_bytes = 0      # 来自 _ssd_meta.json (算 MAX_MB 块数)
        self._stat_promote_ok = 0
        self._stat_promote_fail = 0
        self._stat_promote_blocks = 0
        self._stat_promote_ms = 0.0
        self._stat_promote_gated = 0     # 收益闸门拒绝 (重算更快) 的段数
        # ---- P2 修 (2026-07-05): Phase2 defer 期后台修复搬运 ----
        # 单后台线程 + 有限深队列: 把 "CPU 有洞、洞在 SSD" 的历史段搬回
        # CPU (不占引擎), CPU 齐后调度器按纯 CPU 判定 admit. 幂等 (内容
        # 寻址), 失败只影响收敛速度 (下轮探测重试), 不影响正确性.
        promote_queue_default = (
            "128" if os.environ.get(
                "LICHT_V3_SHADOW_TIERING_EXPERIMENT", "0") == "1" else "32")
        self._promote_queue_depth = max(int(os.environ.get(
            "LICHT_V3_SHADOW_PROMOTE_QUEUE", promote_queue_default)), 1)
        self._promote_q: "queue.PriorityQueue" = queue.PriorityQueue(
            maxsize=self._promote_queue_depth)
        self._promote_thread = None
        self._promote_stop = False
        self._promote_start_lock = threading.Lock()
        self._promote_seq = itertools.count()
        self._promote_tls = threading.local()
        self._promote_enqueue_tls = threading.local()
        self._shadow_promote_high_reserve = min(max(int(os.environ.get(
            "LICHT_V3_SHADOW_PROMOTE_HIGH_RESERVE", "32")), 0),
            max(self._promote_queue_depth - 1, 0))
        self._shadow_promote_chunk_blocks = max(int(os.environ.get(
            "LICHT_V3_SHADOW_PROMOTE_CHUNK_BLOCKS", "32")), 1)
        self._shadow_promote_space_timeout_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_PROMOTE_SPACE_TIMEOUT_S", "0.01")), 0.001)
        self._shadow_promote_retry_window_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_PROMOTE_RETRY_WINDOW_S", "0.25")), 0.0)
        self._shadow_promote_retry_interval_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_PROMOTE_RETRY_INTERVAL_S", "0.005")), 0.001)
        self._shadow_exact_prepare_timeout_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_EXACT_PREPARE_TIMEOUT_S", "0.75")), 0.0)
        self._shadow_exact_retry_window_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_EXACT_RETRY_WINDOW_S", "3.0")), 0.0)
        self._shadow_exact_evict_budget_ms = max(float(os.environ.get(
            "LICHT_V3_SHADOW_EXACT_EVICT_BUDGET_MS", "2.0")), 0.1)
        self._shadow_formal_lru_grace_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_FORMAL_LRU_GRACE_S", "0.05")), 0.0)
        self._shadow_formal_evict_budget_ms = max(float(os.environ.get(
            "LICHT_V3_SHADOW_FORMAL_EVICT_BUDGET_MS", "5.0")), 0.1)
        self._shadow_store_prepare_timeout_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_STORE_PREPARE_TIMEOUT_S", "0.25")), 0.0)
        # MANIFEST predictions are lower-confidence and often arrive earlier
        # than exact proxy HASH hints. Keep enough arena headroom after each
        # such landing that the prefetched blocks can survive until admit.
        # This only gates experimental MANIFEST work. Exact HASH prepares its
        # mandatory capacity separately; foreground keeps the baseline policy.
        self._shadow_manifest_survival_slots = max(int(os.environ.get(
            "LICHT_V3_SHADOW_MANIFEST_SURVIVAL_SLOTS", "0")), 0)
        self._shadow_manifest_survival_frac = max(float(os.environ.get(
            "LICHT_V3_SHADOW_MANIFEST_SURVIVAL_FRAC", "0.125")), 0.0)
        self._shadow_cpu_pin_enabled = (
            os.environ.get("LICHT_V3_SHADOW_CPU_PIN", "1") == "1")
        self._shadow_cpu_pin_max_frac = min(max(float(os.environ.get(
            "LICHT_V3_SHADOW_CPU_PIN_MAX_FRAC", "0.15")), 0.0), 1.0)
        self._shadow_cpu_pin_grace_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_CPU_PIN_GRACE_S", "1.0")), 0.0)
        self._shadow_cpu_pin_lock = threading.Lock()
        self._shadow_cpu_pins: list[dict] = []
        self._shadow_cpu_pinned_blocks = 0
        self._shadow_cpu_pin_stats = {
            "pinned": 0, "expired": 0, "reclaimed": 0, "pin_failed": 0,
            "budget_drop": 0, "renewed": 0, "handed_off": 0,
        }
        self._shadow_promote_lock = threading.Lock()
        self._shadow_promote_pending: set[tuple[str, int, int]] = set()
        # An exact tokenized HASH hint supersedes lower-confidence job
        # manifest work for the same real round.  The set is bounded by the
        # pin/prefetch lifecycle and is cleared when the formal load starts.
        self._shadow_exact_rounds: dict[tuple[str, int], float] = {}
        # Number of queued or active exact HASH batches. A running MANIFEST
        # batch checks this between chunks and yields the single SSD worker.
        self._shadow_exact_pending_tasks = 0
        self._shadow_intent_stats: dict[str, int] = {}
        self._shadow_prefetch_lock = threading.Lock()
        self._shadow_prefetch_records: dict[tuple[str, int], dict] = {}
        # hash -> {(job_id, round, block_index), ...}. Entries exist only
        # while their prediction is awaiting real admission.
        self._shadow_prefetch_hash_index: dict[int, set[tuple]] = {}
        self._shadow_prefetch_stats = {
            "read_blocks": 0,
            "matched_prompt_blocks": 0,
            "consumed_blocks": 0,
            "evicted_before_admit_blocks": 0,
            "not_required_blocks": 0,
            "mismatched_blocks": 0,
            "expired_blocks": 0,
            "foreground_ssd_blocks": 0,
            "by_source": {},
        }
        self._shadow_prefetch_evict_stats = {
            "blocks": 0,
            "age_ms_sum": 0.0,
            "age_ms_min": None,
            "age_ms_max": 0.0,
            "need_delta_ms_sum": 0.0,
            "before_need_blocks": 0,
            "after_need_blocks": 0,
            "free_after_sum": 0,
            "free_after_min": None,
            "free_after_max": 0,
            "age_buckets": {},
            "paths": {},
            "sources": {},
            "confirmed_missing_at_admit_blocks": 0,
            "reloaded_before_admit_blocks": 0,
            "missing_without_observed_evict_blocks": 0,
        }
        self._shadow_prefetch_expire_grace_s = max(float(os.environ.get(
            "LICHT_V3_SHADOW_PREFETCH_EXPIRE_GRACE_S", "10.0")), 0.0)
        self._shadow_prefetch_last_log_ts = 0.0
        # Shadow N+1 first-layer prefetch. The queue is fed by connector
        # metadata with put_nowait; all CPU gather/NPU work runs here.
        self._shadow_tiering_experiment = (
            os.environ.get("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "0") == "1")
        self._prefetch_timing_mode = os.environ.get(
            "LICHT_V3_PREFETCH_TIMING", "off").strip().lower()
        self._prefetch_lifecycle_enabled = (
            self._shadow_tiering_experiment
            or self._prefetch_timing_mode in ("eager", "lookup"))
        self._shadow_trace_intents = (
            os.environ.get("LICHT_V3_SHADOW_TRACE_INTENTS", "0") == "1")
        self._shadow_trace_evict_attr = (
            os.environ.get("LICHT_V3_SHADOW_TRACE_EVICT_ATTR", "1") == "1")
        # FINISHED already reports aggregate transfer time and block counts.
        # Chunk-level success logs are opt-in because they are costly at load.
        self._shadow_trace_promote_chunks = (
            os.environ.get("LICHT_V3_SHADOW_TRACE_PROMOTE_CHUNKS", "0") == "1")
        self._shadow_trace_lifecycle_verbose = (
            os.environ.get(
                "LICHT_V3_SHADOW_TRACE_LIFECYCLE_VERBOSE", "0") == "1")
        self._first_layer_prefetch_q: "queue.Queue" = queue.Queue(maxsize=32)
        self._first_layer_prefetch_thread = None
        self._first_layer_registry = None
        self._shadow_staging_capacity_bytes = 0
        if self._ssd_enabled and not self._ssd_path:
            logger.warning(
                "LICHT_SSD_TIER=1 但 LICHT_SSD_PATH 未设置 -> SSD tier 禁用")
            self._ssd_enabled = False

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def bind_kv_caches(self, kv_caches: dict,
                       is_producer: bool = True) -> None:
        self._kv_caches = kv_caches or {}
        self._is_producer = bool(is_producer)
        device_type = None
        for v in self._kv_caches.values():
            layer = v[0] if isinstance(v, (list, tuple)) else v
            try:
                self._device = layer.device
                device_type = layer.device.type
                self._device_type = device_type
                self._is_cuda = (device_type == "cuda")
                self._is_npu = (device_type == "npu")
            except Exception:
                pass
            break
        if self._is_npu:
            # This selector owns NPU path selection. The older generic fused
            # flag must not create an implicit fallback edge.
            self._fused = self._npu_transfer_mode in (
                "staging", "staging_per_layer")
            self._npu_transfer_effective_mode = self._npu_transfer_mode
            logger.info(
                "round-kv NPU TRANSFER MODE: role=%s configured=%s effective=%s",
                "prefill" if self._is_producer else "decode",
                self._npu_transfer_mode,
                self._npu_transfer_effective_mode)
        # CUDA uses pinned arena + direct kernels when available.  Ascend/NPU
        # still needs the CPU arena/LRU/SSD metadata path, but cannot use
        # cudaHostRegister or CUDA scatter kernels, so initialize without
        # registration and let load/store fall back to staging copies.
        if self._arena and device_type in ("cuda", "npu"):
            try:
                # Prefill (producer) LOADS -> needs cudaHostRegister for fast H2D
                # + the direct (no-staging) scatter kernel.  Decode (consumer)
                # 原本只 memcpy 写 shm 故跳过 register; 但 consumer 现在也做复用
                # LOAD, 不 register 就走逐请求 staging(整段前缀搬 GPU)→ 长前缀 OOM.
                # 故 _consumer_direct 默认让 consumer 也 register → 直读无 staging.
                register = self._is_cuda and (
                    bool(is_producer) or self._consumer_direct)
                self._arena_init(register=register)
                if (self._is_npu
                        and self._npu_transfer_effective_mode == "dma"):
                    self._npu_enable_arena_direct()
            except Exception as e:  # pragma: no cover
                logger.warning("round-kv ARENA init failed (%s); "
                               "falling back to .bin path", e)
                self._arena_mapped = False
                self._arena_registered = False
        if self._shadow_tiering_experiment and self._is_npu:
            try:
                backend = self._device_backend()
                props = backend.get_device_properties(self._device)
                total_memory = int(getattr(props, "total_memory", 0))
                from .tiering_policy import staging_capacity_bytes
                from .tiering_intent import StagedPrefixRegistry
                self._shadow_staging_capacity_bytes = staging_capacity_bytes(
                    total_memory,
                    float(os.environ.get(
                        "LICHT_V3_FORMAL_MEMORY_UTILIZATION", "0.90")),
                    float(os.environ.get(
                        "LICHT_V3_SHADOW_STAGING_FRACTION", "0.05")))
                self._first_layer_registry = StagedPrefixRegistry(
                    self._shadow_staging_capacity_bytes)
                logger.info(
                    "shadow first-layer staging capacity=%d bytes (%.2f%%)",
                    self._shadow_staging_capacity_bytes,
                    100.0 * self._shadow_staging_capacity_bytes
                    / max(total_memory, 1))
            except Exception as e:
                logger.warning("shadow NPU staging disabled: %s", e)
                self._first_layer_registry = None
        self._maybe_start_hbm_probe()

    def _synchronize_device(self) -> None:
        """Fence device work issued by this thread when a caller needs visibility.

        CUDA keeps the old current-stream behavior.  Ascend/torch-npu exposes a
        torch.npu module; use it when present.  CPU-only test paths are no-ops.
        """
        try:
            import torch
            if self._is_cuda:
                torch.cuda.current_stream().synchronize()
            elif self._is_npu and hasattr(torch, "npu"):
                torch.npu.synchronize()
        except Exception:
            pass

    def _device_backend(self):
        """Return torch's device module for stream/event operations.

        CUDA and torch-npu expose very similar stream/event APIs, but not all
        signatures are identical.  Keep the differences contained here so the
        round-kv data path can use one code path for both backends.
        """
        try:
            import torch
            if self._is_cuda:
                return torch.cuda
            if self._is_npu and hasattr(torch, "npu"):
                return torch.npu
        except Exception:
            return None
        return None

    def _set_device_for_backend(self) -> None:
        backend = self._device_backend()
        if backend is None:
            return
        try:
            backend.set_device(self._device)
        except Exception:
            pass

    def _new_device_stream(self):
        backend = self._device_backend()
        if backend is None or not hasattr(backend, "Stream"):
            return None
        try:
            return backend.Stream()
        except Exception:
            return None

    def _stream_context(self, stream):
        backend = self._device_backend()
        if stream is None or backend is None or not hasattr(backend, "stream"):
            return _nullctx()
        try:
            return backend.stream(stream)
        except Exception:
            return _nullctx()

    def _new_device_event(self, enable_timing: bool = False):
        backend = self._device_backend()
        if backend is None or not hasattr(backend, "Event"):
            return None
        try:
            if enable_timing:
                return backend.Event(enable_timing=True)
            return backend.Event()
        except TypeError:
            try:
                return backend.Event()
            except Exception:
                return None
        except Exception:
            return None

    def _record_event(self, stream=None, enable_timing: bool = False):
        ev = self._new_device_event(enable_timing=enable_timing)
        if ev is None:
            return None
        try:
            if stream is not None:
                ev.record(stream)
            else:
                ev.record()
            return ev
        except Exception:
            return None

    def _current_stream_wait_event(self, ev) -> None:
        if ev is None:
            self._synchronize_device()
            return
        backend = self._device_backend()
        if backend is None or not hasattr(backend, "current_stream"):
            self._synchronize_device()
            return
        try:
            backend.current_stream().wait_event(ev)
        except Exception:
            self._synchronize_device()

    # ------------------------------------------------------------------
    # Resident shared pinned ARENA
    # ------------------------------------------------------------------
    def _arena_path(self) -> str:
        return os.path.join(self.storage_path, "_arena.bin")

    def _arena_hdr_path(self) -> str:
        return os.path.join(self.storage_path, "_arena.hdr")

    def _arena_meta_path(self) -> str:
        # worker 写 {num_slots, block_size}, scheduler 侧据此 lazy 开只读表
        return os.path.join(self.storage_path, "_arena_meta.json")

    def _ensure_lookup_store(self) -> None:
        """★ scheduler 侧 lazy 开一个"只读表"的 LruArenaStore (无 GPU 绑定).

        bind_kv_caches 只在 worker 侧调 → 只有 worker 的 _lru_store 被建; 但 lookup
        (get_num/update_state) 跑在 scheduler 侧实例上, _lru_store=None → lookup_resolve
        过去落到 self.lookup 读 .slot 文件 (~32ms). 这里从 worker 写的 meta 拿 num_slots,
        open_or_create 共享同一 shm hdr (只用来 ht_probe 查表), 让 lookup 走 C 表快路径.
        worker 侧 _lru_store 已存在, 直接返回不进这里.
        """
        if self._lru_store is not None or not self._lru_enabled:
            return
        try:
            with open(self._arena_meta_path()) as f:
                meta = json.load(f)
            from vllm.v1.core.sched.licht_v3.arena_lru_store import (
                LruArenaStore)
            self._lru_store = LruArenaStore.open_or_create(
                self.storage_path,
                num_slots=int(meta["num_slots"]),
                block_size=int(meta["block_size"]),
                wait_timeout_s=5.0)
            logger.info(
                "round-kv scheduler-side lookup store opened (table-only, "
                "num_slots=%d, content_addr=%s)",
                int(meta["num_slots"]), self._lru_store.content_addr)
        except Exception:
            # meta 还没写 (worker 未起完) / 打开失败 → 本次 lookup 退回文件路径,
            # 下次再试 (文件 open 失败很快, 不 log 避免刷屏).
            pass

    def _cuda_host_register(self, addr: int, size: int) -> int:
        import ctypes
        if self._cudart is None:
            rt = ctypes.CDLL("libcudart.so")
            rt.cudaHostRegister.restype = ctypes.c_int
            rt.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                            ctypes.c_uint]
            rt.cudaGetErrorString.restype = ctypes.c_char_p
            rt.cudaGetErrorString.argtypes = [ctypes.c_int]
            self._cudart = rt
        return self._cudart.cudaHostRegister(
            ctypes.c_void_p(addr), ctypes.c_size_t(size), ctypes.c_uint(0))

    def _cuda_err_str(self, rc: int) -> str:
        try:
            import ctypes
            s = self._cudart.cudaGetErrorString(ctypes.c_int(int(rc)))
            return s.decode() if s else "?"
        except Exception:
            return "?"

    def _arena_numa_interleave(self, addr: int, size: int) -> None:
        """mbind(MPOL_INTERLEAVE) 把 arena 页摊到所有 NUMA 节点, 提聚合内存带宽.
        默认关 (LICHT_ARENA_NUMA_INTERLEAVE=1 开): 拓扑相关, 单 GPU DMA 可能跨
        socket 反受 UPI 限制, 建议实测 A/B. 仅作用于 arena mmap, 不动模型权重.
        必须在 cudaHostRegister 前调 (注册 fault 页时才按此策略落节点)."""
        if os.environ.get("LICHT_ARENA_NUMA_INTERLEAVE", "0") != "1":
            return
        try:
            import ctypes
            nodes = sorted(
                int(d[4:]) for d in os.listdir("/sys/devices/system/node")
                if d.startswith("node") and d[4:].isdigit())
            if len(nodes) < 2:
                return
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            SYS_mbind = 237
            MPOL_INTERLEAVE = 3
            nwords = (max(nodes) // 64) + 1
            words = [0] * nwords
            for n in nodes:
                words[n // 64] |= (1 << (n % 64))
            NMask = ctypes.c_ulong * nwords
            nodemask = NMask(*words)
            maxnode = nwords * 64
            rc = libc.syscall(
                ctypes.c_long(SYS_mbind), ctypes.c_void_p(addr),
                ctypes.c_size_t(size), ctypes.c_int(MPOL_INTERLEAVE),
                nodemask, ctypes.c_ulong(maxnode), ctypes.c_uint(0))
            if rc != 0:
                logger.warning(
                    "round-kv ARENA mbind(INTERLEAVE) 失败 rc=%d errno=%d "
                    "-> 留单节点", rc, ctypes.get_errno())
            else:
                logger.info("round-kv ARENA NUMA interleave 跨节点 %s", nodes)
        except Exception as e:  # pragma: no cover
            logger.warning("round-kv ARENA NUMA interleave 异常: %s", e)

    def _npu_enable_arena_direct(self) -> None:
        """Register host arena for direct ACL DMA; torch is the only fallback."""
        if not self._is_npu or not self._arena_mapped or not self._arena_addr:
            return
        try:
            from vllm.v1.core.sched.licht_v3.fused_scatter import (
                register_npu_host_memory)
            _t = time.time()
            self._arena_device_addr = register_npu_host_memory(
                self._arena_addr, self._arena_bytes)
            self._arena_registered = True
            self._setup_arena_direct()
            if self._arena_direct_fn is None:
                raise RuntimeError("direct symbols unavailable after registration")
            logger.info(
                "round-kv NPU DIRECT DMA REGISTERED: %.2fGB host=0x%x "
                "mapped=0x%x "
                "seconds=%.2f; awaiting first-call validation",
                self._arena_bytes / 1e9, self._arena_addr,
                self._arena_device_addr, time.time() - _t)
        except Exception as e:
            if self._arena_registered:
                try:
                    from vllm.v1.core.sched.licht_v3.fused_scatter import (
                        unregister_npu_host_memory)
                    unregister_npu_host_memory(self._arena_addr)
                except Exception as cleanup_error:
                    logger.warning("round-kv NPU host unregister failed: %s",
                                   cleanup_error)
            self._arena_registered = False
            self._arena_device_addr = 0
            self._npu_fallback_to_torch("dma_setup", e)

    def _arena_kernel_addr(self) -> int:
        # ACL H2D/D2H copies consume the registered CPU address. The mapped
        # device address is diagnostic only: AI Core mapped-host dereference is
        # unsupported on the target 910B3 runtime.
        return int(self._arena_addr)

    def _npu_fallback_to_torch(self, operation: str, error) -> None:
        """Disable every optimized NPU path; optimized modes never chain."""
        if not self._is_npu:
            return
        previous = self._npu_transfer_effective_mode
        self._npu_transfer_effective_mode = "torch"
        self._fused = False
        self._fused_fn = None
        self._fused_gather_fn = None
        self._arena_direct_fn = None
        self._arena_direct_layer_fn = None
        self._arena_gather_layer_fn = None
        self._arena_direct_fallback_reason = str(error)
        logger.warning(
            "round-kv NPU TRANSFER FALLBACK: role=%s configured=%s "
            "previous=%s operation=%s error=%s fallback=torch",
            "prefill" if self._is_producer else "decode",
            self._npu_transfer_mode, previous, operation, error)

    def _log_npu_transfer_active(self, direction: str) -> None:
        """Log the first successful load/store for each effective NPU mode."""
        if not self._is_npu:
            return
        mode = self._npu_transfer_effective_mode
        key = (mode, direction)
        if key in self._npu_transfer_active_logged:
            return
        self._npu_transfer_active_logged.add(key)
        logger.info(
            "round-kv NPU TRANSFER ACTIVE: role=%s direction=%s "
            "configured=%s effective=%s",
            "prefill" if self._is_producer else "decode", direction,
            self._npu_transfer_mode, mode)

    def _arena_init(self, register: bool) -> None:
        """mmap the shared arena + header, derive the per-slot block-major
        layout from kv_caches, and (prefill only) cudaHostRegister the region
        so H2D loads run at ~24GB/s.  Idempotent across the two processes:
        both O_CREAT+ftruncate to the same size (no-op the second time).  Fresh
        ftruncate zeroes the header -> next_slot starts at 0 (startup clears
        /dev/shm so no stale counter)."""
        import ctypes
        import mmap as _mmap
        import numpy as np
        import torch
        if not self._kv_caches:
            return
        ln0 = next(iter(self._kv_caches))
        kv0 = self._kv_caches[ln0]
        layer0 = kv0[0] if isinstance(kv0, (list, tuple)) else kv0
        rest = tuple(int(x) for x in layer0.shape[2:])
        if layer0.shape[0] == 2:
            dim = 1                                  # FlashAttention
        elif layer0.shape[1] == 2:
            dim = 0                                  # MLA / FlashInfer
        else:
            logger.warning("round-kv ARENA: unsupported layout %s",
                           tuple(layer0.shape))
            return
        nL = len(self._kv_caches)
        elsize = layer0.element_size()
        prest = 1
        for x in rest:
            prest *= x
        self._slot_bytes = nL * 2 * prest * elsize   # one block, all layers
        req = int(self._arena_gb * (1024 ** 3))
        self._num_slots = max(req // self._slot_bytes, 1)
        self._arena_bytes = self._num_slots * self._slot_bytes
        os.makedirs(self.storage_path, exist_ok=True)
        # ★ 写 meta, 让 scheduler 侧 _ensure_lookup_store 能 lazy 开只读表 lookup.
        try:
            _mp = self._arena_meta_path()
            _fd, _tmp = tempfile.mkstemp(dir=self.storage_path,
                                         prefix=".meta_", suffix=".tmp")
            with os.fdopen(_fd, "w") as _f:
                json.dump({"num_slots": int(self._num_slots),
                           "block_size": int(self.block_size)}, _f)
            os.replace(_tmp, _mp)
        except Exception:
            pass
        # ---- arena data file ----
        fd = os.open(self._arena_path(), os.O_CREAT | os.O_RDWR, 0o600)
        os.ftruncate(fd, self._arena_bytes)
        mm = _mmap.mmap(fd, self._arena_bytes, _mmap.MAP_SHARED,
                        _mmap.PROT_READ | _mmap.PROT_WRITE)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        # ★ P2 提带宽: NUMA interleave arena 跨节点, 摊内存控制器带宽 (arena 读/写
        # 不再挤单节点). 必须在 register 前设 (注册 fault 页时按此策略落节点). 默认
        # 关 (拓扑相关, 可能因 GPU 跨 socket DMA 反而略降); 用 mbind 只作用于 arena.
        self._arena_numa_interleave(addr, self._arena_bytes)
        if register:
            # ① 防创建竞态: 确保 arena.bin 已是全尺寸 (两端各自 ftruncate, 但若
            #    另一端正在创建, 这里再夹一次, 避免 register 的范围超出文件)。
            try:
                if os.fstat(fd).st_size < self._arena_bytes:
                    os.ftruncate(fd, self._arena_bytes)
            except OSError:
                pass
            _t = time.time()
            # ② 失败重试退避: decode 早到注册 256GB 偶发 rc=1 (瞬态: CUDA ctx/节点
            #    内存/文件就绪时序), 同 arena 稍后注册即成 (实测 prefill 晚 2min 成功)。
            #    退避重试跨过瞬态, 让两端都拿到直读 kernel。次数/退避可 env 调。
            _retries = int(os.environ.get("LICHT_ARENA_REG_RETRIES", "6"))
            _backoff = [3, 6, 12, 20, 30]
            rc = 1
            for _att in range(max(1, _retries)):
                rc = self._cuda_host_register(addr, self._arena_bytes)
                # 712 = cudaErrorHostMemoryAlreadyRegistered: 物理页已 pin (re-bind
                # 或同进程两 store) -> 区域可用, 视为成功.
                if rc in (0, 712):
                    break
                if _att < max(1, _retries) - 1:
                    _slp = _backoff[min(_att, len(_backoff) - 1)]
                    logger.warning(
                        "round-kv ARENA cudaHostRegister attempt %d/%d rc=%d (%s)"
                        " -> %ds 后重试", _att + 1, _retries, rc,
                        self._cuda_err_str(rc), _slp)
                    time.sleep(_slp)
            if rc in (0, 712):
                self._arena_registered = True
                logger.info(
                    "round-kv ARENA: registered %.1fGB in %.1fs (%.1f GB/s)",
                    self._arena_bytes / 1e9, time.time() - _t,
                    (self._arena_bytes / 1e9) / max(time.time() - _t, 1e-3))
            else:
                # ★ 注册失败 (如 consumer 跨进程双 pin 返回 rc=1): cudaHostRegister
                # 只是【直读 kernel】的优化, 失败【绝不能】废掉整个 arena/LRU!
                # 旧代码这里 close+return → decode 退回 .bin/FIFO, content_addr 关,
                # 不插哈希表 → prefill 查表全 miss → 跨轮复用归零 (回归). 现仅禁用
                # 直读: _arena_registered=False, 继续用未注册 mmap arena (staging
                # load), content_addr/LRU/复用全部正常.
                self._arena_registered = False
                logger.warning(
                    "round-kv ARENA cudaHostRegister 重试 %d 次仍失败 rc=%d (%s) -> "
                    "直读 kernel 禁用, 改用未注册 arena + staging load "
                    "(content_addr/复用不受影响)",
                    _retries, rc, self._cuda_err_str(rc))
        at = torch.frombuffer(mm, dtype=layer0.dtype)
        self._arena_view = at.view((self._num_slots, nL, 2) + rest)
        self._arena_mm = mm
        self._arena_fd = fd
        self._arena_addr = addr
        self._arena_dtype = layer0.dtype
        self._arena_rest = rest
        self._arena_dim = dim
        self._arena_nL = nL
        # ---- Stage 2 LRU arena: 跳过 FIFO bump hdr, 用 LruArenaStore ----
        if self._lru_enabled:
            try:
                from vllm.v1.core.sched.licht_v3.arena_lru_store import (
                    LruArenaStore)
                # 用 open_or_create: 跨进程 fcntl flock 互斥,
                # 谁先到谁创建+init bitmap, 后到的 mmap+sync.
                # prefill/decode 启动顺序无关.
                self._lru_store = LruArenaStore.open_or_create(
                    self.storage_path,
                    num_slots=self._num_slots,
                    block_size=self.block_size,
                    wait_timeout_s=60.0)
                self._lru_store.bind_data_writer(self._lru_data_writer)
                self._arena_mapped = True
                # 直读 kernel 需 arena 真的 cudaHostRegister 成功 (_arena_registered).
                # 按【实际注册结果】门控, 不按请求值 register: 注册失败 (rc!=0/712)
                # 时仍走 staging load, 但 LRU/content_addr/复用照常.
                if self._arena_registered:
                    self._setup_arena_direct()
                from vllm.v1.core.sched.licht_v3.arena_lru_store import (
                    _HAS_C_LOOKUP)
                logger.info(
                    "round-kv LRU arena bound (role=%s, device=%s, registered=%s, "
                    "num_slots=%d, slot_bytes=%.2fMB, free=%d, direct_kernel=%s, "
                    "content_addr=%s, lookup=%s)",
                    "producer" if self._is_producer else "consumer",
                    self._device,
                    self._arena_registered,
                    self._num_slots, self._slot_bytes / 1e6,
                    self._lru_store.free_count(),
                    self._arena_direct_fn is not None,
                    self._lru_store.content_addr,
                    ("C-fast" if (_HAS_C_LOOKUP
                                  and self._lru_store.content_addr)
                     else "PY/own-slot"))
                # ---- SSD tier (P0): 冷层骨架, 依赖 slot_bytes/LRU 账本就绪.
                # 失败只 log + 禁用 (best-effort), 绝不影响 CPU arena 主路径.
                if self._ssd_enabled:
                    try:
                        from vllm.v1.core.sched.licht_v3.ssd_tier import (
                            SsdTier)
                        self._ssd_tier = SsdTier.open_or_create(
                            meta_path=self._ssd_meta_path,
                            data_path=self._ssd_path,
                            ssd_gb=self._ssd_gb,
                            slot_bytes=self._slot_bytes,
                            block_size=self.block_size)
                        # ---- P1 接线: 降级数据面 + demote 回调 ----
                        # CPU arena mmap 作数据源 (pwrite 直达); LRU store 的
                        # bg evictor 扫描/闸门自此生效 (demote-ahead 洗衣模型,
                        # 见 arena_lru_store.bind_demote_fn 文档).
                        self._ssd_tier.bind_cpu_source(
                            self._arena_mm, self._slot_bytes)
                        # ring: copy victims into a sidecar-drained SHM ring.
                        # direct: synchronously O_DIRECT-write stable victims
                        # from the CPU mmap before the arena releases them.
                        _capture_mode = os.environ.get(
                            "LICHT_SSD_CAPTURE_MODE", "ring").strip().lower()
                        _capture_fn = (self._ssd_tier.capture_direct
                                       if _capture_mode == "direct" else
                                       self._ssd_tier.capture_inc)
                        self._lru_store.bind_demote_fn(
                            _capture_fn,
                            must_succeed=(_capture_mode == "direct"))
                        self._lru_store.bind_evict_observer(
                            self._shadow_prefetch_observe_evict)
                        # ARENA-STAT 周期日志显示"SSD 存了多少"用.
                        self._lru_store._capture_stats_fn = (
                            self._ssd_tier.stats)
                    except Exception as e:
                        logger.warning(
                            "round-kv SSD tier init failed: %s -> disabled",
                            e)
                        self._ssd_tier = None
                if self._fused:
                    self._setup_fused()
                return
            except Exception as e:
                logger.warning(
                    "round-kv LRU bind failed (%s); falling back to FIFO", e)
                self._lru_store = None
                # 继续走下面 FIFO 路径
        # ---- shared header (bump counter, FIFO 路径) ----
        hfd = os.open(self._arena_hdr_path(), os.O_CREAT | os.O_RDWR, 0o600)
        os.ftruncate(hfd, 4096)
        hmm = _mmap.mmap(hfd, 4096, _mmap.MAP_SHARED,
                         _mmap.PROT_READ | _mmap.PROT_WRITE)
        self._hdr = np.frombuffer(hmm, dtype=np.int64)
        self._hdr_mm = hmm
        self._arena_mapped = True
        logger.info("round-kv ARENA mapped: %.1fGB, %d slots, slot=%.3fMB, "
                    "register=%s", self._arena_bytes / 1e9, self._num_slots,
                    self._slot_bytes / 1e6, register)
        if self._fused and (self._is_cuda or self._is_npu):
            self._setup_fused()

    # ==================================================================
    # Stage 2 LRU arena 路径 (when LICHT_ROUND_KV_LRU=1)
    # ==================================================================
    def _lru_data_writer(self, slot_id: int, block_idx: int,
                         source_obj) -> None:
        """传给 LruArenaStore.bind_data_writer 的钩子.

        source_obj: block-major torch tensor [n_blocks, nL, 2, *rest] (CPU)
                    在 _write_inc_arena_lru 里已 permute 好
        copy source_obj[block_idx] -> self._arena_view[slot_id]
        """
        # arena_view 是 CPU shm 张量, source_obj 是 CPU 张量, host->host memcpy
        self._arena_view[slot_id].copy_(source_obj[block_idx])

    def _write_inc_arena_lru(self, job_id, start, end, tensors,
                             token_ids=None) -> bool:
        """LRU 版 write_inc: 把 tensors 字典 permute 成 block-major,
        交给 LruArenaStore.write_inc 处理 (内部 alloc + evict + memcpy + publish).

        返回 True 成功 / False 失败 (让 _do_store 失败时不推进进度, 下轮重试).
        """
        import torch
        layers = []
        for ln in self._kv_caches:
            t = tensors.get(ln)
            if t is None:
                return False                     # incomplete -> skip (不推进)
            layers.append(t.contiguous())
        stk = torch.stack(layers)
        if stk.shape[1] == 2:                    # FA per-layer [2, nbc, *rest]
            perm = [2, 0, 1] + list(range(3, stk.dim()))
        else:                                    # MLA per-layer [nbc, 2, *rest]
            perm = [1, 0, 2] + list(range(3, stk.dim()))
        bm = stk.permute(*perm).contiguous()     # [nbc, nL, 2, *rest]

        # token_ids: 由 _do_store 传入完整序列 (len >= end*block_size).
        # ★ Stage 6 内容寻址必须有真实 token_ids 才能算链式 block hash 做 dedup;
        # 非 content-addr 路径只用它写 manifest. 缺省 [] 时 dedup 会失败回退.
        ok = self._lru_store.write_inc(
            job_id=str(job_id),
            start_block=int(start),
            end_block=int(end),
            token_ids=list(token_ids) if token_ids is not None else [],
            source_obj=bm)
        if not ok:
            logger.warning(
                "round-kv LRU write_inc failed (job=%s start=%d end=%d nbc=%d)",
                str(job_id)[:32], start, end, bm.shape[0])
        return bool(ok)

    def _landing_reserve_slots(self) -> int:
        if self._lru_store is None:
            return 0
        try:
            nslots = int(getattr(self._lru_store._allocator, "num_slots", 0))
        except Exception:
            nslots = 0
        frac_slots = int(nslots * max(self._cpu_landing_reserve_frac, 0.0))
        # Keep a meaningful production reserve, but do not make tiny unit-test
        # arenas impossible to satisfy with a hard 1024-slot floor.
        prod_floor = 1024 if nslots >= 4096 else 0
        reserve = max(int(self._cpu_landing_reserve_slots), frac_slots,
                      prod_floor)
        return min(reserve, max(nslots - 1, 0))

    def _manifest_survival_reserve_slots(self) -> int:
        """CPU headroom retained after a low-priority MANIFEST prefetch."""
        if self._lru_store is None:
            return 0
        try:
            nslots = int(getattr(self._lru_store._allocator, "num_slots", 0))
        except Exception:
            nslots = 0
        frac_slots = int(nslots * self._shadow_manifest_survival_frac)
        bg_low = max(int(getattr(self._lru_store, "_bg_low", 0)), 0)
        reserve = max(self._landing_reserve_slots(),
                      self._shadow_manifest_survival_slots,
                      frac_slots, bg_low)
        return min(reserve, max(nslots - 1, 0))

    def _shadow_cpu_pin_limit(self) -> int:
        if self._lru_store is None or not self._shadow_cpu_pin_enabled:
            return 0
        try:
            nslots = int(getattr(self._lru_store._allocator, "num_slots", 0))
        except Exception:
            nslots = 0
        return max(int(nslots * self._shadow_cpu_pin_max_frac), 0)

    def _expire_shadow_cpu_pins(self, now: Optional[float] = None) -> int:
        now = time.time() if now is None else float(now)
        expired = []
        with self._shadow_cpu_pin_lock:
            kept = []
            for entry in self._shadow_cpu_pins:
                if float(entry["deadline"]) <= now:
                    expired.append(entry)
                    self._shadow_cpu_pinned_blocks -= int(entry["blocks"])
                else:
                    kept.append(entry)
            self._shadow_cpu_pins = kept
            self._shadow_cpu_pin_stats["expired"] += sum(
                int(entry["blocks"]) for entry in expired)
        for entry in expired:
            entry["handle"].release()
        return sum(int(entry["blocks"]) for entry in expired)

    def _renew_shadow_cpu_pins(self, job_id: str, agent_round: int,
                               predicted_need_ts: float,
                               source: str) -> int:
        """Extend a still-relevant N+1 lease on a fresh scheduler replay."""
        if not getattr(self, "_shadow_cpu_pin_enabled", False):
            return 0
        now = time.time()
        deadline = max(float(predicted_need_ts), now) + (
            self._shadow_cpu_pin_grace_s)
        renewed = 0
        with self._shadow_cpu_pin_lock:
            for entry in self._shadow_cpu_pins:
                if (entry["job_id"] != str(job_id)
                        or int(entry["agent_round"]) != int(agent_round)):
                    continue
                entry["deadline"] = max(float(entry["deadline"]), deadline)
                if str(source).upper() == "HASH":
                    entry["source"] = "HASH"
                renewed += int(entry["blocks"])
            self._shadow_cpu_pin_stats["renewed"] += renewed
        return renewed

    def _has_shadow_hash_pin(self, job_id: str, agent_round: int) -> bool:
        if not hasattr(self, "_shadow_cpu_pin_lock"):
            return False
        with self._shadow_cpu_pin_lock:
            return any(
                entry["job_id"] == str(job_id)
                and int(entry["agent_round"]) == int(agent_round)
                and entry["source"] == "HASH"
                for entry in self._shadow_cpu_pins)

    def _expire_shadow_exact_rounds_locked(self, now: float) -> None:
        if not hasattr(self, "_shadow_exact_rounds"):
            self._shadow_exact_rounds = {}
        self._shadow_exact_rounds = {
            key: deadline
            for key, deadline in self._shadow_exact_rounds.items()
            if float(deadline) > now
        }

    def _shadow_intent_note(self, name: str, value: int = 1) -> None:
        if not hasattr(self, "_shadow_intent_stats"):
            self._shadow_intent_stats = {}
        self._shadow_intent_stats[name] = (
            int(self._shadow_intent_stats.get(name, 0)) + int(value))

    def release_shadow_cpu_pins(self, job_id: str, agent_round: int,
                                *, reason: str = "handoff") -> int:
        """Release prediction pins after the formal load has acquired pins."""
        selected = []
        with self._shadow_cpu_pin_lock:
            kept = []
            for entry in self._shadow_cpu_pins:
                if (entry["job_id"] == str(job_id)
                        and int(entry["agent_round"]) == int(agent_round)):
                    selected.append(entry)
                    self._shadow_cpu_pinned_blocks -= int(entry["blocks"])
                else:
                    kept.append(entry)
            self._shadow_cpu_pins = kept
            released = sum(int(entry["blocks"]) for entry in selected)
            if reason == "handoff":
                self._shadow_cpu_pin_stats["handed_off"] += released
        if (released > 0 and reason == "handoff"
                and self._lru_store is not None):
            touch = getattr(self._lru_store, "touch_job_lru", None)
            if touch is not None:
                touch(str(job_id))
        for entry in selected:
            entry["handle"].release()
        if reason == "handoff":
            with self._shadow_promote_lock:
                self._shadow_exact_rounds.pop(
                    (str(job_id), int(agent_round)), None)
        return sum(int(entry["blocks"]) for entry in selected)

    def _shadow_cpu_pin_capacity_available(self, blocks: int) -> bool:
        if not self._shadow_cpu_pin_enabled:
            return True
        self._expire_shadow_cpu_pins()
        with self._shadow_cpu_pin_lock:
            available = (self._shadow_cpu_pinned_blocks + max(int(blocks), 0)
                         <= self._shadow_cpu_pin_limit())
            if not available:
                self._shadow_cpu_pin_stats["budget_drop"] += max(
                    int(blocks), 0)
            return available

    def _pin_shadow_cpu_result(self, job_id: str, agent_round: int,
                               slot_gen: list, predicted_need_ts: float,
                               source: str) -> bool:
        if not self._shadow_cpu_pin_enabled or not slot_gen:
            return True
        with self._shadow_cpu_pin_lock:
            already_pinned = {
                pair
                for entry in self._shadow_cpu_pins
                if (entry["job_id"] == str(job_id)
                    and int(entry["agent_round"]) == int(agent_round))
                for pair in entry.get("slot_keys", ())
            }
        fresh_slot_gen = [
            (int(slot), int(gen)) for slot, gen in slot_gen
            if (int(slot), int(gen)) not in already_pinned
        ]
        if not fresh_slot_gen:
            return True
        if not self._shadow_cpu_pin_capacity_available(len(fresh_slot_gen)):
            return False
        # Keep every lease independently revocable. In particular, an exact
        # HASH hint may find a very large historical prefix already resident
        # in CPU. Pinning that prefix as one handle made a later one-block
        # formal deficit revoke hundreds of imminent blocks at once.
        chunk_size = max(int(getattr(
            self, "_shadow_promote_chunk_blocks", 32)), 1)
        pinned_chunks = []
        for offset in range(0, len(fresh_slot_gen), chunk_size):
            pairs = fresh_slot_gen[offset:offset + chunk_size]
            handle = self._lru_store.load_pin_explicit(
                pairs, list(range(len(pairs))))
            if handle is None:
                for _pairs, acquired in pinned_chunks:
                    acquired.release()
                pinned_chunks = []
                break
            pinned_chunks.append((pairs, handle))
        if not pinned_chunks:
            with self._shadow_cpu_pin_lock:
                self._shadow_cpu_pin_stats["pin_failed"] += len(
                    fresh_slot_gen)
            return False
        deadline = max(float(predicted_need_ts), time.time()) + (
            self._shadow_cpu_pin_grace_s)
        entries = [{
            "job_id": str(job_id), "agent_round": int(agent_round),
            "source": str(source).upper(), "deadline": deadline,
            "blocks": len(pairs), "handle": handle,
            "slot_keys": frozenset(pairs),
        } for pairs, handle in pinned_chunks]
        with self._shadow_cpu_pin_lock:
            # Recheck after the lock-free pin. Concurrent foreground reclaim
            # may have changed the budget while try_pin was running.
            if (self._shadow_cpu_pinned_blocks + len(fresh_slot_gen)
                    > self._shadow_cpu_pin_limit()):
                self._shadow_cpu_pin_stats["budget_drop"] += len(
                    fresh_slot_gen)
                keep = False
            else:
                self._shadow_cpu_pins.extend(entries)
                self._shadow_cpu_pinned_blocks += len(fresh_slot_gen)
                self._shadow_cpu_pin_stats["pinned"] += len(fresh_slot_gen)
                keep = True
        if not keep:
            for entry in entries:
                entry["handle"].release()
        return keep

    def _reclaim_shadow_cpu_pins(self, need_blocks: int,
                                 exclude_job_id: Optional[str] = None,
                                 allowed_sources: Optional[set[str]] = None,
                                 reason: str = "") -> int:
        """Release revocable N+1 pins before a formal landing waits."""
        need_blocks = max(int(need_blocks), 0)
        if need_blocks <= 0:
            return 0
        self._expire_shadow_cpu_pins()
        allowed = ({str(source).upper() for source in allowed_sources}
                   if allowed_sources is not None else None)
        selected = []
        with self._shadow_cpu_pin_lock:
            candidates = sorted(
                (entry for entry in self._shadow_cpu_pins
                 if allowed is None or entry["source"] in allowed),
                key=lambda entry: (
                    0 if entry["source"] == "MANIFEST" else 1,
                    -float(entry["deadline"])))
            selected_ids = set()
            released = 0
            for entry in candidates:
                if (exclude_job_id is not None
                        and entry["job_id"] == str(exclude_job_id)):
                    continue
                selected.append(entry)
                selected_ids.add(id(entry))
                released += int(entry["blocks"])
                if released >= need_blocks:
                    break
            if selected_ids:
                self._shadow_cpu_pins = [
                    entry for entry in self._shadow_cpu_pins
                    if id(entry) not in selected_ids]
                self._shadow_cpu_pinned_blocks -= released
                self._shadow_cpu_pin_stats["reclaimed"] += released
                requested = min(need_blocks, released)
                self._shadow_cpu_pin_stats["reclaim_requested"] = int(
                    self._shadow_cpu_pin_stats.get("reclaim_requested", 0)
                ) + requested
                self._shadow_cpu_pin_stats["reclaim_overshoot"] = int(
                    self._shadow_cpu_pin_stats.get("reclaim_overshoot", 0)
                ) + max(released - need_blocks, 0)
                self._shadow_cpu_pin_stats["reclaim_entries"] = int(
                    self._shadow_cpu_pin_stats.get("reclaim_entries", 0)
                ) + len(selected)
                for source in ("MANIFEST", "HASH"):
                    source_blocks = sum(
                        int(entry["blocks"]) for entry in selected
                        if entry["source"] == source)
                    if source_blocks:
                        key = f"reclaimed_{source.lower()}"
                        self._shadow_cpu_pin_stats[key] = int(
                            self._shadow_cpu_pin_stats.get(key, 0)
                        ) + source_blocks
                if reason:
                    key = f"reclaimed_for_{str(reason).lower()}"
                    self._shadow_cpu_pin_stats[key] = int(
                        self._shadow_cpu_pin_stats.get(key, 0)) + released
        for entry in selected:
            entry["handle"].release()
        return sum(int(entry["blocks"]) for entry in selected)

    def _acquire_landing_op(self, speculative: bool) -> bool:
        """Give formal store/promote operations priority over prefetch."""
        if speculative:
            with self._formal_landing_state_lock:
                if self._formal_landing_waiters > 0:
                    return False
            acquired = self._landing_op_lock.acquire(
                timeout=self._shadow_promote_space_timeout_s)
            if not acquired:
                return False
            with self._formal_landing_state_lock:
                formal_waiting = self._formal_landing_waiters > 0
            if formal_waiting:
                self._landing_op_lock.release()
                return False
            return True

        with self._formal_landing_state_lock:
            self._formal_landing_waiters += 1
        try:
            self._landing_op_lock.acquire()
        finally:
            with self._formal_landing_state_lock:
                self._formal_landing_waiters -= 1
        return True

    def _ensure_cpu_landing_space(self, need_blocks: int, job_id: str,
                                  reason: str,
                                  timeout_s: float = 0.10,
                                  preserve_reserve: bool = False,
                                  reclaim_shadow_pins: bool = True,
                                  evict_budget_ms: float | None = None,
                                  min_evict_batch: int | None = None) -> bool:
        if self._lru_store is None:
            return True
        base_need = max(int(need_blocks), 0)
        reserve = self._landing_reserve_slots()
        mandatory = base_need + reserve if preserve_reserve else base_need
        soft_target = base_need + reserve
        try:
            nslots = int(getattr(self._lru_store._allocator, "num_slots", 0))
        except Exception:
            nslots = 0
        if nslots > 0:
            # The segment itself is mandatory; reserve is best-effort.
            mandatory = min(max(mandatory, base_need), nslots)
            soft_target = min(max(soft_target, mandatory), nslots)
        fn = getattr(self._lru_store, "ensure_free_slots", None)
        if fn is None:
            return True

        def ensure(wait_s: float) -> bool:
            return bool(fn(
                mandatory, exclude_job_id=str(job_id),
                timeout_s=max(float(wait_s), 0.001), reason=reason,
                soft_target=soft_target, evict_budget_ms=evict_budget_ms,
                min_evict_batch=min_evict_batch))

        staged_reclaim = bool(
            not preserve_reserve and reclaim_shadow_pins
            and getattr(self, "_shadow_tiering_experiment", False))
        if staged_reclaim and evict_budget_ms is None:
            evict_budget_ms = self._shadow_formal_evict_budget_ms
        if staged_reclaim and min_evict_batch is None:
            min_evict_batch = int(getattr(
                self, "_shadow_promote_chunk_blocks", 32))
        if not staged_reclaim:
            if not preserve_reserve and reclaim_shadow_pins:
                try:
                    free_now = int(
                        self._lru_store._allocator.count_free_accurate())
                except Exception:
                    free_now = 0
                if free_now < mandatory:
                    self._reclaim_shadow_cpu_pins(
                        mandatory - free_now,
                        exclude_job_id=(
                            job_id if reason == "ssd_promote" else None))
            return ensure(timeout_s)

        # Experimental tiering protects imminent exact HASH work. First make
        # the normal LRU scan past pinned entries and evict colder, unpinned KV.
        # Only if that cannot satisfy a formal landing do we revoke lower-
        # confidence MANIFEST leases, then exact HASH as the final liveness
        # fallback. The scheduler and formal allocation path remain unchanged.
        if ensure(timeout_s):
            self._shadow_intent_note("formal_lru_first_ok")
            return True

        try:
            free_now = int(self._lru_store._allocator.count_free_accurate())
        except Exception:
            free_now = 0
        deficit = max(mandatory - free_now, 0)
        if deficit > 0:
            self._reclaim_shadow_cpu_pins(
                deficit,
                exclude_job_id=(job_id if reason == "ssd_promote" else None),
                allowed_sources={"MANIFEST"}, reason=reason)
        grace_s = self._shadow_formal_lru_grace_s
        if ensure(grace_s):
            self._shadow_intent_note("formal_manifest_reclaim_ok")
            return True

        try:
            free_now = int(self._lru_store._allocator.count_free_accurate())
        except Exception:
            free_now = 0
        deficit = max(mandatory - free_now, 0)
        if deficit > 0:
            reclaimed = self._reclaim_shadow_cpu_pins(
                deficit,
                exclude_job_id=(job_id if reason == "ssd_promote" else None),
                allowed_sources={"HASH"}, reason=reason)
            if reclaimed:
                self._shadow_intent_note(
                    "formal_hash_emergency_reclaim_blocks", reclaimed)
        ok = ensure(grace_s)
        self._shadow_intent_note(
            "formal_hash_emergency_ok" if ok
            else "formal_capacity_timeout")
        return ok

    def _prepare_shadow_exact_capacity(
            self, job_id: str, ranges: list,
            predicted_need_ts: float) -> bool:
        """Proactively evict cold, unpinned CPU KV for an exact N+1 hint.

        This runs on the SSD worker without the landing lock. Formal stores and
        promotes therefore retain priority. The later promote re-probes all
        hashes and remains authoritative if another writer consumes the space.
        """
        store = getattr(self, "_lru_store", None)
        if store is None:
            return False
        hashes = [int(record[2]) for _start, records in ranges
                  for record in records]
        if not hashes:
            return True
        try:
            missing = int(store.count_missing_hashes(hashes))
        except Exception:
            missing = len(hashes)
        if missing <= 0:
            self._shadow_intent_note("hash_prepare_already_cpu")
            return True

        now = time.time()
        remaining_s = (float(predicted_need_ts) - now
                       if predicted_need_ts > 0 else
                       self._shadow_exact_prepare_timeout_s)
        timeout_s = min(self._shadow_exact_prepare_timeout_s,
                        max(remaining_s, 0.0))
        if timeout_s <= 0:
            self._shadow_intent_note("hash_prepare_late")
            return False
        started = time.perf_counter()
        ok = self._ensure_cpu_landing_space(
            missing, str(job_id), "shadow_exact_prepare",
            timeout_s=timeout_s, preserve_reserve=False,
            reclaim_shadow_pins=False,
            evict_budget_ms=self._shadow_exact_evict_budget_ms,
            min_evict_batch=int(getattr(
                self, "_shadow_promote_chunk_blocks", 32)))
        self._shadow_intent_note("hash_prepare_blocks", missing)
        self._shadow_intent_note(
            "hash_prepare_ok" if ok else "hash_prepare_timeout")
        self._shadow_intent_note(
            "hash_prepare_ms", int((time.perf_counter() - started) * 1000.0))
        return ok

    def _shadow_exact_work_waiting(self) -> bool:
        with self._shadow_promote_lock:
            return self._shadow_exact_pending_tasks > 0

    def ssd_promote_capacity_snapshot(
            self, records: list) -> tuple[int, int, int] | None:
        """Return ``(missing, free, reserve)`` for a prospective landing."""
        if self._lru_store is None:
            return None
        try:
            hashes = [int(record[2]) for record in records]
            missing = int(self._lru_store.count_missing_hashes(hashes))
            free = int(self._lru_store._allocator.count_free_accurate())
        except Exception:
            return None
        return missing, free, self._landing_reserve_slots()

    def ssd_promote_capacity_available(self, records: list,
                                       preserve_reserve: bool = True) -> bool:
        """Return whether an SSD segment can land without waiting.

        This is a conservative admission check. Prediction should only expose
        an SSD prefix as an external hit when the worker can materialize it in
        CPU immediately; otherwise prefill recomputes the suffix. A later
        scheduler step may observe it as a CPU hit after background promotion.
        """
        snapshot = self.ssd_promote_capacity_snapshot(records)
        if snapshot is None:
            return False
        missing, free, reserve = snapshot
        required = missing
        if preserve_reserve:
            required += reserve
        return free >= required

    def _lookup_lru(self, job_id: str,
                    cur_token_ids: list):
        """LRU 版 lookup: 调 LruArenaStore.lookup (content_addr 下它内部走哈希表
        lookup_resolve, 不读 manifest token_ids)."""
        return self._lru_store.lookup(str(job_id), cur_token_ids)

    def _load_request_arena_lru(self, job_id: str,
                                 dst_block_ids: list,
                                 src_block_offset: int,
                                 slot_gen: list = None) -> bool:
        """LRU 版 load_request: 用 LruArenaStore.load_request 拿 LoadHandle,
        然后 gather + H2D + per-layer scatter.

        slot_gen: ★ 跨 job 显式 (slot,gen) 列表 (lookup_resolve 解析的). 提供时
        走 load_pin_explicit (不查自己的 .slot); 否则 own-job 查 .slot.

        返回: True 成功, False miss/race
        """
        import torch
        if (self._is_npu and self._lru_store is not None
                and self._npu_transfer_effective_mode
                == "staging_per_layer"):
            item = (job_id, list(dst_block_ids), int(src_block_offset),
                    slot_gen)
            results = self._load_batch_arena_lru_staging_per_layer([item])
            return bool(results and results[0])
        if slot_gen:
            handle = self._lru_store.load_pin_explicit(
                list(slot_gen), list(dst_block_ids))
        else:
            handle = self._lru_store.load_request(
                str(job_id), list(dst_block_ids), int(src_block_offset))
        if handle is None:
            return False
        try:
            if not handle.slot_ids:
                return True
            # Gather: arena_view[slot_ids] -> CPU tensor [n, nL, 2, *rest]
            slot_ids_t = torch.tensor(handle.slot_ids, dtype=torch.long)
            src_cpu = self._arena_view[slot_ids_t]  # CPU shm fancy index
            # H2D
            src_gpu = src_cpu.to(self._device, non_blocking=True)
            # 目标 paged 索引
            dst_t = torch.tensor(handle.dst_block_ids,
                                  dtype=torch.long, device=self._device)
            layer_names = list(self._kv_caches.keys())
            if self._fused_fn is not None:
                try:
                    if self._fused_uses_layers:
                        self._fused_fn(src_gpu.contiguous(), dst_t,
                                       self._fused_layers, len(handle.slot_ids),
                                       self._arena_nL, self._arena_dim,
                                       self._fused_NBLK, self._fused_P)
                    else:
                        self._fused_fn(src_gpu.contiguous(), dst_t,
                                       self._layer_ptrs, len(handle.slot_ids),
                                       self._arena_nL, self._arena_dim,
                                       self._fused_NBLK, self._fused_P)
                    self._log_npu_transfer_active("load")
                except Exception as e:
                    if self._is_npu:
                        self._npu_fallback_to_torch("staging_scatter", e)
                    else:
                        logger.warning(
                            "round-kv LRU fused scatter failed backend=%s "
                            "job=%s blocks=%d: %s; fallback=torch",
                            self._fused_backend, str(job_id)[:32],
                            len(handle.slot_ids), e)
                        self._fused_fn = None
            if self._fused_fn is None:
                # Final torch fallback: per-layer indexed assignment.
                for li, ln in enumerate(layer_names):
                    kv = self._kv_caches[ln]
                    layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                    srcl = src_gpu[:, li]            # [n, 2, *rest]
                    if self._arena_dim == 1:         # FA
                        layer[:, dst_t, ...] = srcl.permute(
                            1, 0, *range(2, srcl.dim()))
                    else:                            # MLA
                        layer[dst_t, ...] = srcl
                self._log_npu_transfer_active("load")
            # post-load gen 校验 (金丝雀, 理论恒 True; 见 __init__ 注释).
            # 这条单请求 fallback 路径已 return False 让请求走 miss/重算 (安全),
            # 同时 error+计数 报警: 真失败 = pin/evict 不变量被破坏.
            if not handle.post_load_validate():
                self._lru_postload_fail_count += 1
                logger.error(
                    "round-kv LRU post-load gen MISMATCH (canary, total=%d): "
                    "pin/evict invariant BROKEN job=%s — returning miss "
                    "(recompute). Investigate evict bypassing can_evict.",
                    self._lru_postload_fail_count, str(job_id)[:32])
                return False
            return True
        finally:
            handle.release()

    def _setup_arena_direct(self) -> None:
        """准备直读 kernel: 拿 licht_scatter_from_arena callable + 预算 layer_ptrs
        (每层 paged tensor 的 data_ptr) + P/NBLK. 任一前提不满足 (dtype 非 2 字节 /
        P%8!=0 / kernel 未编译) 则 _arena_direct_fn=None, load 走 fallback."""
        import torch
        try:
            from vllm.v1.core.sched.licht_v3.fused_scatter import (
                get_arena_scatter)
            fn = get_arena_scatter(self._device_type)
            if fn is None:
                self._arena_direct_fn = None
                return
            layer_names = list(self._kv_caches.keys())
            layers = [(self._kv_caches[ln][0]
                       if isinstance(self._kv_caches[ln], (list, tuple))
                       else self._kv_caches[ln]) for ln in layer_names]
            P = 1
            for x in self._arena_rest:
                P *= int(x)
            if layers[0].element_size() != 2 or P % 8 != 0:
                logger.warning(
                    "round-kv DIRECT: unsupported (elem=%dB P=%d); LRU load "
                    "falls back to per-request path",
                    layers[0].element_size(), P)
                self._arena_direct_fn = None
                return
            # NBLK = 每层 paged tensor 的 block 维大小
            self._arena_direct_NBLK = int(
                layers[0].shape[1 if self._arena_dim == 1 else 0])
            self._arena_direct_P = int(P)
            self._arena_direct_layer_ptrs = torch.tensor(
                [int(l.data_ptr()) for l in layers], dtype=torch.int64,
                device=self._device)
            self._arena_direct_layers = layers   # keep refs alive
            self._arena_direct_layer_names = layer_names  # 有序, 与 layers 对齐
            self._arena_direct_fn = fn
            # ★ 流水线: per-layer scatter callable (旧 .so 没这符号则 None,
            # 流水回退批量直读). 与 attention 的 wait_for_layer_load 配合逐层重叠.
            try:
                from vllm.v1.core.sched.licht_v3.fused_scatter import (
                    get_arena_scatter_layer)
                self._arena_direct_layer_fn = get_arena_scatter_layer(
                    self._device_type)
            except Exception:
                self._arena_direct_layer_fn = None
            # ★ store-direct: per-layer 直写 callable (GPU paged -> arena).
            try:
                from vllm.v1.core.sched.licht_v3.fused_scatter import (
                    get_arena_gather_layer)
                self._arena_gather_layer_fn = get_arena_gather_layer(
                    self._device_type)
            except Exception:
                self._arena_gather_layer_fn = None
            logger.info(
                "round-kv DIRECT arena scatter ON: nL=%d P=%d NBLK=%d dim=%d "
                "arena_host=0x%x pipeline=%s store_direct=%s",
                len(layers), self._arena_direct_P, self._arena_direct_NBLK,
                self._arena_dim, self._arena_addr,
                self._arena_direct_layer_fn is not None,
                self._arena_gather_layer_fn is not None)
        except Exception as e:  # pragma: no cover
            logger.warning("round-kv DIRECT setup failed: %s; per-request "
                           "fallback", e)
            self._arena_direct_fn = None

    def _store_direct_available(self) -> bool:
        """store-direct 前提: 开关 + content_addr + 直写 kernel + arena registered
        + 直读 layer 元数据已就绪 (复用 load 的 _arena_direct_layers/NBLK/P)."""
        return bool(
            self._store_direct
            and (self._is_cuda or self._is_npu)
            and (not self._is_npu
                 or self._npu_transfer_effective_mode == "dma")
            and self._lru_store is not None
            and getattr(self._lru_store, "content_addr", False)
            and self._arena_gather_layer_fn is not None
            and self._arena_registered
            and self._arena_direct_layers)

    def _gpu_write_miss(self, miss_slots: list, miss_paged: list,
                        ev, stream) -> None:
        """GPU 直写: 把 MISS 块从 paged KV 经 PCIe 直写进 arena slot (全 nL 层).
        wait_event(ev) 等本步 forward 把 KV 算完; 写完 sync, 保证 CS2 publish gen
        前 arena 数据已落地 (reader 看到 gen 即数据就绪, 维持 gen/pin 不变量)."""
        import torch
        if not miss_slots:
            return
        dst_slots = torch.tensor(miss_slots, dtype=torch.int64,
                                 device=self._device)
        src_idx = torch.tensor(miss_paged, dtype=torch.int64,
                               device=self._device)
        nb = len(miss_slots)
        sctx = self._stream_context(stream)
        with sctx:
            if stream is not None and ev is not None:
                stream.wait_event(ev)
            for i in range(self._arena_nL):
                layer_ptr = int(self._arena_direct_layers[i].data_ptr())
                self._arena_gather_layer_fn(
                    self._arena_kernel_addr(), dst_slots, src_idx, layer_ptr,
                    nb, self._arena_nL, i, self._arena_dim,
                    self._arena_direct_NBLK, self._arena_direct_P)
        # 必须同步: CS2 publish gen 前 arena 数据要已写完 (否则 reader pin 到半写)
        if stream is not None:
            stream.synchronize()
        else:
            self._synchronize_device()
        self._log_npu_transfer_active("store")

    def _store_direct_arena_lru(self, job_id, start, end, inc_block_ids,
                                token_ids, ev, stream) -> bool:
        """store-direct: 不 gather, 不 CPU memcpy. CS1 定 MISS slot → GPU 直写
        (paged->arena) → CS2 publish. dedup 记账复用 write_inc (gpu_write_fn 钩子)."""
        def _gpu_write(miss_slots, miss_pos):
            miss_paged = [int(inc_block_ids[p]) for p in miss_pos]
            self._gpu_write_miss(miss_slots, miss_paged, ev, stream)
        self._acquire_landing_op(speculative=False)
        try:
            self._ensure_cpu_landing_space(
                int(end) - int(start), str(job_id), "store_direct")
            return bool(self._lru_store.write_inc(
                job_id=str(job_id),
                start_block=int(start),
                end_block=int(end),
                token_ids=list(token_ids) if token_ids is not None else [],
                source_obj=None,
                gpu_write_fn=_gpu_write))
        finally:
            self._landing_op_lock.release()

    def _store_staged_direct_available(self) -> bool:
        """Whether Phase2 can stream staged D2H into final arena slots."""
        return bool(
            self._is_npu
            and self._npu_transfer_effective_mode == "staging_per_layer"
            and self._lru_store is not None
            and getattr(self._lru_store, "content_addr", False)
            and self._fused_gather_fn is not None
            and self._fused_layers
            and self._arena_view is not None)

    def _gather_npu_to_arena_slots(self, dst_slots, src_blocks, ev,
                                   stream) -> None:
        """Block-major ping-pong paged KV -> final LRU arena slots.

        Slots are allocated but unpublished while this runs.  Consequently a
        decode reader cannot observe partially populated KV, and the caller
        may publish only after every layer/chunk has completed.
        """
        import torch

        nb = len(dst_slots)
        if nb == 0:
            return
        rest = tuple(self._arena_rest)
        per_buffer_bytes = min(
            max(self._stage_cap_bytes // 2, self._slot_bytes),
            256 * 1024 * 1024)
        stage_blocks = min(
            nb, max(per_buffer_bytes // self._slot_bytes, 1))
        if stream is not None and ev is not None:
            stream.wait_event(ev)

        src_idx = torch.tensor(src_blocks, dtype=torch.int64,
                               device=self._device)
        cache_key = (self._arena_nL, tuple(rest), self._arena_dtype,
                     str(self._device))
        cache = self._npu_store_stage_cache
        if (cache is None or cache[0] != cache_key
                or cache[1] < stage_blocks):
            staging = [torch.empty(
                (stage_blocks, self._arena_nL, 2) + rest,
                dtype=self._arena_dtype,
                device=self._device) for _ in range(2)]
            pinned = [torch.empty(
                (stage_blocks, self._arena_nL, 2) + rest,
                dtype=self._arena_dtype,
                device="cpu", pin_memory=True) for _ in range(2)]
            self._npu_store_stage_cache = (
                cache_key, stage_blocks, staging, pinned)
        else:
            staging, pinned = cache[2], cache[3]
        events = [None, None]
        pending = [None, None]
        started = time.perf_counter()
        host_copy_ms = 0.0
        copy_pool = self._ensure_load_pool()
        arena_base = int(self._arena_view.data_ptr())
        slot_bytes = int(self._slot_bytes)

        def drain(slot: int) -> None:
            nonlocal host_copy_ms
            task = pending[slot]
            if task is None:
                return
            event = events[slot]
            if event is not None:
                event.synchronize()
            else:
                self._synchronize_device()
            start, end = task
            take = end - start
            copy_started = time.perf_counter()
            src_base = int(pinned[slot].data_ptr())

            self._parallel_copy_arena_slots(
                copy_pool, arena_base, src_base,
                dst_slots[start:end], slot_bytes, arena_is_dst=True)
            host_copy_ms += (time.perf_counter() - copy_started) * 1000.0
            pending[slot] = None
            events[slot] = None

        with self._stream_context(stream):
            for task_idx, start in enumerate(range(0, nb, stage_blocks)):
                end = min(start + stage_blocks, nb)
                take = end - start
                slot = task_idx & 1
                drain(slot)
                stage = staging[slot][:take]
                self._fused_gather_fn(
                    stage, src_idx[start:end], self._fused_layers,
                    take, self._arena_nL, self._arena_dim,
                    self._fused_NBLK, self._fused_P)
                pinned[slot][:take].copy_(stage, non_blocking=True)
                events[slot] = self._record_event(stream)
                pending[slot] = (start, end)
                if events[slot] is None:
                    drain(slot)
        drain(0)
        drain(1)
        total_ms = (time.perf_counter() - started) * 1000.0
        gib = nb * self._slot_bytes / (1024 ** 3)
        logger.info(
            "round-kv STAGED-DIRECT store: blocks=%d layers=%d bytes=%d "
            "stage_blocks=%d total_ms=%.1f host_copy_ms=%.1f gbps=%.2f",
            nb, self._arena_nL, nb * self._slot_bytes, stage_blocks,
            total_ms, host_copy_ms,
            gib / (total_ms / 1000.0) if total_ms else 0.0)
        self._log_npu_transfer_active("store")

    def _store_staged_direct_arena_lru(self, job_id, start, end,
                                       inc_block_ids, token_ids, ev,
                                       stream) -> bool:
        def _bulk_write(miss_slots, miss_pos, _source_obj):
            miss_paged = [int(inc_block_ids[p]) for p in miss_pos]
            self._gather_npu_to_arena_slots(
                miss_slots, miss_paged, ev, stream)

        # This is background decode->CPU sink work. Under the experiment,
        # prepare its capacity before taking the shared landing lock so the
        # ordinary LRU/background evictor gets time to demote cold KV without
        # making a foreground SSD promote wait behind that preparation.
        if (self._shadow_tiering_experiment
                and self._shadow_store_prepare_timeout_s > 0):
            prepared = self._ensure_cpu_landing_space(
                int(end) - int(start), str(job_id),
                "shadow_store_prepare",
                timeout_s=self._shadow_store_prepare_timeout_s,
                reclaim_shadow_pins=False,
                evict_budget_ms=self._shadow_formal_evict_budget_ms,
                min_evict_batch=int(getattr(
                    self, "_shadow_promote_chunk_blocks", 32)))
            self._shadow_intent_note(
                "store_prepare_ok" if prepared else "store_prepare_timeout")

        self._acquire_landing_op(speculative=False)
        try:
            self._ensure_cpu_landing_space(
                int(end) - int(start), str(job_id), "store_staged_direct")
            return bool(self._lru_store.write_inc(
                job_id=str(job_id),
                start_block=int(start),
                end_block=int(end),
                token_ids=list(token_ids) if token_ids is not None else [],
                source_obj=None,
                bulk_data_writer=_bulk_write))
        finally:
            self._landing_op_lock.release()

    def _load_batch_arena_lru(self, items: list) -> list:
        """LRU 版 batch load.

        DMA mode copies registered CPU arena blocks directly into paged KV.
        Any failure retries this batch through the final torch path.
        """
        if not items:
            return []
        if (self._is_npu
                and self._npu_transfer_effective_mode
                == "staging_per_layer"):
            return self._load_batch_arena_lru_staging_per_layer(items)
        if self._arena_direct_fn is not None:
            direct_results = self._load_batch_arena_lru_direct(items)
            if direct_results is not None:
                return direct_results
            logger.warning(
                "round-kv NPU DIRECT DMA FALLBACK: retrying current batch "
                "with torch copy/index")
        # Final torch path. CUDA/NPU still use a
        # dedicated copy stream when available so the forward stream waits on a
        # single completion event instead of blocking the engine with an eager
        # synchronize after each request.
        lstream = (self._get_load_stream()
                   if self._load_stream_scatter
                   and (self._is_cuda or self._is_npu) else None)
        sctx = self._stream_context(lstream)
        results = []
        with sctx:
            for item in items:
                job_id = item[0]
                dst_block_ids = item[1]
                src_block_offset = item[2]
                slot_gen = item[3] if len(item) > 3 else None
                try:
                    ok = self._load_request_arena_lru(
                        job_id, dst_block_ids, src_block_offset, slot_gen)
                except Exception as e:  # pragma: no cover
                    logger.warning(
                        "round-kv LRU load_request error job=%s: %s",
                        str(job_id)[:32], e)
                    ok = False
                results.append(ok)
        if lstream is not None:
            ev = self._record_event(lstream)
            self._current_stream_wait_event(ev)
        else:
            self._synchronize_device()
        return results

    def _load_batch_arena_lru_staging_per_layer(self, items: list) -> list:
        """Bulk-load all KV through block-major double buffering.

        Decode deliberately does not overlap this loader with model layers:
        both ping-pong slots are drained before returning, so the compiled
        decode graph always sees the complete KV prefix.  Double buffering
        overlaps parallel CPU slot gather with H2D/fused scatter *inside*
        this pre-forward load phase.  Block-major chunks match the arena's
        physical layout and avoid 32 strided layer-major passes.
        """
        import torch

        bh = self._lru_store.load_batch_pin(items)
        results = list(bh.per_item_ok)
        nb = len(bh.slot_ids)
        if nb == 0:
            bh.release()
            return results
        stream = (self._get_load_stream()
                  if self._load_stream_scatter else None)
        try:
            if (self._fused_fn is None or self._fused_layers is None
                    or self._arena_nL <= 0 or self._fused_P <= 0):
                raise RuntimeError("per-layer staged scatter is unavailable")
            dst_idx = torch.tensor(bh.dst_block_ids, dtype=torch.int64,
                                   device=self._device)
            rest = tuple(self._arena_rest)
            # Keep both host and device ping-pong allocations bounded.  Each
            # buffer contains complete slots (all layers), capped at 256 MiB;
            # the two buffers together also respect STAGE_MB.
            per_buffer_bytes = min(
                max(self._stage_cap_bytes // 2, self._slot_bytes),
                256 * 1024 * 1024)
            stage_blocks = min(
                nb, max(per_buffer_bytes // self._slot_bytes, 1))
            cache_key = (self._arena_nL, tuple(rest), self._arena_dtype,
                         str(self._device))
            cache = self._npu_load_stage_cache
            if (cache is None or cache[0] != cache_key
                    or cache[1] < stage_blocks):
                staging = [torch.empty(
                    (stage_blocks, self._arena_nL, 2) + rest,
                    dtype=self._arena_dtype,
                    device=self._device) for _ in range(2)]
                pinned_stage = [torch.empty(
                    (stage_blocks, self._arena_nL, 2) + rest,
                    dtype=self._arena_dtype,
                    device="cpu", pin_memory=True) for _ in range(2)]
                self._npu_load_stage_cache = (
                    cache_key, stage_blocks, staging, pinned_stage)
            else:
                staging, pinned_stage = cache[2], cache[3]
            # The shared mmap itself is pageable.  Two bounded pinned buffers
            # turn H2D into a real asynchronous copy without registering the
            # complete, long-lived CPU arena.
            events = [None, None]
            pending = [False, False]
            host_gather_ms = 0.0
            device_wait_ms = 0.0
            started = time.perf_counter()
            copy_pool = self._ensure_load_pool()
            arena_base = int(self._arena_view.data_ptr())
            slot_bytes = int(self._slot_bytes)

            def drain(slot: int) -> None:
                nonlocal device_wait_ms
                if not pending[slot]:
                    return
                wait_started = time.perf_counter()
                event = events[slot]
                if event is not None:
                    event.synchronize()
                else:
                    self._synchronize_device()
                device_wait_ms += (time.perf_counter() - wait_started) * 1000.0
                pending[slot] = False
                events[slot] = None

            ctx = self._stream_context(stream)
            with ctx:
                for task_idx, start in enumerate(
                        range(0, nb, stage_blocks)):
                    end = min(start + stage_blocks, nb)
                    take = end - start
                    slot = task_idx & 1
                    drain(slot)
                    gather_started = time.perf_counter()
                    dst_base = int(pinned_stage[slot].data_ptr())

                    self._parallel_copy_arena_slots(
                        copy_pool, arena_base, dst_base,
                        bh.slot_ids[start:end], slot_bytes,
                        arena_is_dst=False)
                    host_gather_ms += (
                        time.perf_counter() - gather_started) * 1000.0
                    stage = staging[slot][:take]
                    stage.copy_(pinned_stage[slot][:take],
                                non_blocking=True)
                    self._fused_fn(
                        stage, dst_idx[start:end], self._fused_layers,
                        take, self._arena_nL, self._arena_dim,
                        self._fused_NBLK, self._fused_P)
                    events[slot] = self._record_event(stream)
                    pending[slot] = True
                    if events[slot] is None:
                        drain(slot)
            # Full-load fence: required before decode enters its compiled
            # graph.  This is not a per-layer forward pipeline.
            drain(0)
            drain(1)
            if not bh.post_load_validate():
                self._lru_postload_fail_count += 1
                logger.error(
                    "round-kv STAGING-BLOCK-MAJOR post-load gen MISMATCH "
                    "(canary,total=%d)", self._lru_postload_fail_count)
                results = [False] * len(items)
            else:
                self._log_npu_transfer_active("load")
            logger.info(
                "round-kv STAGING-BLOCK-MAJOR load: reqs=%d blocks=%d "
                "layers=%d stage_blocks=%d pingpong=true total_ms=%.1f "
                "host_gather_ms=%.1f device_wait_ms=%.1f gbps=%.2f",
                len(items), nb, self._arena_nL, stage_blocks,
                (time.perf_counter() - started) * 1000.0, host_gather_ms,
                device_wait_ms,
                (nb * self._slot_bytes / (1024 ** 3)) /
                max(time.perf_counter() - started, 1e-9))
            return results
        except Exception as e:
            self._npu_fallback_to_torch("staging_per_layer_scatter", e)
        finally:
            bh.release()

        # Retry this batch only through the final torch path.  The fallback
        # changed effective_mode, so recursion cannot return here.
        return self._load_batch_arena_lru(items)

    def _load_batch_arena_lru_direct(self, items: list) -> list:
        """DMA path: resolve/pin a wave and submit registered-host ACL copies
        directly into paged KV, then validate generations and unpin. This path
        uses neither an NPU staging tensor nor an Ascend C scatter kernel."""
        import torch
        n_items = len(items)
        # 上一波的 GPU 计时 (event 此时已完成, 不 sync 不阻塞)
        if self._lru_pipe_ev is not None:
            try:
                _e0, _e1, _gb = self._lru_pipe_ev
                _gpu = _e0.elapsed_time(_e1)
                logger.info(
                    "round-kv LRU DIRECT gpu(prev): %.2fGB scatter_ms=%.1f "
                    "(%.1f GB/s, async)", _gb, _gpu,
                    (_gb / (_gpu / 1e3)) if _gpu else 0.0)
            except Exception:  # pragma: no cover
                pass
            self._lru_pipe_ev = None

        _t0 = time.time()
        # 1) 一次性 resolve + pin 整波
        bh = self._lru_store.load_batch_pin(items)
        results = list(bh.per_item_ok)
        nblk = len(bh.slot_ids)
        if nblk == 0:
            bh.release()
            return results
        gb = nblk * self._slot_bytes / 1e9
        try:
            # 2) 索引 H2D (一次, 小)
            src_slots = torch.tensor(bh.slot_ids, dtype=torch.int64,
                                     device=self._device)
            dst_idx = torch.tensor(bh.dst_block_ids, dtype=torch.int64,
                                   device=self._device)
            # 3) 一次 kernel launch, 在 copy stream 上 (与 forward 尾巴并发)
            lstream = (self._get_load_stream()
                       if self._load_stream_scatter else None)
            sctx = self._stream_context(lstream)
            e0 = e1 = None
            with sctx:
                if lstream is not None:
                    e0 = self._record_event(lstream, enable_timing=True)
                self._arena_direct_fn(
                    self._arena_kernel_addr(), src_slots, dst_idx,
                    self._arena_direct_layer_ptrs,
                    nblk, self._arena_nL, self._arena_dim,
                    self._arena_direct_NBLK, self._arena_direct_P)
                if lstream is not None:
                    e1 = self._record_event(lstream, enable_timing=True)
            if lstream is not None:
                # forward (default stream) 等 copy stream 的 scatter 完成
                ev = self._record_event(lstream)
                self._current_stream_wait_event(ev)
                if e0 is not None and e1 is not None:
                    self._lru_pipe_ev = (e0, e1, gb)
            else:
                # 无独立 copy stream: 在当前 stream 上, 需要 sync 保证 KV 就位
                self._synchronize_device()
            self._arena_direct_calls += 1
            if self._is_npu and ("dma", "load") not in (
                    self._npu_transfer_active_logged):
                if lstream is not None:
                    lstream.synchronize()
                else:
                    self._synchronize_device()

            # 4) post-load gen 校验 (金丝雀). 理论上恒 True (pin+gen 机制保证,
            #    见 __init__ 注释). 若失败说明 pin/evict 不变量被破坏 = 严重 bug,
            #    error 级报警 + 计数, 而非静默. 当前不触发 fallback 重算 (因为
            #    此分支理论不可达; 真触发了要先查为什么 pin 没挡住 evict).
            if not bh.post_load_validate():
                self._lru_postload_fail_count += 1
                logger.error(
                    "round-kv LRU DIRECT post-load gen MISMATCH "
                    "(canary, total=%d): pin/evict invariant BROKEN — a "
                    "pinned slot's gen changed during load. This should be "
                    "impossible; investigate evict bypassing can_evict. "
                    "reqs=%d blocks=%d",
                    self._lru_postload_fail_count, n_items, nblk)
            else:
                self._log_npu_transfer_active("load")
        except Exception as e:  # pragma: no cover
            self._npu_fallback_to_torch("dma_scatter", e)
            results = None
        finally:
            bh.release()

        if results is not None:
            logger.info(
                "round-kv LOAD lru-direct: backend=%s reqs=%d blocks=%d "
                "fail=%d GB=%.2f engine_block_ms=%.0f no_staging=true",
                self._device_type, n_items, nblk,
                sum(1 for r in results if not r), gb,
                (time.time() - _t0) * 1000.0)
        return results

    def _delete_lru(self, job_id: str) -> None:
        self._lru_store.delete_job(str(job_id))

    def _mark_finished_lru(self, job_id: str) -> None:
        self._lru_store.mark_finished_job(str(job_id))

    # ==================================================================

    def _setup_fused(self) -> None:
        """Wire staged scatter/gather; failure goes directly to torch."""
        import torch
        try:
            from vllm.v1.core.sched.licht_v3.fused_scatter import get_scatter
            fn = get_scatter(self._device_type)
            if fn is None:
                if self._is_npu:
                    self._npu_fallback_to_torch(
                        "staging_setup", "scatter symbol unavailable")
                else:
                    self._fused = False
                return
            layer_names = list(self._kv_caches.keys())
            layers = [(self._kv_caches[ln][0]
                       if isinstance(self._kv_caches[ln], (list, tuple))
                       else self._kv_caches[ln]) for ln in layer_names]
            P = 1
            for x in self._arena_rest:
                P *= x
            if layers[0].element_size() != 2 or P % 8 != 0:
                error = "unsupported elem=%dB P=%d" % (
                    layers[0].element_size(), P)
                if self._is_npu:
                    self._npu_fallback_to_torch("staging_setup", error)
                else:
                    logger.warning("round-kv FUSED: %s; fallback=torch", error)
                    self._fused = False
                return
            self._fused_NBLK = int(
                layers[0].shape[1 if self._arena_dim == 1 else 0])
            self._fused_P = int(P)
            self._fused_backend = self._device_type
            self._fused_uses_layers = self._is_npu
            if self._fused_uses_layers:
                self._layer_ptrs = None
            else:
                self._layer_ptrs = torch.tensor(
                    [int(l.data_ptr()) for l in layers], dtype=torch.int64,
                    device=self._device)
            self._fused_layers = layers          # keep alive
            self._fused_fn = fn
            self._fused_gather_fn = None
            if self._is_npu:
                try:
                    from vllm.v1.core.sched.licht_v3.fused_scatter import (
                        get_gather)
                    self._fused_gather_fn = get_gather(self._device_type)
                    if self._fused_gather_fn is None:
                        raise RuntimeError("gather symbol unavailable")
                except Exception as e:
                    self._npu_fallback_to_torch("staging_setup", e)
                    return
            logger.info(
                "round-kv FUSED scatter ON: backend=%s nL=%d P=%d NBLK=%d "
                "dim=%d call=%s gather=%s", self._fused_backend, len(layers),
                self._fused_P, self._fused_NBLK, self._arena_dim,
                "layer-list" if self._fused_uses_layers else "layer-ptrs",
                self._fused_gather_fn is not None)
        except Exception as e:  # pragma: no cover
            if self._is_npu:
                self._npu_fallback_to_torch("staging_setup", e)
            else:
                logger.warning("round-kv FUSED setup failed: %s; "
                               "fallback=torch", e)
                self._fused = False
                self._fused_fn = None
                self._fused_gather_fn = None

    def _arena_alloc(self, n: int):
        """Allocate n CONTIGUOUS slots from the ring; return the absolute
        bump_base, or None if n > num_slots.  If the run would wrap the ring
        end, skip the tail so every increment stays contiguous (load = one
        bulk H2D).

        Phase A: bump skips over PROTECTED slots (active job's head
        increment).  Worst-case the whole ring is protected -> we fall
        back to forcing an overwrite (warning) so the engine never
        deadlocks on a full arena."""
        if n <= 0 or n > self._num_slots:
            return None
        with self._arena_lock:
            base = int(self._hdr[0])
            # Safety budget: at most 2 ring traversals.  Bumping +1 per
            # protected slot in pathological cases would still terminate,
            # but we cap it to make the loop's worst-case bounded and
            # easy to reason about.
            budget = 2 * self._num_slots
            while budget > 0:
                off = base % self._num_slots
                # Stay contiguous: never cross the ring boundary.
                if off + n > self._num_slots:
                    skip = self._num_slots - off
                    base += skip
                    budget -= skip
                    continue
                # Scan [off, off+n) for the first protected slot.
                bad = -1
                for k in range(n):
                    if self._is_protected(off + k):
                        bad = k
                        break
                if bad < 0:
                    # Whole run is overwritable.
                    self._hdr[0] = base + n
                    return base
                # Skip past the protected slot and retry.
                base += bad + 1
                budget -= bad + 1
            # Pathological case: arena is fully covered by protected
            # head-increments.  Force an overwrite at the original
            # bump position and log a warning so the operator sees it.
            logger.warning(
                "round-kv ARENA fully protected (num_slots=%d, "
                "active_head_inc=%d) — forcing overwrite of HEAD "
                "increment.  Increase ROUND_KV_ARENA_GB.",
                self._num_slots, len(self._slot_to_inc))
            base = int(self._hdr[0])
            off = base % self._num_slots
            if off + n > self._num_slots:
                base += (self._num_slots - off)
            self._hdr[0] = base + n
            return base

    def _slot_index_path(self, job_id: str, start: int, end: int) -> str:
        return os.path.join(self._job_dir(job_id),
                            f"inc_{start:09d}_{end:09d}.slot")

    def _write_slot_index(self, job_id, start, end, bump_base) -> None:
        import numpy as np
        os.makedirs(self._job_dir(job_id), exist_ok=True)
        final = self._slot_index_path(job_id, start, end)
        fd, tmp = tempfile.mkstemp(dir=self._job_dir(job_id),
                                   prefix=".slot_", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(np.array([int(bump_base)], dtype=np.int64).tobytes())
            os.replace(tmp, final)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _read_slot_index(self, path: str):
        import numpy as np
        try:
            with open(path, "rb") as f:
                b = f.read(8)
            if len(b) < 8:
                return None
            return int(np.frombuffer(b, dtype=np.int64)[0])
        except OSError:
            return None

    def _read_slot_index_cached(self, path: str):
        """Cached read of an inc_*.slot file.  The file is written once and
        never modified (each block range has a unique name), so caching the
        bump_base by path is always safe and kills the per-load read cost."""
        v = self._slot_cache.get(path)
        if v is not None:
            return v
        v = self._read_slot_index(path)
        if v is not None:
            self._slot_cache[path] = v
        return v

    # ------------------------------------------------------------------
    # HBM headroom probe (LICHT_HBM_PROBE=1) — diagnostic
    # ------------------------------------------------------------------
    def _maybe_start_hbm_probe(self) -> None:
        """Background dual-probe to measure, concurrently with the REAL
        forward, (A) pure-H2D bandwidth (copy engine only) and (B) H2D+scatter
        bandwidth (adds an SM kernel like the real load).  A<idle => DMA is
        starved; B<A => the SM scatter is starved by the forward.  Samples
        every ~30ms and logs p50/p10 each second (p10 catches the burst-time
        contention that 1s dmon averages away).  Off by default."""
        if (os.environ.get("LICHT_HBM_PROBE", "0") != "1"
                or not self._is_cuda
                or getattr(self, "_hbm_probe_started", False)):
            return
        self._hbm_probe_started = True
        t = threading.Thread(target=self._hbm_probe_loop, daemon=True,
                             name="HBMProbe")
        t.start()

    def _hbm_probe_loop(self) -> None:
        try:
            import torch
            torch.cuda.set_device(self._device)
            stream = torch.cuda.Stream()
        except Exception as e:  # pragma: no cover
            logger.warning("HBM probe init failed: %s", e)
            return
        interval = float(os.environ.get("LICHT_HBM_PROBE_INTERVAL", "0.03"))
        H, Dh, BS = 8, 128, 16
        nblk = 1024                         # ~134MB transfer per probe
        shp = (2, nblk, BS, H, Dh)
        try:
            pin = torch.empty(2 * nblk * BS * H * Dh, dtype=torch.float16,
                              pin_memory=True)
            gpu = torch.empty_like(pin, device=self._device)
            dst = torch.empty((2, nblk * 3, BS, H, Dh), dtype=torch.float16,
                              device=self._device)
            idx = torch.randperm(nblk * 3, device=self._device)[:nblk]
        except Exception as e:  # pragma: no cover
            logger.warning("HBM probe alloc failed: %s", e)
            return
        gb = (pin.numel() * 2) / 1e9
        a_bw, b_bw = [], []
        last = time.time()
        while not self._stop.is_set():
            try:
                # A: pure H2D (copy engine)
                ea0 = torch.cuda.Event(enable_timing=True)
                ea1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(stream):
                    ea0.record()
                    gpu.copy_(pin, non_blocking=True)
                    ea1.record()
                ea1.synchronize()
                a_bw.append(gb / (ea0.elapsed_time(ea1) / 1e3))
                # B: H2D + indexed scatter (adds an SM kernel)
                eb0 = torch.cuda.Event(enable_timing=True)
                eb1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(stream):
                    eb0.record()
                    gpu.copy_(pin, non_blocking=True)
                    dst[:, idx, ...] = gpu.view(shp)
                    eb1.record()
                eb1.synchronize()
                b_bw.append(gb / (eb0.elapsed_time(eb1) / 1e3))
            except Exception:  # pragma: no cover
                pass
            if time.time() - last >= 1.0 and a_bw:
                a = sorted(a_bw)
                b = sorted(b_bw) if b_bw else [0.0]
                p = lambda v, q: v[min(len(v) - 1, int(len(v) * q))]
                logger.info(
                    "round-kv HBM-PROBE: samples=%d | H2D(DMA) p50=%.1f "
                    "p10=%.1f GB/s | H2D+scatter p50=%.1f p10=%.1f GB/s",
                    len(a_bw), p(a, .5), p(a, .1), p(b, .5), p(b, .1))
                a_bw, b_bw, last = [], [], time.time()
            time.sleep(interval)

    @property
    def ready(self) -> bool:
        return bool(self._kv_caches)

    @property
    def pipeline_enabled(self) -> bool:
        return self._pipeline

    def _ensure_pool(self) -> None:
        if self._started:
            return
        self._started = True
        for i in range(max(self._num_writers, 1)):
            t = threading.Thread(target=self._store_loop, args=(i,),
                                 daemon=True, name=f"RoundKVStore-{i}")
            t.start()
            self._threads.append(t)

    def _job_lock(self, job_id: str):
        with self._job_locks_guard:
            return self._job_locks[job_id]

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    def _job_dir(self, job_id: str) -> str:
        return os.path.join(self.storage_path, _safe_job(job_id))

    def _manifest_path(self, job_id: str) -> str:
        return os.path.join(self._job_dir(job_id), _MANIFEST)

    def _inc_path(self, job_id: str, start: int, end: int) -> str:
        return os.path.join(self._job_dir(job_id),
                            f"inc_{start:09d}_{end:09d}.safetensors")

    def _inc_path_raw(self, job_id: str, start: int, end: int) -> str:
        return os.path.join(self._job_dir(job_id),
                            f"inc_{start:09d}_{end:09d}.bin")

    # ------------------------------------------------------------------
    # Block gather / scatter (mirror of P2pNcclConnector layouts)
    # ------------------------------------------------------------------

    @staticmethod
    def _gather_blocks(layer, block_ids):
        if layer.shape[1] == 2:               # MLA / FlashInfer
            return layer[block_ids, ...].detach().to("cpu")
        if layer.shape[0] == 2:               # FlashAttention
            return layer[:, block_ids, ...].detach().to("cpu")
        return None

    @staticmethod
    def _scatter_blocks(layer, block_ids, data) -> bool:
        src = data.to(layer.device, non_blocking=True)
        if layer.shape[1] == 2:               # MLA / FlashInfer
            layer[block_ids, ...] = src
            return True
        if layer.shape[0] == 2:               # FlashAttention
            layer[:, block_ids, ...] = src
            return True
        return False

    # ------------------------------------------------------------------
    # STORE — engine thread just enqueues (no GPU op, no wait)
    # ------------------------------------------------------------------

    def enqueue_store(self, job_id: str, full_block_ids: list,
                      full_token_ids: list,
                      request_id: Optional[str] = None,
                      sink: bool = False,
                      valid_tokens: Optional[int] = None) -> None:
        """Queue an incremental store for `job_id`.

        Captures a backend event on the engine stream so the background gather
        waits for the finishing forward's writes to be visible, then returns
        immediately. The request's blocks must stay retained (delay-free) until
        `drain_done` reports `request_id` (= gather complete).

        sink=True (ARENA_SINK 路径): GPU 块是这份 KV 的唯一来源, decode 端
        请求已被 park 等"整份齐"。此时写失败不再是"下轮重试"——必须在【写
        成功且 lookup 复核整份可见】后才 `_mark_done` 放块; 失败/复核有洞时
        只要 job 还在途 (.inflight 在 = decode 请求还活着) 就带退避重试,
        在途消失才放弃。活性由客户端请求超时兜底 (请求挂掉 → decode 清
        .inflight → 这里下一次重试看到即放块退出)。"""
        if not self.ready or not full_block_ids:
            self._mark_done(request_id)
            return
        self._ensure_pool()
        ev = None
        if self._is_cuda or self._is_npu:
            ev = self._record_event()  # capture engine/default stream state
            if ev is None and self._is_npu:
                # Some torch-npu builds do not expose a usable Event object.
                # Fall back to a fence rather than letting bg gather race KV.
                if not self._warned_event_fallback:
                    logger.warning(
                        "round-kv STORE backend=npu event unavailable; "
                        "falling back to synchronize-before-enqueue")
                    self._warned_event_fallback = True
                self._synchronize_device()
        try:
            # block=True => high-water back-pressure (rare); never drops.
            # ★ 探针: 引擎线程在这 put 上被背压阻塞多久(假设的卡点)。只在
            # 阻塞 >50ms 时打 → 若 stall 期间出现 blocked=数千ms, 就坐实"引擎
            # 卡在 store 队列背压"。qsize 看队列是不是满(==high_water)。
            _eb_t = time.time()
            _eb_q = self._queue.qsize()
            self._queue.put(
                (job_id, list(full_block_ids), list(full_token_ids),
                 request_id, ev, bool(sink), 0, 0.0, valid_tokens),
                block=True, timeout=None)
            _eb_bl = time.time() - _eb_t
            if _LICHT_PROBE and _eb_bl > 0.05:
                logger.warning(
                    "ENQUEUE-BLOCK job=%s blocked=%.0fms qsize=%d->%d/%d "
                    "(引擎被 store 队列背压卡住)", str(job_id)[:32],
                    _eb_bl * 1000.0, _eb_q, self._queue.qsize(),
                    self._high_water)
        except Exception as e:  # pragma: no cover
            logger.warning("RoundKVStore.enqueue_store failed job=%s: %s",
                           job_id, e)
            self._mark_done(request_id)

    def _store_loop(self, idx: int) -> None:
        stream = None
        if self._is_cuda or self._is_npu:
            self._set_device_for_backend()
            stream = self._new_device_stream()
            if stream is not None:
                logger.info(
                    "round-kv STORE stream enabled backend=%s device=%s "
                    "writer=%d", self._device_type, self._device, idx)
            elif self._is_npu and not self._warned_stream_fallback:
                logger.warning(
                    "round-kv STORE backend=npu stream unavailable; "
                    "falling back to synchronous background gather")
                self._warned_stream_fallback = True
        while not self._stop.is_set():
            try:
                task = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None:
                break
            if len(task) == 8:
                (job_id, block_ids, token_ids, request_id, ev,
                 sink, attempt, not_before) = task
                valid_tokens = None
            else:
                (job_id, block_ids, token_ids, request_id, ev,
                 sink, attempt, not_before, valid_tokens) = task
            # sink 重试任务带 not_before (退避): 还没到点 → 放回队尾, 小睡防
            # "队列只剩这一个任务"时的忙转 (50ms 粒度, 对退避精度无影响)。
            if not_before > time.time():
                try:
                    self._queue.put(task)
                except Exception:  # pragma: no cover
                    self._mark_done(request_id)
                time.sleep(0.05)
                continue
            try:
                # ★ 探针: 后台 store 线程每个任务耗时。只在 >100ms 时打 → 若
                # do_store=数千ms, 坐实"后台 store 被(小 arena 的锁内)淘汰拖住,
                # 排不动队 → 队列填满 → 上面 ENQUEUE-BLOCK"。qsize 看积压。
                _ds_t = time.time()
                self._do_store(job_id, block_ids, token_ids, request_id,
                               ev, stream, sink=sink, attempt=attempt,
                               valid_tokens=valid_tokens)
                _ds_dt = time.time() - _ds_t
                if _LICHT_PROBE and _ds_dt > 0.1:
                    logger.warning(
                        "STORE-SLOW job=%s do_store=%.0fms qsize=%d sink=%s "
                        "attempt=%d (后台 store 慢, 队列堵)", str(job_id)[:32],
                        _ds_dt * 1000.0, self._queue.qsize(), sink, attempt)
            except Exception as e:  # pragma: no cover
                logger.warning("RoundKVStore store failed job=%s: %s",
                               job_id, e)
                self._mark_done(request_id)

    # ------------------------------------------------------------------
    # ★ sink 写的"成功"判据 + 重试 (零丢失: GPU 块保留到复核通过)
    # ------------------------------------------------------------------

    def _sink_verify_short(self, job_id, token_ids,
                           valid_tokens: Optional[int] = None) -> Optional[int]:
        """sink 写完后的复核: 用与 decode admission gate 完全相同的口径
        (lookup 的 matched_blocks vs prompt 完整块数) 查整份是否可见。

        返回 None = 整份齐 (decode 一定能 admit); 否则返回 matched 块数
        (-1 = lookup miss)。写成功但复核有洞 = 写期间/写后被并发淘汰挖了
        前缀 (manifest TOCTOU 残余) → 调用方按失败重试, STALE-LAST 会从
        回退后的 manifest 重补缺段。"""
        if valid_tokens is None:
            valid_tokens = len(token_ids)
        valid_tokens = max(0, min(int(valid_tokens), len(token_ids)))
        need_blk = blocks_for_tokens(valid_tokens, self.block_size)
        if need_blk <= 0:
            return None
        try:
            if self._lru_store is not None:
                res = self.lookup_resolve(str(job_id), list(token_ids),
                                          valid_tokens=valid_tokens)
            else:
                res = self.lookup(str(job_id), list(token_ids))
        except Exception:  # pragma: no cover
            return -1
        if res is not None and res[1] >= need_blk:
            return None
        return res[1] if res is not None else -1

    def _requeue_sink(self, job_id, block_ids, token_ids, request_id, ev,
                      attempt: int, reason: str) -> None:
        """sink 写失败/复核有洞且 job 仍在途 → 带退避重新入队 (不
        `_mark_done`, GPU 块继续保留)。无限重试: 终止条件只有两个 ——
        写成功+复核齐 (成功路), 或 .inflight 消失 (decode 请求挂掉/拉走,
        调用方走 give-up 路放块)。"""
        _now = time.time()
        _ts = getattr(self, "_sink_retry_log_ts", None)
        if _ts is None:
            _ts = self._sink_retry_log_ts = {}
        if _now - _ts.get(job_id, 0.0) > 5.0:   # 每 job 5s 一条, 防刷屏
            _ts[job_id] = _now
            logger.warning(
                "round-kv SINK-RETRY job=%s attempt=%d reason=%s "
                "(GPU 块保留, %.1fs 后重试)", str(job_id)[:40],
                attempt + 1, reason, self._sink_retry_interval_s)
        try:
            self._queue.put(
                (job_id, block_ids, token_ids, request_id, ev,
                 True, attempt + 1, _now + self._sink_retry_interval_s,
                 None))
        except Exception as e:  # pragma: no cover
            logger.warning("SINK-RETRY requeue failed job=%s: %s — 放块放弃",
                           job_id, e)
            self._mark_done(request_id)

    @property
    def _sink_retry_interval_s(self) -> float:
        v = getattr(self, "_sink_retry_iv", None)
        if v is None:
            v = self._sink_retry_iv = float(
                os.environ.get("LICHT_SINK_RETRY_S", "0.5"))
        return v

    def _heal_sink_rollback(self, job_id, matched) -> None:
        """★ SINK 自愈 (LICHT_SINK_HEAL=1, 默认开): verify 复核出真实连续 LCP
        = matched, 但 manifest.total 比它大 → 说明 [matched, total) 中间有洞
        (dedup 共享 slot 被别 job 减到 0 释放, 而本 job manifest 没回退 → 单数字
        manifest 表达不了中间洞 → 增量存 last 从虚高 total 往后走, 永远跳过洞)。

        修法: 把 manifest + 内存进度【回退到 matched】, 下次 STALE-LAST 读到
        回退后的 manifest → last=matched → 从洞口重存 [matched, end)。sink 路
        block_ids 是整份(这轮 prefill 已把丢失段重算), 洞用 hold 的 GPU 块填上。

        正确性:
          - content-addr 的 lookup 逐块 probe 哈希表算 LCP(不信 manifest 数字),
            故回退期间并发 lookup 仍得正确 matched, 不会读错;
          - 重存 [matched, end) 与既有 inc 重叠 → refcnt++ 平衡(淘汰逐 .slot
            decref + hash 校验防误减), 不损坏;
          - 在途保护下重存段不被再淘 → 一次重存即填满洞 → verify FULL 收敛。
        给 retry 和 give-up 两条路都回退: 即便本请求放弃, manifest 也不再说谎,
        下一轮同 job 不会再被这个洞坑。"""
        if os.environ.get("LICHT_SINK_HEAL", "1") != "1":
            return
        m = max(int(matched), 0)
        cur = self._last_stored.get(job_id)
        if cur is not None and m >= cur:
            return   # 洞不在 last 下面, 无需回退
        self._last_stored[job_id] = m
        ls = self._lru_store
        if ls is not None:
            try:
                if hasattr(ls, "_last_stored"):
                    ls._last_stored[job_id] = m
                ls._rewrite_manifest_for_self_heal(job_id, m)
            except Exception as e:  # pragma: no cover - best-effort
                logger.debug("SINK-HEAL rollback failed job=%s: %s",
                             str(job_id)[:40], e)
        logger.info(
            "round-kv SINK-HEAL job=%s 回退 last/manifest %s->%d "
            "(下次从洞口重存)", str(job_id)[:40], cur, m)

    def _do_store(self, job_id, block_ids, token_ids, request_id, ev,
                  stream, sink: bool = False, attempt: int = 0,
                  valid_tokens: Optional[int] = None) -> None:
        with self._job_lock(job_id):
            exact_partial_tail = bool(
                (sink or valid_tokens is not None)
                and self._lru_store is not None
                and getattr(self._lru_store, "content_addr", False))
            if valid_tokens is not None:
                store_valid_tokens = max(
                    0, min(int(valid_tokens), len(token_ids)))
            elif exact_partial_tail:
                store_valid_tokens = max(len(token_ids) - 1, 0)
            else:
                store_valid_tokens = len(token_ids)
            store_token_ids = (
                pad_partial_block_tokens(token_ids, store_valid_tokens,
                                         self.block_size)
                if exact_partial_tail else list(token_ids))
            if self._lru_store is not None:
                if not self._truncate_partial_tail(job_id):
                    if sink and self.is_inflight(job_id):
                        self._requeue_sink(
                            job_id, block_ids, token_ids, request_id, ev,
                            attempt, "partial_tail_busy")
                    else:
                        self._mark_done(request_id)
                    return
            last = self._last_stored.get(job_id)
            if last is None:
                last = self._read_total_blocks(job_id)   # cross-restart
            else:
                # ★ 修 Bug5 (跨进程 _last_stored 相干): 另一进程淘汰本 job 的块时,
                #   只回退【它自己内存 _last_stored + 共享 manifest】, 【本进程内存
                #   没回退】→ 信虚高 last → 跳过重补被淘段 → 永久缺 → SHORT。
                #   取 min(内存, 共享 manifest): manifest 已被淘汰回退 → 触发从回退
                #   点重存, 把被淘的块补回。manifest 高于内存时取内存 (不重存别人
                #   已存的段, 行为同旧)。
                _man = self._read_total_blocks(job_id)
                if _man < last:
                    logger.debug(
                        "STALE-LAST job=%s inmem=%d manifest=%d 重补[%d,%d)",
                        str(job_id)[:40], last, _man, _man, last)
                    last = _man   # ★ 用回退后的共享 manifest, 触发重补
            end = (blocks_for_tokens(store_valid_tokens, self.block_size)
                   if exact_partial_tail else
                   align_blocks(len(token_ids), self.block_size))
            # ★ block_ids 可能短于累积 token 推出的块数 (多轮: token_ids 累积, 但
            # 本轮 block_ids 不含全部复用前缀块). 切片 block_ids[last:end] 会静默
            # 截断 → inc 实际块数 < end-last, 而 write_inc 按 end-start 当块数会越界
            # (index out of bounds). 用实际 block_ids 长度夹住 end, 保证 [last,end)
            # 与 gather 出的块数一致, manifest 也不会过度声明.
            end = min(end, len(block_ids))
            if end <= last:
                # No new COMPLETE block this round (e.g., output < 1 block).
                # ★ sink: manifest 声称已全覆盖也要复核 (淘汰 self-heal 与读
                # manifest 之间有 µs 级竞态窗口); 有洞按失败路重试。
                if sink:
                    short = self._sink_verify_short(
                        job_id, token_ids, store_valid_tokens)
                    if short is not None:
                        # 洞在 [matched, total) 中间: 回退到 matched, 下次重存填洞
                        self._heal_sink_rollback(job_id, short)
                        if self.is_inflight(job_id):
                            self._requeue_sink(
                                job_id, block_ids, token_ids, request_id,
                                ev, attempt,
                                "covered-but-short(matched=%s)" % short)
                            return
                        logger.warning(
                            "round-kv SINK-GIVEUP job=%s attempt=%d "
                            "matched=%s — 请求已不在途, 放块退出",
                            str(job_id)[:40], attempt, short)
                self._mark_done(request_id)
                return
            inc_block_ids = list(block_ids[last:end])
            # ---- fast arena store: registered-host DMA or staged ping-pong
            # direct-to-final-slots.  Both publish only after the complete KV
            # increment is visible in the arena. ----
            _dma_direct = self._store_direct_available()
            _staged_direct = self._store_staged_direct_available()
            if _dma_direct or _staged_direct:
                _t1 = time.time()
                try:
                    if self._is_npu:
                        with self._npu_store_device_gate:
                            if _dma_direct:
                                ok = self._store_direct_arena_lru(
                                    job_id, last, end, inc_block_ids,
                                    store_token_ids, ev, stream)
                            else:
                                ok = self._store_staged_direct_arena_lru(
                                    job_id, last, end, inc_block_ids,
                                    store_token_ids, ev, stream)
                    else:
                        ok = self._store_direct_arena_lru(
                            job_id, last, end, inc_block_ids, store_token_ids, ev,
                            stream)
                except Exception as e:
                    self._npu_fallback_to_torch("dma_gather", e)
                    # Retry this request through the final torch path.
                    return self._do_store(
                        job_id, block_ids, token_ids, request_id, ev, stream,
                        sink=sink, attempt=attempt,
                        valid_tokens=valid_tokens)
                if not sink:
                    # 非 sink (decode round-persist): GPU 写已 sync -> paged 块
                    # 即可释放; 失败 = 进度不推进, 同 job 下一轮重补, 零丢失。
                    self._mark_done(request_id)
                    if ok is False:
                        logger.warning(
                            "round-kv STORE-DIRECT inc write failed job=%s "
                            "[%d,%d) — 进度不推进", str(job_id)[:32], last, end)
                        return
                    # manifest 已由 LruArenaStore.write_inc 写过同一文件同内容
                    # (store-direct 必走 LRU), 不重复写 (省 O(token) JSON).
                    self._last_stored[job_id] = end
                    self._set_lru_valid_tokens(job_id, store_valid_tokens)
                    logger.debug(
                        "round-kv STORE-DIRECT: job=%s inc_blocks=%d "
                        "write_ms=%.0f", str(job_id)[:32], end - last,
                        (time.time() - _t1) * 1000.0)
                    return
                # ---- ★ sink (ARENA_SINK): GPU 块是唯一数据源 —— 只有【写成功
                # 且 lookup 复核整份可见】才 _mark_done 放块。失败/复核有洞:
                # 在途 (.inflight 在) 就带退避重试 (块保留, 下次 STALE-LAST 从
                # 回退后的 manifest 续补); 在途消失 (decode 请求挂掉) 才放弃。
                # 不设 deadline — 活性由客户端请求超时兜底 (请求挂 → decode
                # 清 .inflight → 下一次重试看到即放块退出)。----
                if ok is not False:
                    self._last_stored[job_id] = end
                    self._set_lru_valid_tokens(job_id, store_valid_tokens)
                    short = self._sink_verify_short(
                        job_id, token_ids, store_valid_tokens)
                    if short is None:
                        self._mark_done(request_id)
                        logger.info(
                            "round-kv SINK-STORE ok: job=%s [%d,%d) attempt=%d "
                            "valid_tokens=%d tail_tokens=%d write_ms=%.0f "
                            "verify=FULL", str(job_id)[:40], last, end,
                            attempt, store_valid_tokens,
                            store_valid_tokens % self.block_size,
                            (time.time() - _t1) * 1000.0)
                        return
                    reason = "verify_short(matched=%s)" % short
                    # 洞在 [matched, total) 中间: 回退到 matched, 下次重存填洞
                    self._heal_sink_rollback(job_id, short)
                else:
                    reason = "write_failed"
                if self.is_inflight(job_id):
                    self._requeue_sink(job_id, block_ids, token_ids,
                                       request_id, ev, attempt, reason)
                    return
                self._mark_done(request_id)
                logger.warning(
                    "round-kv SINK-GIVEUP job=%s [%d,%d) attempt=%d reason=%s "
                    "— 请求已不在途, 放块退出", str(job_id)[:40], last, end,
                    attempt, reason)
                return
            # ---- gather the increment (own stream; never touches engine) ----
            _t0 = time.time()
            if self._is_npu:
                with self._npu_store_device_gate:
                    tensors = self._gather(inc_block_ids, ev, stream)
            else:
                tensors = self._gather(inc_block_ids, ev, stream)
            gather_ms = (time.time() - _t0) * 1000.0
            if not sink:
                # Gather done -> the GPU blocks are now safe to free.
                self._mark_done(request_id)
            if tensors is None:
                if sink:
                    # gather 失败但 GPU 块还保留着 → 可整任务重试 (与 store-
                    # direct 的失败语义一致)。
                    if self.is_inflight(job_id):
                        self._requeue_sink(job_id, block_ids, token_ids,
                                           request_id, ev, attempt,
                                           "gather_failed")
                    else:
                        self._mark_done(request_id)
                        logger.warning(
                            "round-kv SINK-GIVEUP job=%s [%d,%d) attempt=%d "
                            "reason=gather_failed — 请求已不在途, 放块退出",
                            str(job_id)[:40], last, end, attempt)
                return
            # ---- write increment file + update manifest (off critical path) ----
            _t1 = time.time()
            ok = self._write_inc(job_id, last, end, tensors, store_token_ids)
            if ok is False:
                # 存失败 (块数不符已被上面夹住; 这里兜其余: alloc/evict 失败等).
                # 不推进 _last_stored / 不写 manifest → 下轮 (多轮同 job) 重试这段,
                # 避免 manifest 过度声明 (声称存了实际没存) + 永久丢复用.
                if sink:
                    if self.is_inflight(job_id):
                        self._requeue_sink(job_id, block_ids, token_ids,
                                           request_id, ev, attempt,
                                           "write_failed")
                    else:
                        self._mark_done(request_id)
                        logger.warning(
                            "round-kv SINK-GIVEUP job=%s [%d,%d) attempt=%d "
                            "reason=write_failed — 请求已不在途, 放块退出",
                            str(job_id)[:40], last, end, attempt)
                    return
                logger.warning(
                    "round-kv STORE inc write failed job=%s [%d,%d) — 进度不推进",
                    str(job_id)[:32], last, end)
                return
            # LRU arena 路径下 manifest 已由 LruArenaStore.write_inc 写过 (同一
            # 文件同内容), 不重复写; 仅非 LRU fallback (raw/safetensors) 才写.
            if not (self._arena and self._arena_mapped
                    and self._lru_store is not None):
                self._write_manifest(
                    job_id, end, token_ids[:end * self.block_size])
            write_ms = (time.time() - _t1) * 1000.0
            self._last_stored[job_id] = end
            self._set_lru_valid_tokens(job_id, store_valid_tokens)
            logger.info(
                "round-kv STORE: job=%s inc_blocks=%d gather_ms=%.0f "
                "write_ms=%.0f", str(job_id)[:32], end - last,
                gather_ms, write_ms)
            if sink:
                # ★ sink: 写成功仍要复核整份可见, 齐才放 GPU 块。
                short = self._sink_verify_short(
                    job_id, token_ids, store_valid_tokens)
                if short is not None:
                    # 洞在 [matched, total) 中间: 回退到 matched, 下次重存填洞
                    self._heal_sink_rollback(job_id, short)
                    if self.is_inflight(job_id):
                        self._requeue_sink(job_id, block_ids, token_ids,
                                           request_id, ev, attempt,
                                           "verify_short(matched=%s)" % short)
                        return
                    self._mark_done(request_id)
                    logger.warning(
                        "round-kv SINK-GIVEUP job=%s [%d,%d) attempt=%d "
                        "reason=verify_short(matched=%s) — 请求已不在途, "
                        "放块退出", str(job_id)[:40], last, end, attempt, short)
                    return
                self._mark_done(request_id)
                logger.info(
                    "round-kv SINK-STORE ok: job=%s [%d,%d) attempt=%d "
                    "valid_tokens=%d tail_tokens=%d verify=FULL",
                    str(job_id)[:40], last, end, attempt, store_valid_tokens,
                    store_valid_tokens % self.block_size)
            # ---- coalesce many small increments into one (bg, off engine) ----
            # (safetensors-only; raw .bin / arena don't accumulate DATA files,
            # only tiny .slot indices, so no coalesce needed there)
            if (self._coalesce_threshold > 0 and not self._raw
                    and not (self._arena and self._arena_mapped)):
                try:
                    self._maybe_coalesce(job_id, end)
                except Exception as e:  # pragma: no cover
                    logger.debug("round-kv coalesce failed job=%s: %s",
                                 job_id, e)

    def _maybe_coalesce(self, job_id: str, end: int) -> None:
        """If a job has accrued > threshold increment files, merge them into
        a single inc_0_end file (read all + write one + delete olds).  Runs
        in the bg store thread (already holding the job lock), so it never
        touches the engine.  Bounds the file count for super-multi-turn so
        the prefill load opens few files."""
        incs = self._list_increments(job_id)
        if len(incs) <= self._coalesce_threshold:
            return
        _t0 = time.time()
        try:
            from safetensors import safe_open
            from safetensors.torch import save_file
        except Exception:
            return
        merged: dict = {}
        # Concatenate every layer's blocks across all increments in order.
        for (s, e, path) in incs:
            with safe_open(path, framework="pt", device="cpu") as f:
                for layer_name in f.keys():
                    t = f.get_tensor(layer_name)
                    merged.setdefault(layer_name, []).append(t)
        import torch
        cat_dim = None
        out = {}
        for layer_name, parts in merged.items():
            # block dim: 1 for FlashAttention [2,blk,...], 0 for MLA [blk,2,...]
            if parts[0].shape[1] == 2:
                out[layer_name] = torch.cat(parts, dim=0).contiguous()
            else:
                out[layer_name] = torch.cat(parts, dim=1).contiguous()
        new_path = self._inc_path(job_id, 0, end)
        fd, tmp = tempfile.mkstemp(dir=self._job_dir(job_id),
                                   prefix=".merge_", suffix=".tmp")
        os.close(fd)
        save_file(out, tmp)
        os.replace(tmp, new_path)         # atomic: merged file now present
        # Delete the old increments (all except the merged-in-place one).
        for (s, e, path) in incs:
            if path != new_path:
                try:
                    os.unlink(path)
                except OSError:
                    pass
        logger.info(
            "round-kv COALESCE: job=%s files=%d->1 end_blocks=%d ms=%.0f",
            str(job_id)[:32], len(incs), end, (time.time() - _t0) * 1000.0)

    def _gather_npu_staging_per_layer(self, inc_block_ids, ev, stream):
        """Gather paged NPU KV to CPU through a bounded ping-pong stage.

        The store path is the Phase-2 source-free critical path.  It must not
        use the producer forward's layer pipeline, but it can still pipeline
        successive *store* layers: while the NPU stream is gathering/copying
        layer N, CPU drains the completed pinned buffer for layer N-1.

        A single stage previously forced ``stream.synchronize()`` for every
        layer/chunk.  Besides serialising 32 layers, that turned tiny requests
        into 32 host round trips.  Two bounded NPU/pinned buffers preserve the
        existing memory limit and correctness rule (a buffer is reused only
        after its D2H event completes), while allowing the stream and CPU arena
        preparation to make progress independently.
        """
        if (not self._is_npu or self._fused_gather_fn is None
                or self._npu_transfer_effective_mode
                != "staging_per_layer" or not inc_block_ids):
            return None
        import torch

        nb = len(inc_block_ids)
        if (self._fused_layers is None or self._arena_nL <= 0
                or self._fused_P <= 0 or self._arena_rest is None):
            return None
        rest = tuple(self._arena_rest)
        layer_block_bytes = (
            2 * self._fused_P * self._fused_layers[0].element_size())
        cap_blocks = max(self._stage_cap_bytes // layer_block_bytes, 1)
        stage_blocks = min(nb, cap_blocks)

        if stream is not None and ev is not None:
            try:
                stream.wait_event(ev)
            except Exception:
                pass
        try:
            idx = torch.tensor(inc_block_ids, dtype=torch.int64,
                               device=self._device)
            # Two slots are sufficient: slot i is not overwritten until the
            # event for its previous D2H has completed and CPU copied that
            # layer/chunk into its final tensor.  This is deliberately bounded
            # to two one-layer stages, rather than an all-layer multi-GiB
            # temporary that can starve the next prefill forward.
            staging = [torch.empty(
                (stage_blocks, 1, 2) + rest, dtype=self._arena_dtype,
                device=self._device) for _ in range(2)]
            pinned_stage = None
            try:
                pinned_stage = [torch.empty(
                    (stage_blocks, 2) + rest, dtype=self._arena_dtype,
                    device="cpu", pin_memory=True) for _ in range(2)]
            except Exception as e:
                logger.debug("round-kv NPU pinned gather stage unavailable: %s",
                             e)
            events = [None, None]
            pending = [None, None]
            tensors = {}
            started = time.perf_counter()

            def drain_slot(slot: int) -> None:
                task = pending[slot]
                if task is None:
                    return
                event = events[slot]
                if event is not None:
                    event.synchronize()
                else:
                    self._synchronize_device()
                layer_cpu, start, end = task
                take = end - start
                if pinned_stage is not None:
                    layer_cpu[start:end].copy_(pinned_stage[slot][:take])
                # The non-pinned fallback copies directly into layer_cpu, so
                # there is no host-side completion action here.
                pending[slot] = None
                events[slot] = None

            with self._stream_context(stream):
                for li, (layer_name, layer) in enumerate(zip(
                        self._kv_caches, self._fused_layers)):
                    layer_cpu = torch.empty(
                        (nb, 2) + rest, dtype=self._arena_dtype,
                        device="cpu")
                    for start in range(0, nb, cap_blocks):
                        end = min(start + cap_blocks, nb)
                        take = end - start
                        # Flatten layer/chunk work into a single ping-pong
                        # sequence.  Adjacent layers therefore use opposite
                        # buffers even when each layer fits in one chunk.
                        slot = (li + start // cap_blocks) & 1
                        drain_slot(slot)
                        stage = staging[slot][:take]
                        self._fused_gather_fn(
                            stage, idx[start:end], [layer], take, 1,
                            self._arena_dim, self._fused_NBLK,
                            self._fused_P)
                        if pinned_stage is not None:
                            pinned_stage[slot][:take].copy_(stage[:, 0],
                                                           non_blocking=True)
                        else:
                            layer_cpu[start:end].copy_(
                                stage[:, 0], non_blocking=True)
                        event = self._record_event(stream)
                        events[slot] = event
                        pending[slot] = (layer_cpu, start, end)
                        # Without an event object there is no safe deferred
                        # reuse contract on this runtime, so drain immediately
                        # (same correctness as the old path).
                        if event is None:
                            drain_slot(slot)
                    # The final outstanding chunk for this layer is drained
                    # only when its ping-pong slot is reused by a later layer,
                    # or after all layers below.  Keep layer_cpu alive through
                    # that point by storing it here.
                    if self._arena_dim == 1:
                        tensors[layer_name] = layer_cpu
                    else:
                        tensors[layer_name] = layer_cpu.contiguous()
            drain_slot(0)
            drain_slot(1)
            # Dimension-1 cache layout expects [K/V, block, ...].  The CPU
            # tensors could not be permuted until their final ping-pong D2H
            # had completed.
            if self._arena_dim == 1:
                for layer_name, layer_cpu in list(tensors.items()):
                    perm = [1, 0] + list(range(2, layer_cpu.dim()))
                    tensors[layer_name] = layer_cpu.permute(*perm).contiguous()
            self._log_npu_transfer_active("store")
            logger.info(
                "round-kv STAGING-PER-LAYER store: blocks=%d layers=%d "
                "stage_blocks=%d pingpong=true gather_d2h_ms=%.1f",
                nb, self._arena_nL, stage_blocks,
                (time.perf_counter() - started) * 1000.0)
            return tensors
        except Exception as e:
            try:
                if stream is not None:
                    stream.synchronize()
                else:
                    self._synchronize_device()
            except Exception:
                pass
            self._npu_fallback_to_torch(
                "staging_per_layer_gather", e)
            return None

    def _gather_npu_fused(self, inc_block_ids, ev, stream):
        """NPU staged gather: paged KV -> NPU staging -> CPU tensors.

        This mirrors the NPU fused scatter load path while keeping the returned
        tensor layout identical to _gather_blocks(), so the existing CPU
        arena/raw/SSD write path stays unchanged.
        """
        if (self._is_npu and self._npu_transfer_effective_mode
                == "staging_per_layer"):
            return self._gather_npu_staging_per_layer(
                inc_block_ids, ev, stream)
        if (not self._is_npu or self._fused_gather_fn is None
                or self._npu_transfer_effective_mode != "staging"
                or not inc_block_ids):
            return None
        try:
            import torch
        except Exception:
            return None

        nb = len(inc_block_ids)
        layer_names = list(self._kv_caches.keys())
        nL = self._arena_nL
        dim = self._arena_dim
        dtype = self._arena_dtype
        if (nL <= 0 or dtype is None or self._arena_rest is None
                or self._fused_layers is None or self._fused_NBLK <= 0
                or self._fused_P <= 0):
            return None
        rest = tuple(self._arena_rest)

        ctx = self._stream_context(stream)
        if stream is not None and ev is not None:
            try:
                stream.wait_event(ev)
            except Exception:
                pass

        try:
            with ctx:
                idx = torch.tensor(inc_block_ids, dtype=torch.int64,
                                   device=self._device)
                staging = torch.empty((nb, nL, 2) + rest, dtype=dtype,
                                      device=self._device)
                self._fused_gather_fn(staging, idx, self._fused_layers, nb,
                                      nL, dim, self._fused_NBLK,
                                      self._fused_P)
            if stream is not None:
                stream.synchronize()
            else:
                backend = self._device_backend()
                if backend is not None and hasattr(backend, "synchronize"):
                    backend.synchronize()
            staging_cpu = staging.detach().to("cpu").contiguous()
            tensors = {}
            for li, layer_name in enumerate(layer_names):
                per_layer = staging_cpu[:, li]  # [nb, 2, *rest]
                if dim == 1:
                    perm = [1, 0] + list(range(2, per_layer.dim()))
                    tensors[layer_name] = per_layer.permute(
                        *perm).contiguous()
                else:
                    tensors[layer_name] = per_layer.contiguous()
            logger.debug("round-kv NPU-FUSED-GATHER: blocks=%d layers=%d",
                         nb, nL)
            self._log_npu_transfer_active("store")
            return tensors
        except Exception as e:
            self._npu_fallback_to_torch("staging_gather", e)
            return None

    def _gather(self, inc_block_ids, ev, stream):
        try:
            import torch
        except Exception:
            return None
        fused_tensors = self._gather_npu_fused(inc_block_ids, ev, stream)
        if fused_tensors is not None:
            return fused_tensors
        tensors = {}
        ctx = self._stream_context(stream)
        if stream is not None and ev is not None:
            try:
                stream.wait_event(ev)
            except Exception:
                pass
        with ctx:
            for layer_name, kv in self._kv_caches.items():
                layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                g = self._gather_blocks(layer, inc_block_ids)
                if g is None:
                    logger.warning(
                        "RoundKVStore: unsupported layout layer=%s shape=%s",
                        layer_name, tuple(layer.shape))
                    return None
                tensors[layer_name] = g.contiguous()
        if stream is not None:
            try:
                stream.synchronize()   # ensure D2H complete before freeing
            except Exception:
                pass
        self._log_npu_transfer_active("store")
        return tensors

    def _write_inc(self, job_id, start, end, tensors, token_ids=None) -> None:
        if self._arena and self._arena_mapped:
            return self._write_inc_arena(job_id, start, end, tensors,
                                         token_ids)
        if self._raw:
            return self._write_inc_raw(job_id, start, end, tensors)
        from safetensors.torch import save_file
        os.makedirs(self._job_dir(job_id), exist_ok=True)
        final = self._inc_path(job_id, start, end)
        fd, tmp = tempfile.mkstemp(dir=self._job_dir(job_id),
                                   prefix=".inc_", suffix=".tmp")
        os.close(fd)
        try:
            save_file(tensors, tmp)
            os.replace(tmp, final)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _write_inc_arena(self, job_id, start, end, tensors,
                         token_ids=None) -> None:
        """Store the increment into the shared pinned ARENA (decode side).
        Build the block-major [nbc, nL, 2, *rest] (one slot per block), bump-
        allocate a contiguous slot run, memcpy into the shared pages, then
        write the tiny inc_*.slot index (bump_base) so prefill can find +
        validate it.  No data file, no per-load read on the prefill side."""
        # Stage 2 LRU dispatch
        if self._lru_store is not None:
            return self._write_inc_arena_lru(job_id, start, end, tensors,
                                             token_ids)
        import torch
        layers = []
        for ln in self._kv_caches:
            t = tensors.get(ln)
            if t is None:
                return                           # incomplete -> skip
            layers.append(t.contiguous())
        stk = torch.stack(layers)                # FA:[nL,2,nbc,*r] MLA:[nL,nbc,2,*r]
        if stk.shape[1] == 2:                    # FA per-layer [2, nbc, *rest]
            perm = [2, 0, 1] + list(range(3, stk.dim()))
        else:                                    # MLA per-layer [nbc, 2, *rest]
            perm = [1, 0, 2] + list(range(3, stk.dim()))
        bm = stk.permute(*perm).contiguous()     # [nbc, nL, 2, *rest]
        nbc = bm.shape[0]
        base = self._arena_alloc(nbc)
        if base is None:
            logger.warning("round-kv ARENA: increment %d blocks > arena "
                           "%d slots; not stored (job=%s)", nbc,
                           self._num_slots, str(job_id)[:32])
            return
        off = base % self._num_slots
        # memcpy CPU(gathered) -> shared pinned pages (one contiguous run).
        self._arena_view[off:off + nbc].copy_(bm)
        self._write_slot_index(job_id, start, end, base)
        # Phase A: register this run in the reverse index so future
        # _arena_alloc's see "slots [off, off+nbc) belong to (job_id,
        # start, end)" and decide whether to protect them.  Sweep out
        # the previous owners (if any) of the same physical slots so
        # _job_to_slots stays consistent.
        jid = str(job_id)
        with self._arena_lock:
            slots_set = self._job_to_slots.setdefault(jid, set())
            for k in range(nbc):
                sid = off + k
                prev = self._slot_to_inc.get(sid)
                if prev is not None:
                    prev_jid = prev[0]
                    if prev_jid != jid:
                        prev_slots = self._job_to_slots.get(prev_jid)
                        if prev_slots is not None:
                            prev_slots.discard(sid)
                            if not prev_slots:
                                self._job_to_slots.pop(prev_jid, None)
                self._slot_to_inc[sid] = (jid, int(start), int(end))
                slots_set.add(sid)

    def _write_inc_raw(self, job_id, start, end, tensors) -> None:
        """Write the increment as ONE raw contiguous .bin, BLOCK-MAJOR
        [nbc, nL, 2, *rest].  Block-major puts the block dim OUTERMOST, so a
        load of a block sub-range [a:b] is a contiguous slice -> the load can
        read/H2D ONLY the gap blocks (no strided get_slice, no over-H2D of the
        whole chunk for a tiny gap).  Shape derivable at load from kv_caches."""
        import torch
        os.makedirs(self._job_dir(job_id), exist_ok=True)
        final = self._inc_path_raw(job_id, start, end)
        layers = []
        for ln in self._kv_caches:
            t = tensors.get(ln)
            if t is None:
                return                       # incomplete -> skip
            layers.append(t.contiguous())
        stk = torch.stack(layers)            # FA:[nL,2,nbc,*r] MLA:[nL,nbc,2,*r]
        if stk.shape[1] == 2:                # FA per-layer [2, nbc, *rest]
            perm = [2, 0, 1] + list(range(3, stk.dim()))
        else:                                # MLA per-layer [nbc, 2, *rest]
            perm = [1, 0, 2] + list(range(3, stk.dim()))
        bm = stk.permute(*perm).contiguous()         # [nbc, nL, 2, *rest]
        flat = bm.reshape(-1).view(torch.uint8)
        fd, tmp = tempfile.mkstemp(dir=self._job_dir(job_id),
                                   prefix=".inc_", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(flat.numpy().tobytes())
            os.replace(tmp, final)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # ------------------------------------------------------------------
    # Manifest (token_ids + total_blocks) — read by prefill process
    # ------------------------------------------------------------------

    def _write_manifest(self, job_id, total_blocks, token_ids) -> None:
        path = self._manifest_path(job_id)
        d = self._job_dir(job_id)
        os.makedirs(d, exist_ok=True)
        payload = {"total_blocks": int(total_blocks),
                   "token_ids": [int(t) for t in token_ids]}
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".man_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _read_manifest(self, job_id) -> Optional[dict]:
        try:
            with open(self._manifest_path(job_id), "r") as f:
                return json.load(f)
        except (FileNotFoundError, ValueError):
            return None
        except Exception:  # pragma: no cover
            return None

    def _read_total_blocks(self, job_id) -> int:
        m = self._read_manifest(job_id)
        return int(m["total_blocks"]) if m else 0

    # ------------------------------------------------------------------
    # Completion bookkeeping (drain_done -> free GPU blocks)
    # ------------------------------------------------------------------

    def set_done_hook(self, hook) -> None:
        """Phase 2: install a callback invoked at the END of _mark_done
        for any normal-store completion (not preempt-sync, which short-
        circuits earlier).  Used by p2p_nccl_connector to learn when an
        ARENA_SINK D2H has finished so it can push the req_id onto the
        producer-side fast-release queue. Callback signature:
            hook(request_id: str) -> bool
        A true return means the hook owns completion publication, so the
        request is not also published through drain_done().
        Errors in the hook are swallowed (logged) so a buggy callback
        can't break the store pool."""
        self._done_hook = hook

    def _mark_done(self, request_id: Optional[str]) -> None:
        if request_id is None:
            return
        # Phase 1: if this is a preempt-save (sync caller is waiting), signal
        # the event but DO NOT route through _done -- the scheduler owns the
        # free in the preempt path, so adding to _done would cause delay-free
        # release to also fire.  Only normal-store completions feed _done.
        with self._preempt_lock:
            ev = self._preempt_events.get(request_id)
        if ev is not None:
            ev.set()
            return
        # Phase 2: publish the done-hook before making the completion visible
        # through drain_done(). This establishes a happens-before relation for
        # release timestamps: otherwise the scheduler can consume _done and
        # free the source blocks before arena_sink_done_ts is recorded.
        hook = getattr(self, "_done_hook", None)
        completion_consumed = False
        if hook is not None:
            try:
                completion_consumed = bool(hook(request_id))
            except Exception as e:  # pragma: no cover
                logger.warning(
                    "RoundKVStore done-hook raised for req=%s: %s",
                    request_id, e)
        if completion_consumed:
            return
        with self._done_lock:
            self._done.add(request_id)

    def save_preempted_sync(self, job_id: str, block_ids: list,
                            token_ids: list, request_id: str,
                            timeout_s: float = 30.0,
                            valid_tokens: Optional[int] = None) -> bool:
        """Phase 1: synchronously save a preempted decode request's KV
        increment to arena.  Reuses the background store pool (gather +
        write_inc_arena + advance _last_stored) and waits for completion
        via a per-request Event signalled in _mark_done.

        Returns True iff the increment was successfully persisted; False
        means the caller should fall back to the normal recompute path
        (KV not in arena -> integrity preserved)."""
        if not self.ready or not (self._is_cuda or self._is_npu):
            return False
        ev = threading.Event()
        with self._preempt_lock:
            self._preempt_events[request_id] = ev
        try:
            # enqueue_store will be picked up by _store_loop, which does the
            # D2H gather (own CUDA stream) + write_inc_arena and finally
            # calls _mark_done(request_id) -> ev.set().
            self.enqueue_store(job_id, block_ids, token_ids, request_id,
                               valid_tokens=valid_tokens)
            ok = ev.wait(timeout=timeout_s)
            return ok
        except Exception:  # pragma: no cover
            return False
        finally:
            with self._preempt_lock:
                self._preempt_events.pop(request_id, None)

    def drain_done(self) -> set:
        with self._done_lock:
            if not self._done:
                return set()
            d = self._done
            self._done = set()
            return d

    # ------------------------------------------------------------------
    # 在途保护 (in-flight pin): 委托给 LruArenaStore 的 per-job .inflight 标记。
    # sink/preempt-save 时 mark, admit 拉走/请求挂掉时 clear, 淘汰跳过在途 job。
    # 二元/幂等/跨进程, 不碰 pin 字段。scheduler 侧需先 ensure 只读表拿到 _lru_store。
    # ------------------------------------------------------------------

    def mark_inflight(self, job_id) -> None:
        self._ensure_lookup_store()
        if self._lru_store is not None:
            self._lru_store.mark_inflight(str(job_id))

    def clear_inflight(self, job_id) -> None:
        self._ensure_lookup_store()
        if self._lru_store is not None:
            self._lru_store.clear_inflight(str(job_id))

    def is_inflight(self, job_id) -> bool:
        self._ensure_lookup_store()
        if self._lru_store is not None:
            return self._lru_store.is_inflight(str(job_id))
        return False

    # ------------------------------------------------------------------
    # LOOKUP (prefill, scheduler thread, filesystem-only)
    # ------------------------------------------------------------------

    def lookup_resolve(self, job_id: str, cur_token_ids: list,
                       valid_tokens: Optional[int] = None) -> Optional[tuple]:
        """★ Stage 6d 跨 job 表驱动 lookup.

        返回 (matched_tokens, matched_blocks, slot_gen_list) 或 None.
          - content_addr 开 (LRU): 走 LruArenaStore.lookup_resolve, job 无关,
            命中 own/cross-job; slot_gen_list 是匹配前缀逐块 (slot,gen).
          - content_addr 关 / 非 LRU: 退回 own-job lookup, slot_gen_list=None
            (调用方据此走原 own-.slot load 路径).
        """
        # scheduler 侧 lazy 开只读表, 否则 _lru_store=None 会落到文件路径 (~32ms).
        self._ensure_lookup_store()
        if (self._lru_store is not None
                and getattr(self._lru_store, "content_addr", False)):
            if valid_tokens is not None:
                return self._lru_store.lookup_resolve_valid(
                    list(cur_token_ids), int(valid_tokens))
            return self._lru_store.lookup_resolve(list(cur_token_ids))
        res = self.lookup(job_id, cur_token_ids)
        if res is None:
            return None
        mt, mb = res
        return mt, mb, None

    def lookup_resolve_cached_tokens(
            self, job_id: str, cur_token_ids: list,
            token_bytes: bytes, n_full: int) -> Optional[tuple]:
        """Resolve fresh residency while reusing immutable packed tokens."""
        self._ensure_lookup_store()
        if (self._lru_store is not None
                and getattr(self._lru_store, "content_addr", False)):
            return self._lru_store.lookup_resolve_packed(
                token_bytes, n_full, fallback_token_ids=cur_token_ids)
        return self.lookup_resolve(job_id, cur_token_ids)

    def _truncate_partial_tail(self, job_id: str) -> bool:
        if self._lru_store is None:
            return True
        try:
            return bool(self._lru_store.truncate_partial_tail(str(job_id)))
        except Exception as e:
            logger.warning("round-kv partial-tail truncate failed job=%s: %s",
                           str(job_id)[:32], e)
            return False

    def _set_lru_valid_tokens(self, job_id: str, valid_tokens: int) -> None:
        if self._lru_store is not None:
            self._lru_store.set_valid_tokens(str(job_id), int(valid_tokens))

    # ------------------------------------------------------------------
    # ★ P2: 两层拼接 lookup + admit 后同步 promote (SSD -> CPU -> GPU)
    # ------------------------------------------------------------------
    def _ensure_ssd_lookup_store(self) -> None:
        """SSD 账本只读表 (lazy). worker 侧直接用 _ssd_tier 的; scheduler 侧
        从 _ssd_meta.json 开 (照抄 _ensure_lookup_store 的模式)."""
        if self._ssd_lookup_store is not None or not self._ssd_enabled:
            return
        if self._ssd_tier is not None:      # worker 侧
            self._ssd_lookup_store = self._ssd_tier.store
            self._ssd_lk_slot_bytes = self._ssd_tier.slot_bytes
            return
        try:
            from vllm.v1.core.sched.licht_v3.ssd_tier import SsdTier
            meta = SsdTier.read_meta(self._ssd_meta_path)
            if not meta:
                return       # worker 未初始化完, 下次再试 (同 CPU 表口径)
            from vllm.v1.core.sched.licht_v3.arena_lru_store import (
                LruArenaStore)
            self._ssd_lookup_store = LruArenaStore.open_or_create(
                self._ssd_meta_path,
                num_slots=int(meta["num_slots"]),
                block_size=int(meta["block_size"]),
                wait_timeout_s=5.0)
            self._ssd_lk_slot_bytes = int(meta["slot_bytes"])
            logger.info(
                "round-kv scheduler-side SSD lookup store opened "
                "(table-only, num_slots=%d)", int(meta["num_slots"]))
        except Exception:
            pass

    def ssd_promote_active(self) -> bool:
        """SSD promote 是否就绪 (开关 + 账本可用 + 内容寻址)."""
        if not (self._ssd_enabled and self._ssd_promote):
            return False
        self._ensure_ssd_lookup_store()
        s = self._ssd_lookup_store
        return s is not None and getattr(s, "content_addr", False)

    def ssd_tail_hashes(self, cur_token_ids: list,
                        start_block: int) -> Optional[list]:
        """SSD 续段候选的链式 hash, [start_block, start+cap) 逐块对齐.

        ★ P2 修 (当步现探): 算 hash 贵 (O(prompt) Python), 探测便宜 (C 原子
        读) —— 调用方按请求【缓存本函数的结果】, 每步用 ssd_probe_fresh 现探.
        cap = MAX_MB 折算的块数 (claim 期上限, 探多了也不会 claim)."""
        if not self.ssd_promote_active():
            return None
        bs = self.block_size
        n_full = len(cur_token_ids) // bs
        if start_block >= n_full:
            return None
        end = n_full
        if self._ssd_promote_max_mb > 0 and self._ssd_lk_slot_bytes > 0:
            cap = max((self._ssd_promote_max_mb * 1024 * 1024)
                      // self._ssd_lk_slot_bytes, 1)
            end = min(end, start_block + cap)
        if start_block >= end:
            return None
        from vllm.v1.core.sched.licht_v3.arena_block_hash import block_hashes
        hs = block_hashes(list(cur_token_ids), bs, end)
        if len(hs) < end:
            return None
        return hs[start_block:end]

    def ssd_tail_hashes_cached(self, hashes: list[int],
                               start_block: int) -> Optional[list[int]]:
        """Slice precomputed immutable prompt hashes using the live SSD cap."""
        if not hashes or not self.ssd_promote_active():
            return None
        start = max(int(start_block), 0)
        end = len(hashes)
        if self._ssd_promote_max_mb > 0 and self._ssd_lk_slot_bytes > 0:
            cap = max((self._ssd_promote_max_mb * 1024 * 1024)
                      // self._ssd_lk_slot_bytes, 1)
            end = min(end, start + cap)
        if start >= end:
            return None
        return list(hashes[start:end])

    def ssd_probe_fresh(self, job_id: str, start_block: int,
                        tail_hashes: list,
                        apply_gate: bool = True,
                        mark_inflight: bool = True) -> Optional[tuple]:
        """★ P2 修 (三道防陈旧闸之一): 用缓存的 hash 对 SSD 账本【当刻】探测.

        每次调用都是新探 (几十 µs C 原子读), 结果只在本步有效 —— 杜绝
        2026-07-03 复盘的 "拿几分钟前的地图取货" (74 次 promote 秒败).

        内嵌两道闸:
          1. 收益闸门: 搬运估计 > 重算估计×FACTOR -> 返 None (不 claim,
             重算更快; "SSD 不劣于纯 CPU" 由此保证);
          2. 探中且过闸 -> 【立即】给 SSD 账本挂 job inflight (第二道闸:
             从 claim 意向那一刻起 SSD 淘汰绕行, 不等 admit).
        返回 (start_block, [(slot,gen,hash),...]) 或 None."""
        if not tail_hashes or not self.ssd_promote_active():
            return None
        sstore = self._ssd_lookup_store
        rr = sstore.resolve_range_hashed(list(tail_hashes),
                                         int(start_block))
        if rr is None:
            return None
        _end, recs = rr
        # 收益闸门 (慢盘上常闭是正确行为: 重算比搬快).
        # ★ apply_gate=False (decode Phase2 admission 用): 那边的替代方案
        # 不是"重算"而是"永远等到客户端超时" —— 搬永远划算, 闸门不适用.
        # ★ _ssd_gate_enabled=False (2026-07-05 默认): 全局关门, 无条件搬.
        if (self._ssd_gate_enabled and apply_gate
                and self._ssd_bw_mbps > 0 and self._ssd_recompute_toks > 0):
            seg_bytes = len(recs) * max(self._ssd_lk_slot_bytes, 1)
            seg_tokens = len(recs) * self.block_size
            est_promote_s = seg_bytes / (self._ssd_bw_mbps * 1e6)
            est_recompute_s = seg_tokens / self._ssd_recompute_toks
            if est_promote_s > est_recompute_s * self._ssd_promote_factor:
                self._stat_promote_gated += 1
                return None
        # claim 意向即挂 inflight (幂等 touch; 另一请求 promote 后清掉也会
        # 在下一步现探时重挂).
        # ★ 2026-07-05: mark_inflight 参数化. decode/Phase2 (默认 True): defer
        # 期后台真在搬, 槽必须撑到搬完, 保留 claim 挂. prefill/producer 传
        # False: admit 前根本不搬, claim 挂只是白锁一整个排队期 → 深队列下
        # 饿死 SSD 容量. producer 改为【只在 admit 挂】(update_state_after_alloc),
        # 等待期腾出的槽让别的请求 KV 复用. 正确性不受影响: promote 时 pin+gen
        # fail-closed 才是防读错的机制, inflight 只是"保住复用"的优化.
        if mark_inflight:
            self.ssd_mark_inflight(job_id)
        return int(start_block), recs

    def lookup_resolve_tiered(self, job_id: str,
                              cur_token_ids: list,
                              apply_gate: bool = True) -> Optional[tuple]:
        """两层拼接 resolve: CPU 前缀 [0,a) + SSD 续段 [a,c). 全新鲜路径
        (CPU resolve + hash + 现探一次做完; 高频调用方应缓存 hash 只重复
        现探 —— 见 connector._rk_lookup_cached).

        返回 (matched_tokens, matched_blocks, sg_cpu, ssd_seg) 或 None."""
        base = self.lookup_resolve(job_id, cur_token_ids)
        if not self.ssd_promote_active():
            return (base + (None,)) if base is not None else None
        mb = base[1] if base is not None else 0
        tail = self.ssd_tail_hashes(cur_token_ids, mb)
        seg = (self.ssd_probe_fresh(job_id, mb, tail, apply_gate=apply_gate)
               if tail is not None else None)
        if seg is None:
            return (base + (None,)) if base is not None else None
        _a, recs = seg
        end_blk = _a + len(recs)
        sg = base[2] if base is not None else None
        return end_blk * self.block_size, end_blk, sg, seg

    def ssd_mark_inflight(self, job_id: str) -> None:
        """claim 含 SSD 段后立即调: SSD 账本整 job 防淘 (驱逐绕行),
        堵 claim->load 的毫秒级竞态窗口. promote 后/请求结束时 clear."""
        self._ensure_ssd_lookup_store()
        s = self._ssd_lookup_store
        if s is not None:
            try:
                s.mark_inflight(str(job_id))
            except Exception:
                pass

    def ssd_clear_inflight(self, job_id: str) -> None:
        self._ensure_ssd_lookup_store()
        s = self._ssd_lookup_store
        if s is not None:
            try:
                s.clear_inflight(str(job_id))
            except Exception:
                pass

    def enqueue_promote(self, job_id: str, start_block: int,
                        records: list) -> bool:
        """★ P2 修 (2026-07-05): Phase2 defer 期的后台修复搬运入队.

        worker 侧调用 (start_load_kv 收到 metadata.arena_promote). 单后台
        线程执行 promote_from_ssd (pread, 不占引擎); 队列满即弃 (下轮探测
        会按节流重发, 幂等). 返回是否成功入队."""
        if self._ssd_tier is None or self._lru_store is None:
            return False
        self._ensure_promote_worker()
        return self._put_promote(
            (str(job_id), int(start_block), list(records)), priority=0)

    def _ensure_promote_worker(self) -> None:
        if self._promote_thread is not None:
            return
        with self._promote_start_lock:
            if self._promote_thread is not None:
                return
            self._promote_thread = threading.Thread(
                target=self._promote_loop, name="licht-ssd-promote",
                daemon=True)
            self._promote_thread.start()
            logger.info("round-kv PROMOTE bg worker started (Phase2 修复)")

    def _put_promote(self, item, *, priority: int) -> bool:
        """Nonblocking bounded priority enqueue.

        Priority 0 is reserved for the existing Phase2 repair path, priority 1
        for exact proxy hashes, and priority 10 for speculative manifests.
        Manifest work stops before consuming the high-priority reserve.
        """
        if priority > 1:
            low_limit = max(
                self._promote_queue_depth
                - self._shadow_promote_high_reserve, 1)
            if self._promote_q.qsize() >= low_limit:
                self._promote_enqueue_tls.last_reason = (
                    "LOW_PRIORITY_THROTTLED")
                return False
        try:
            self._promote_q.put_nowait((
                int(priority), next(self._promote_seq), item))
            self._promote_enqueue_tls.last_reason = "QUEUED"
            return True
        except queue.Full:
            self._promote_enqueue_tls.last_reason = "QUEUE_FULL"
            return False

    def _enqueue_shadow_promote_ranges(
            self, job_id: str, ranges: list,
            pending_keys: set[tuple[str, int, int]], *,
            agent_round: int = 0, predicted_need_ts: float = 0.0,
            source: str = "MANIFEST") -> bool:
        """Queue one job-owned range batch without blocking the caller."""
        # Capacity is deliberately checked per execution chunk in the worker.
        # A whole-prefix snapshot is both stale by dequeue time and far more
        # conservative than the chunked transfer that actually consumes the
        # arena. It used to reject large, otherwise feasible N+1 promotions.
        self._ensure_promote_worker()
        source = str(source).upper()
        if source == "HASH":
            with self._shadow_promote_lock:
                self._shadow_exact_pending_tasks += 1
        queued = self._put_promote(
            ("shadow_ranges", str(job_id), ranges, pending_keys,
             int(agent_round), float(predicted_need_ts), source),
            priority=1 if source == "HASH" else 10)
        if source == "HASH" and not queued:
            with self._shadow_promote_lock:
                self._shadow_exact_pending_tasks = max(
                    self._shadow_exact_pending_tasks - 1, 0)
        return queued

    def enqueue_timing_promote(self, job_id: str, start_block: int,
                               records: list, *, agent_round: int,
                               source: str) -> bool:
        """Queue eager/lookup work through the tracked speculative lifecycle."""
        if (not self._prefetch_lifecycle_enabled or not self.ssd_promote_active()
                or not records):
            return False
        start = int(start_block)
        copied = [(int(slot), int(gen), int(block_hash))
                  for slot, gen, block_hash in records]
        key = (str(job_id), start, start + len(copied))
        with self._shadow_promote_lock:
            if key in self._shadow_promote_pending:
                return True
            self._shadow_promote_pending.add(key)
        queued = self._enqueue_shadow_promote_ranges(
            str(job_id), [(start, copied)], {key},
            agent_round=int(agent_round), predicted_need_ts=time.time(),
            source=str(source).upper())
        if not queued:
            with self._shadow_promote_lock:
                self._shadow_promote_pending.discard(key)
        return queued

    def _expire_shadow_prefetch_records_locked(self, now: float) -> None:
        expired = [
            key for key, entry in self._shadow_prefetch_records.items()
            if float(entry["deadline"]) + self._shadow_prefetch_expire_grace_s
            < now
        ]
        for key in expired:
            entry = self._shadow_prefetch_records.pop(key)
            self._drop_shadow_prefetch_hash_refs_locked(key, entry)
            self._shadow_prefetch_stats["expired_blocks"] += len(
                entry["blocks"])

    def _drop_shadow_prefetch_hash_refs_locked(self, key: tuple,
                                                entry: dict) -> None:
        hash_index = getattr(self, "_shadow_prefetch_hash_index", None)
        if hash_index is None:
            return
        for block_index, block_hash in entry.get("blocks", {}).items():
            refs = hash_index.get(int(block_hash))
            if refs is None:
                continue
            refs.discard((key[0], key[1], int(block_index)))
            if not refs:
                hash_index.pop(int(block_hash), None)

    @staticmethod
    def _shadow_evict_age_bucket(age_ms: float) -> str:
        if age_ms < 1000.0:
            return "lt1s"
        if age_ms < 3000.0:
            return "1to3s"
        if age_ms < 5000.0:
            return "3to5s"
        if age_ms < 10000.0:
            return "5to10s"
        return "ge10s"

    def _shadow_prefetch_observe_evict(self, records: list,
                                       eviction_path: str,
                                       free_after: int) -> None:
        """Attribute real CPU physical eviction to pending prefetches."""
        if not getattr(self, "_prefetch_lifecycle_enabled",
                       self._shadow_tiering_experiment) or not records:
            return
        now = time.time()
        with self._shadow_prefetch_lock:
            self._expire_shadow_prefetch_records_locked(now)
            hash_index = self._shadow_prefetch_hash_index
            stats = self._shadow_prefetch_evict_stats
            for _slot, _gen, block_hash in records:
                refs = tuple(hash_index.get(int(block_hash), ()))
                for job_id, agent_round, block_index in refs:
                    key = (str(job_id), int(agent_round))
                    entry = self._shadow_prefetch_records.get(key)
                    if entry is None:
                        continue
                    meta = entry.get("read_meta", {}).get(int(block_index))
                    if meta is None or meta.get("evicted"):
                        continue
                    meta["evicted"] = True
                    age_ms = max((now - float(meta["read_ts"])) * 1000.0,
                                 0.0)
                    need_delta_ms = (
                        float(entry.get("deadline", now)) - now) * 1000.0
                    stats["blocks"] += 1
                    stats["age_ms_sum"] += age_ms
                    stats["age_ms_min"] = (
                        age_ms if stats["age_ms_min"] is None else
                        min(float(stats["age_ms_min"]), age_ms))
                    stats["age_ms_max"] = max(
                        float(stats["age_ms_max"]), age_ms)
                    stats["need_delta_ms_sum"] += need_delta_ms
                    if need_delta_ms >= 0:
                        stats["before_need_blocks"] += 1
                    else:
                        stats["after_need_blocks"] += 1
                    if free_after >= 0:
                        stats["free_after_sum"] += int(free_after)
                        stats["free_after_min"] = (
                            int(free_after)
                            if stats["free_after_min"] is None else min(
                                int(stats["free_after_min"]), int(free_after)))
                        stats["free_after_max"] = max(
                            int(stats["free_after_max"]), int(free_after))
                    bucket = self._shadow_evict_age_bucket(age_ms)
                    stats["age_buckets"][bucket] = (
                        stats["age_buckets"].get(bucket, 0) + 1)
                    path = str(eviction_path)
                    stats["paths"][path] = stats["paths"].get(path, 0) + 1
                    source = str(meta.get("source", "UNKNOWN"))
                    stats["sources"][source] = (
                        stats["sources"].get(source, 0) + 1)
            self._log_shadow_prefetch_effectiveness_locked(now)

    def _log_shadow_prefetch_effectiveness_locked(self, now: float) -> None:
        if (not (self._shadow_trace_intents
                 or getattr(self, "_shadow_trace_evict_attr", False))
                or now - self._shadow_prefetch_last_log_ts < 30.0):
            return
        self._shadow_prefetch_last_log_ts = now
        stats = self._shadow_prefetch_stats
        logger.info(
            "shadow SSD EFFECTIVENESS read_blocks=%d "
            "matched_prompt_blocks=%d consumed_blocks=%d "
            "evicted_before_admit_blocks=%d not_required_blocks=%d "
            "mismatched_blocks=%d foreground_ssd_blocks=%d "
            "expired_blocks=%d pending=%d",
            stats["read_blocks"], stats["matched_prompt_blocks"],
            stats["consumed_blocks"],
            stats["evicted_before_admit_blocks"],
            stats["not_required_blocks"], stats["mismatched_blocks"],
            stats["foreground_ssd_blocks"], stats["expired_blocks"],
            len(self._shadow_prefetch_records))
        for source, source_stats in sorted(stats["by_source"].items()):
            prefetched_required = int(source_stats["prefetched_required_blocks"])
            required = int(source_stats["required_blocks"])
            consumed = int(source_stats["consumed_blocks"])
            foreground_ssd = int(source_stats["foreground_ssd_blocks"])
            ssd_demand = consumed + foreground_ssd
            logger.info(
                "shadow SSD EFFECTIVENESS-SOURCE source=%s read_blocks=%d "
                "required_blocks=%d prefetched_required_blocks=%d "
                "consumed_blocks=%d foreground_ssd_blocks=%d "
                "evicted_before_admit_blocks=%d survival_rate=%.6f "
                "ssd_coverage_rate=%.6f",
                source, int(source_stats["read_blocks"]), required,
                prefetched_required, consumed, foreground_ssd,
                int(source_stats["evicted_before_admit_blocks"]),
                consumed / max(prefetched_required, 1),
                consumed / max(ssd_demand, 1))
        evict = self._shadow_prefetch_evict_stats
        blocks = int(evict["blocks"])
        logger.info(
            "shadow SSD EVICT-ATTR blocks=%d avg_age_ms=%.1f "
            "min_age_ms=%.1f max_age_ms=%.1f avg_need_delta_ms=%.1f "
            "before_need_blocks=%d after_need_blocks=%d "
            "avg_free_after=%.1f min_free_after=%s max_free_after=%d "
            "age_buckets=%s paths=%s sources=%s",
            blocks,
            float(evict["age_ms_sum"]) / max(blocks, 1),
            float(evict["age_ms_min"] or 0.0),
            float(evict["age_ms_max"]),
            float(evict["need_delta_ms_sum"]) / max(blocks, 1),
            int(evict["before_need_blocks"]),
            int(evict["after_need_blocks"]),
            float(evict["free_after_sum"]) / max(blocks, 1),
            evict["free_after_min"], int(evict["free_after_max"]),
            dict(sorted(evict["age_buckets"].items())),
            dict(sorted(evict["paths"].items())),
            dict(sorted(evict["sources"].items())))
        logger.info(
            "shadow SSD EVICT-OUTCOME physically_evicted_and_missing=%d "
            "physically_evicted_then_reloaded=%d "
            "missing_without_observed_evict=%d",
            int(evict.get("confirmed_missing_at_admit_blocks", 0)),
            int(evict.get("reloaded_before_admit_blocks", 0)),
            int(evict.get("missing_without_observed_evict_blocks", 0)))
        with self._shadow_cpu_pin_lock:
            pin_current = int(self._shadow_cpu_pinned_blocks)
            pin_stats = dict(self._shadow_cpu_pin_stats)
        logger.info(
            "shadow SSD CPU-PIN current=%d limit=%d stats=%s",
            pin_current, self._shadow_cpu_pin_limit(), pin_stats)
        logger.info(
            "shadow SSD INTENT-FUNNEL stats=%s",
            dict(sorted(getattr(self, "_shadow_intent_stats", {}).items())))

    def _record_shadow_prefetch_read(
            self, job_id: str, agent_round: int, chunk_start: int,
            chunk_records: list, read_positions: list[int],
            predicted_need_ts: float, source: str) -> None:
        if not read_positions:
            return
        now = time.time()
        key = (str(job_id), int(agent_round))
        with self._shadow_prefetch_lock:
            self._expire_shadow_prefetch_records_locked(now)
            entry = self._shadow_prefetch_records.setdefault(key, {
                "blocks": {},
                "read_meta": {},
                "deadline": float(predicted_need_ts or now),
                "sources": set(),
            })
            entry["deadline"] = max(
                float(entry["deadline"]), float(predicted_need_ts or now))
            entry["sources"].add(str(source))
            read_meta = entry.setdefault("read_meta", {})
            for position in read_positions:
                pos = int(position)
                if 0 <= pos < len(chunk_records):
                    block_index = int(chunk_start) + pos
                    block_hash = int(chunk_records[pos][2])
                    old_hash = entry["blocks"].get(block_index)
                    if old_hash is not None and int(old_hash) != block_hash:
                        refs = self._shadow_prefetch_hash_index.get(
                            int(old_hash))
                        if refs is not None:
                            refs.discard((key[0], key[1], block_index))
                            if not refs:
                                self._shadow_prefetch_hash_index.pop(
                                    int(old_hash), None)
                    entry["blocks"][block_index] = block_hash
                    read_meta[block_index] = {
                        "read_ts": now,
                        "evicted": False,
                        "source": str(source),
                    }
                    self._shadow_prefetch_hash_index.setdefault(
                        block_hash, set()).add(
                            (key[0], key[1], block_index))
            self._shadow_prefetch_stats["read_blocks"] += len(read_positions)
            by_source = self._shadow_prefetch_stats.setdefault("by_source", {})
            source_stats = by_source.setdefault(
                str(source), {"read_blocks": 0, "required_blocks": 0,
                              "prefetched_required_blocks": 0,
                              "consumed_blocks": 0,
                              "evicted_before_admit_blocks": 0,
                              "foreground_ssd_blocks": 0})
            source_stats["read_blocks"] += len(read_positions)
            self._log_shadow_prefetch_effectiveness_locked(now)

    def shadow_prefetch_observe_admit(
            self, job_id: str, agent_round: int, prompt_hashes: list[int],
            load_start_block: int, load_blocks: int,
            foreground_ssd_blocks: int = 0) -> dict:
        """Measure prefetch survival and residual foreground SSD demand.

        ``load_blocks`` is the complete external load span and can include
        blocks already resident in CPU. It is diagnostic only. Coverage uses
        consumed prefetch blocks plus the SSD blocks still promoted foreground.
        """
        now = time.time()
        key = (str(job_id), int(agent_round))
        with self._shadow_prefetch_lock:
            self._expire_shadow_prefetch_records_locked(now)
            entry = self._shadow_prefetch_records.pop(key, None)
            if entry is not None:
                self._drop_shadow_prefetch_hash_refs_locked(key, entry)
        if not entry:
            return {}

        actual = [int(value) for value in prompt_hashes]
        load_start = max(int(load_start_block), 0)
        load_end = load_start + max(int(load_blocks), 0)
        matching_required = []
        matching_required_was_evicted = []
        matched_prompt = not_required = mismatched = 0
        for block_index, block_hash in entry["blocks"].items():
            matches = (0 <= int(block_index) < len(actual)
                       and actual[int(block_index)] == int(block_hash))
            if not matches:
                mismatched += 1
                continue
            matched_prompt += 1
            if load_start <= int(block_index) < load_end:
                matching_required.append(int(block_hash))
                meta = entry.get("read_meta", {}).get(int(block_index), {})
                matching_required_was_evicted.append(
                    bool(meta.get("evicted", False)))
            else:
                not_required += 1

        missing = []
        if matching_required and self._lru_store is not None:
            missing = self._lru_store.missing_hash_mask(matching_required)
        elif matching_required:
            missing = [True] * len(matching_required)
        consumed = sum(not value for value in missing)
        evicted = len(matching_required) - consumed
        confirmed_missing = sum(
            bool(is_missing) and was_evicted
            for is_missing, was_evicted in zip(
                missing, matching_required_was_evicted))
        reloaded = sum(
            not bool(is_missing) and was_evicted
            for is_missing, was_evicted in zip(
                missing, matching_required_was_evicted))
        missing_unobserved = max(evicted - confirmed_missing, 0)
        with self._shadow_prefetch_lock:
            stats = self._shadow_prefetch_stats
            stats["matched_prompt_blocks"] += matched_prompt
            stats["consumed_blocks"] += consumed
            stats["evicted_before_admit_blocks"] += evicted
            stats["not_required_blocks"] += not_required
            stats["mismatched_blocks"] += mismatched
            stats["foreground_ssd_blocks"] = stats.get(
                "foreground_ssd_blocks", 0) + max(
                int(foreground_ssd_blocks), 0)
            sources = entry.get("sources", {"UNKNOWN"})
            source = sorted(str(value) for value in sources)[0]
            by_source = stats.setdefault("by_source", {})
            source_stats = by_source.setdefault(
                source, {"read_blocks": 0, "required_blocks": 0,
                         "prefetched_required_blocks": 0,
                         "consumed_blocks": 0,
                         "evicted_before_admit_blocks": 0,
                         "foreground_ssd_blocks": 0})
            source_stats["required_blocks"] += max(load_end - load_start, 0)
            source_stats["prefetched_required_blocks"] += len(
                matching_required)
            source_stats["consumed_blocks"] += consumed
            source_stats["evicted_before_admit_blocks"] += evicted
            source_stats["foreground_ssd_blocks"] += max(
                int(foreground_ssd_blocks), 0)
            evict_stats = getattr(
                self, "_shadow_prefetch_evict_stats", None)
            if evict_stats is not None:
                evict_stats["confirmed_missing_at_admit_blocks"] = int(
                    evict_stats.get(
                        "confirmed_missing_at_admit_blocks", 0)) + (
                            confirmed_missing)
                evict_stats["reloaded_before_admit_blocks"] = int(
                    evict_stats.get("reloaded_before_admit_blocks", 0)
                ) + reloaded
                evict_stats["missing_without_observed_evict_blocks"] = int(
                    evict_stats.get(
                        "missing_without_observed_evict_blocks", 0)) + (
                            missing_unobserved)
            self._log_shadow_prefetch_effectiveness_locked(now)
        return {
            "prefetched_blocks": len(entry["blocks"]),
            "matched_prompt_blocks": matched_prompt,
            "consumed_blocks": consumed,
            "evicted_before_admit_blocks": evicted,
            "not_required_blocks": not_required,
            "mismatched_blocks": mismatched,
        }

    def _canonical_shadow_ssd_ranges(self, job_id: str,
                                     max_blocks: int) -> list:
        """Resolve accumulated SSD snapshots into current disjoint ranges.

        SSD job directories retain overlapping incremental snapshots across
        rounds. The manifest boundary identifies committed data and file mtime
        identifies the latest record for a block coordinate. Content hashes
        and generations remain authoritative when the transfer later pins the
        selected records.
        """
        from .arena_slot_file import read_slot_file_v2

        store = self._ssd_lookup_store
        if store is None:
            return []
        incs = list(store._list_incs(str(job_id)))
        if not incs:
            return []
        manifest = None
        try:
            manifest = store._read_manifest(str(job_id))
        except Exception:
            pass
        committed = (int(manifest.get("total_blocks", 0))
                     if manifest else max(int(end) for _start, end, _ in incs))
        limit = max(int(max_blocks), 0)
        boundary = min(committed, limit) if limit else committed
        if boundary <= 0:
            return []

        candidates = []
        for start, end, path in incs:
            start, end = int(start), int(end)
            # An increment beyond manifest.total_blocks has not committed yet.
            if end <= start or end > committed or start >= boundary:
                continue
            slot_file = read_slot_file_v2(path)
            if slot_file is None or len(slot_file.records) != end - start:
                continue
            try:
                mtime_ns = os.stat(path).st_mtime_ns
            except OSError:
                mtime_ns = 0
            candidates.append((mtime_ns, str(path), start, end,
                               list(slot_file.records)))

        # Later committed snapshots overwrite older records for the same
        # logical block, including a mutable partial tail from an older round.
        records_by_block = {}
        for _mtime, _path, start, end, records in sorted(candidates):
            take_end = min(end, boundary)
            for block in range(start, take_end):
                records_by_block[block] = records[block - start]
        if not records_by_block:
            return []

        ranges = []
        for block in sorted(records_by_block):
            record = records_by_block[block]
            if ranges and ranges[-1][0] + len(ranges[-1][1]) == block:
                ranges[-1][1].append(record)
            else:
                ranges.append([block, [record]])
        return ranges

    def _missing_shadow_ssd_ranges(self, ranges: list) -> list:
        """Drop hashes already resident in CPU and preserve coordinate gaps."""
        store = getattr(self, "_lru_store", None)
        if store is None or not hasattr(store, "missing_hash_mask"):
            return ranges
        missing_ranges = []
        for start, records in ranges:
            mask = store.missing_hash_mask([int(record[2])
                                            for record in records])
            for offset, (record, missing) in enumerate(zip(records, mask)):
                if not missing:
                    continue
                block = int(start) + offset
                if (missing_ranges
                        and missing_ranges[-1][0]
                        + len(missing_ranges[-1][1]) == block):
                    missing_ranges[-1][1].append(record)
                else:
                    missing_ranges.append([block, [record]])
        return missing_ranges

    def enqueue_job_ssd_promote(self, job_id: str,
                                max_blocks: int = 0, *,
                                agent_round: int = 0,
                                predicted_need_ts: float = 0.0) -> bool:
        """Promote a hinted job's historical SSD prefix before it is waiting.

        This intentionally uses only the job-owned SSD slot manifest. The real
        request still performs content-hash and generation validation later;
        a divergent or stale hint can waste I/O but cannot supply incorrect KV.
        """
        if not self._shadow_tiering_experiment or not self.ssd_promote_active():
            return False
        if not hasattr(self, "_shadow_promote_lock"):
            self._shadow_promote_lock = threading.Lock()
        if not hasattr(self, "_shadow_promote_pending"):
            self._shadow_promote_pending = set()
        if not hasattr(self, "_shadow_exact_rounds"):
            self._shadow_exact_rounds = {}
        renewed = self._renew_shadow_cpu_pins(
            job_id, agent_round, predicted_need_ts, "MANIFEST")
        exact_pin = renewed > 0 and self._has_shadow_hash_pin(
            job_id, agent_round)
        with self._shadow_promote_lock:
            self._expire_shadow_exact_rounds_locked(time.time())
            if exact_pin:
                self._shadow_exact_rounds[(str(job_id), int(agent_round))] = (
                    max(float(predicted_need_ts), time.time())
                    + float(getattr(
                        self, "_shadow_cpu_pin_grace_s", 1.0)))
            if (str(job_id), int(agent_round)) in self._shadow_exact_rounds:
                self._promote_enqueue_tls.last_reason = "EXACT_SUPERSEDED"
                self._shadow_intent_note("manifest_exact_superseded")
                return True
        self._ensure_ssd_lookup_store()
        store = self._ssd_lookup_store
        if store is None:
            return False
        try:
            ranges = self._canonical_shadow_ssd_ranges(
                str(job_id), int(max_blocks))
            if not ranges:
                self._shadow_intent_note("manifest_no_ssd_records")
                if (self._shadow_trace_intents
                        and self._shadow_trace_lifecycle_verbose):
                    logger.info(
                        "shadow SSD lifecycle state=NO_SSD_RECORDS job=%s "
                        "round=%d", str(job_id), int(agent_round))
                return False
            canonical_blocks = sum(len(records) for _start, records in ranges)
            ranges = self._missing_shadow_ssd_ranges(ranges)
            if not ranges:
                self._shadow_intent_note("manifest_already_cpu")
                if (self._shadow_trace_intents
                        and self._shadow_trace_lifecycle_verbose):
                    logger.info(
                        "shadow SSD lifecycle state=ALREADY_CPU_RESIDENT "
                        "job=%s round=%d canonical_blocks=%d",
                        str(job_id), int(agent_round), canonical_blocks)
                return True

            # A proxy retry or a Stage-2 refresh can publish the same intent
            # while the first transfer is still queued. Suppress only that
            # in-flight duplicate; a later request may retry after failure.
            if not hasattr(self, "_shadow_promote_lock"):
                self._shadow_promote_lock = threading.Lock()
                self._shadow_promote_pending = set()
            with self._shadow_promote_lock:
                fresh = [item for item in ranges
                         if (str(job_id), int(item[0]),
                             int(item[0]) + len(item[1]))
                         not in self._shadow_promote_pending]
                if not fresh:
                    if (self._shadow_trace_intents
                            and self._shadow_trace_lifecycle_verbose):
                        logger.info(
                            "shadow SSD lifecycle state=INFLIGHT_DEDUP "
                            "job=%s round=%d", str(job_id),
                            int(agent_round))
                    return True
                fresh_keys = {
                    (str(job_id), int(start), int(start) + len(records))
                    for start, records in fresh
                }
                self._shadow_promote_pending.update(fresh_keys)
            queued = self._enqueue_shadow_promote_ranges(
                str(job_id), fresh, fresh_keys,
                agent_round=agent_round,
                predicted_need_ts=predicted_need_ts, source="MANIFEST")
            self._shadow_intent_note(
                "manifest_queued" if queued else "manifest_queue_drop")
            if not queued:
                with self._shadow_promote_lock:
                    self._shadow_promote_pending.difference_update(fresh_keys)
            if (self._shadow_trace_intents
                    and (queued or self._shadow_trace_lifecycle_verbose)):
                state = ("QUEUED" if queued else getattr(
                    self._promote_enqueue_tls, "last_reason", "QUEUE_FULL"))
                logger.info(
                    "shadow SSD lifecycle state=%s job=%s round=%d "
                    "ranges=%s blocks=%d need_in_ms=%.1f",
                    state, str(job_id),
                    int(agent_round),
                    [(int(start), int(start) + len(records))
                     for start, records in fresh],
                    sum(len(records) for _start, records in fresh),
                    (float(predicted_need_ts) - time.time()) * 1000.0)
            return queued
        except Exception as e:
            logger.warning("shadow hinted SSD promote failed job=%s: %s",
                           str(job_id)[:32], e)
            return False

    def enqueue_hashed_ssd_promote(
            self, job_id: str, block_hashes: list[int], *,
            agent_round: int = 0, predicted_need_ts: float = 0.0) -> bool:
        """Promote the exact SSD suffix identified by a tokenized prompt.

        Both CPU and SSD tables are re-probed on the producer worker.  The
        sidecar's result is only a timing hint; slot/generation validation here
        remains authoritative and a stale hint fails closed.
        """
        if (not self._shadow_tiering_experiment or not block_hashes
                or not self.ssd_promote_active()):
            return False
        if not hasattr(self, "_shadow_promote_lock"):
            self._shadow_promote_lock = threading.Lock()
        if not hasattr(self, "_shadow_promote_pending"):
            self._shadow_promote_pending = set()
        if not hasattr(self, "_shadow_exact_rounds"):
            self._shadow_exact_rounds = {}
        renewed = self._renew_shadow_cpu_pins(
            job_id, agent_round, predicted_need_ts, "HASH")
        with self._shadow_promote_lock:
            now = time.time()
            self._expire_shadow_exact_rounds_locked(now)
            self._shadow_exact_rounds[(str(job_id), int(agent_round))] = (
                max(float(predicted_need_ts), now)
                + float(getattr(self, "_shadow_cpu_pin_grace_s", 1.0)))
        self._ensure_lookup_store()
        self._ensure_ssd_lookup_store()
        if self._ssd_lookup_store is None:
            return False
        hashes = [int(value) for value in block_hashes]
        cpu_end = 0
        cpu_slot_gen = []
        if self._lru_store is not None:
            result = self._lru_store.resolve_range_hashed(hashes, 0)
            if result is not None:
                cpu_end = min(int(result[0]), len(hashes))
                cpu_slot_gen = [
                    (int(record[0]), int(record[1]))
                    for record in list(result[1])[:cpu_end]
                ]
        cpu_protected = renewed > 0
        if cpu_slot_gen:
            with self._shadow_cpu_pin_lock:
                pinned_before = sum(
                    int(entry["blocks"])
                    for entry in self._shadow_cpu_pins
                    if (entry["job_id"] == str(job_id)
                        and int(entry["agent_round"]) == int(agent_round)))
            cpu_protected = self._pin_shadow_cpu_result(
                str(job_id), int(agent_round), cpu_slot_gen,
                float(predicted_need_ts), "HASH") or cpu_protected
            with self._shadow_cpu_pin_lock:
                pinned_after = sum(
                    int(entry["blocks"])
                    for entry in self._shadow_cpu_pins
                    if (entry["job_id"] == str(job_id)
                        and int(entry["agent_round"]) == int(agent_round)))
            if pinned_after > pinned_before:
                self._shadow_intent_note(
                    "hash_cpu_pin_blocks", pinned_after - pinned_before)
            elif not cpu_protected:
                self._shadow_intent_note(
                    "hash_cpu_pin_failed", len(cpu_slot_gen))
        if cpu_end >= len(hashes):
            self._shadow_intent_note("hash_already_cpu")
            if (self._shadow_trace_intents
                    and self._shadow_trace_lifecycle_verbose):
                logger.info(
                    "shadow SSD lifecycle state=ALREADY_CPU_RESIDENT "
                    "source=HASH job=%s round=%d canonical_blocks=%d",
                    str(job_id), int(agent_round), len(hashes))
            return True
        result = self._ssd_lookup_store.resolve_range_hashed(
            hashes[cpu_end:], cpu_end)
        if result is None or not result[1]:
            self._shadow_intent_note("hash_no_ssd_records")
            if (self._shadow_trace_intents
                    and self._shadow_trace_lifecycle_verbose):
                logger.info(
                    "shadow SSD lifecycle state=NO_SSD_RECORDS source=HASH "
                    "job=%s round=%d start=%d", str(job_id),
                    int(agent_round), cpu_end)
            return cpu_protected
        ranges = self._missing_shadow_ssd_ranges(
            [[cpu_end, list(result[1])]])
        if not ranges:
            self._shadow_intent_note("hash_already_cpu_after_probe")
            return True
        if not hasattr(self, "_shadow_promote_lock"):
            self._shadow_promote_lock = threading.Lock()
            self._shadow_promote_pending = set()
        with self._shadow_promote_lock:
            fresh = [item for item in ranges
                     if (str(job_id), int(item[0]),
                         int(item[0]) + len(item[1]))
                     not in self._shadow_promote_pending]
            if not fresh:
                return True
            fresh_keys = {
                (str(job_id), int(start), int(start) + len(records))
                for start, records in fresh
            }
            self._shadow_promote_pending.update(fresh_keys)
        queued = self._enqueue_shadow_promote_ranges(
            str(job_id), fresh, fresh_keys, agent_round=agent_round,
            predicted_need_ts=predicted_need_ts, source="HASH")
        self._shadow_intent_note(
            "hash_queued" if queued else "hash_queue_drop")
        if not queued:
            with self._shadow_promote_lock:
                self._shadow_promote_pending.difference_update(fresh_keys)
        if (self._shadow_trace_intents
                and (queued or self._shadow_trace_lifecycle_verbose)):
            state = ("QUEUED" if queued else getattr(
                self._promote_enqueue_tls, "last_reason", "QUEUE_FULL"))
            logger.info(
                "shadow SSD lifecycle state=%s job=%s round=%d source=HASH "
                "ranges=%s blocks=%d need_in_ms=%.1f",
                state, str(job_id),
                int(agent_round),
                [(int(start), int(start) + len(records))
                 for start, records in fresh],
                sum(len(records) for _start, records in fresh),
                (float(predicted_need_ts) - time.time()) * 1000.0)
        return queued

    def _promote_loop(self) -> None:
        while not self._promote_stop:
            self._expire_shadow_cpu_pins()
            try:
                _priority, _seq, item = self._promote_q.get(timeout=1.0)
            except queue.Empty:
                continue
            if item is None:
                return
            if len(item) == 7 and item[0] == "shadow_ranges":
                (_kind, job_id, ranges, pending_keys, agent_round,
                 predicted_need_ts, source) = item
                started = time.time()
                actual_read_ranges = 0
                actual_read_blocks = 0
                completed_chunks = 0
                resident_chunks = 0
                failed_ranges = 0
                failure_reasons: dict[str, int] = {}
                try:
                    # Queue residency must not pin an entire SSD job. Slot/gen
                    # validation is authoritative; protect the short active
                    # transfer window only.
                    self.ssd_mark_inflight(job_id)
                    if source == "HASH":
                        self._prepare_shadow_exact_capacity(
                            job_id, ranges, predicted_need_ts)
                        exact_retry_deadline = (
                            time.monotonic()
                            + min(self._shadow_exact_retry_window_s,
                                  max(float(predicted_need_ts) - time.time(),
                                      0.0)))
                    else:
                        exact_retry_deadline = 0.0
                    for start_block, records in ranges:
                        if source == "MANIFEST":
                            if self._shadow_exact_work_waiting():
                                remaining = ((len(records)
                                              + self._shadow_promote_chunk_blocks
                                              - 1)
                                             // self._shadow_promote_chunk_blocks)
                                failure_reasons["exact_priority"] = (
                                    failure_reasons.get(
                                        "exact_priority", 0) + remaining)
                                failed_ranges += remaining
                                continue
                            with self._shadow_promote_lock:
                                superseded = ((str(job_id), int(agent_round))
                                              in self._shadow_exact_rounds)
                            if superseded:
                                failure_reasons["exact_superseded"] = (
                                    failure_reasons.get(
                                        "exact_superseded", 0) + 1)
                                failed_ranges += 1
                                continue
                        chunk = self._shadow_promote_chunk_blocks
                        for offset in range(0, len(records), chunk):
                            if source == "MANIFEST":
                                if self._shadow_exact_work_waiting():
                                    remaining = ((len(records) - offset
                                                  + chunk - 1) // chunk)
                                    failed_ranges += remaining
                                    failure_reasons["exact_priority"] = (
                                        failure_reasons.get(
                                            "exact_priority", 0) + remaining)
                                    break
                                with self._shadow_promote_lock:
                                    superseded = (
                                        (str(job_id), int(agent_round))
                                        in self._shadow_exact_rounds)
                                if superseded:
                                    remaining = ((len(records) - offset
                                                  + chunk - 1) // chunk)
                                    failed_ranges += remaining
                                    failure_reasons["exact_superseded"] = (
                                        failure_reasons.get(
                                            "exact_superseded", 0)
                                        + remaining)
                                    break
                            chunk_start = int(start_block) + offset
                            chunk_records = records[offset:offset + chunk]
                            result = None
                            last_reason = ""
                            retry_deadline = (
                                exact_retry_deadline if source == "HASH" else
                                time.monotonic() + min(
                                    self._shadow_promote_retry_window_s,
                                    max(float(predicted_need_ts) - time.time(),
                                        0.0)))
                            while True:
                                if not self._shadow_cpu_pin_capacity_available(
                                        len(chunk_records)):
                                    last_reason = "pin_budget"
                                    break
                                try:
                                    result = self.promote_from_ssd(
                                        job_id, chunk_start, chunk_records,
                                        clear_inflight=False,
                                        speculative=True,
                                        speculative_source=source)
                                except Exception as e:  # pragma: no cover
                                    last_reason = "exception"
                                    logger.warning(
                                        "shadow SSD range failed job=%s "
                                        "[%d,%d): %s", str(job_id)[:32],
                                        chunk_start,
                                        chunk_start + len(chunk_records), e)
                                    break
                                last_reason = str(getattr(
                                    self._promote_tls, "last_reason", ""))
                                if result is not None:
                                    if not self._pin_shadow_cpu_result(
                                            job_id, agent_round, result,
                                            predicted_need_ts, source):
                                        last_reason = "pin_failed"
                                        result = None
                                    break
                                retry_reasons = {
                                    "cpu_pressure", "foreground_busy"}
                                if source == "HASH":
                                    retry_reasons.add("cpu_write_failed")
                                if last_reason not in retry_reasons:
                                    break
                                if time.monotonic() >= retry_deadline:
                                    break
                                time.sleep(self._shadow_promote_retry_interval_s)
                            if result is None:
                                failed_ranges += 1
                                key = last_reason or "unknown"
                                failure_reasons[key] = (
                                    failure_reasons.get(key, 0) + 1)
                                continue
                            completed_chunks += 1
                            timing = dict(getattr(
                                self._promote_tls, "last_timing", {}))
                            read_blocks = int(timing.get(
                                "ssd_read_blocks", 0))
                            if read_blocks > 0:
                                self._record_shadow_prefetch_read(
                                    job_id, agent_round, chunk_start,
                                    chunk_records, list(timing.get(
                                        "ssd_read_positions", [])),
                                    predicted_need_ts, source)
                                actual_read_ranges += 1
                                actual_read_blocks += read_blocks
                            else:
                                resident_chunks += 1
                            # Give the engine thread a chance to take the
                            # landing lock between bounded background chunks.
                            time.sleep(0.001)
                finally:
                    self.ssd_clear_inflight(job_id)
                    with self._shadow_promote_lock:
                        self._shadow_promote_pending.difference_update(
                            pending_keys)
                        if source == "HASH":
                            self._shadow_exact_pending_tasks = max(
                                self._shadow_exact_pending_tasks - 1, 0)
                    if self._shadow_trace_intents:
                        logger.info(
                            "shadow SSD lifecycle state=FINISHED job=%s "
                            "round=%d ranges=%d blocks=%d read_ranges=%d "
                            "read_blocks=%d completed_chunks=%d "
                            "resident_chunks=%d failed_chunks=%d "
                            "elapsed_ms=%.1f need_delta_ms=%.1f",
                            str(job_id), int(agent_round), len(ranges),
                            sum(len(records) for _start, records in ranges),
                            actual_read_ranges, actual_read_blocks,
                            completed_chunks, resident_chunks, failed_ranges,
                            (time.time() - started) * 1000.0,
                            (float(predicted_need_ts) - time.time()) * 1000.0)
                        if failure_reasons:
                            logger.info(
                                "shadow SSD lifecycle "
                                "state=TRANSFER_DROP job=%s round=%d "
                                "source=%s failed_chunks=%d reasons=%s",
                                str(job_id), int(agent_round), source,
                                failed_ranges, failure_reasons)
                continue
            job_id, start_block, records = item
            try:
                self.promote_from_ssd(
                    job_id, start_block, records,
                    speculative=self._shadow_tiering_experiment)
            except Exception as e:  # pragma: no cover
                logger.warning("bg promote failed job=%s: %s",
                               str(job_id)[:32], e)

    def promote_from_ssd(self, job_id: str, start_block: int,
                         records: list,
                         clear_inflight: bool = True,
                         speculative: bool = False,
                         speculative_source: str = "") -> Optional[list]:
        """worker 侧 (引擎线程, admit 后同步): SSD 段搬回 CPU.

        records: [(ssd_slot, gen, hash), ...]. 返回逐块 (cpu_slot, gen)
        或 None (整段失败 -> 调用方走现有 fail-closed, error 级报警).
        卡引擎时长 = pread, 上限已由 claim 期 MAX_MB 保证. 完成后清
        SSD inflight."""
        if self._ssd_tier is None or self._lru_store is None:
            return None
        _t0 = time.time()
        _last_warn = _t0
        sg = None
        reason = ""
        self._promote_tls.last_reason = ""
        self._promote_tls.last_timing = {}
        promote_timing = {}
        landing_wait_s = 0.0
        speculative_source = str(speculative_source).upper()
        exact_speculative = speculative and speculative_source == "HASH"
        while True:
            if self._promote_stop:
                reason = "shutdown"
                break
            try:
                hashes = [int(r[2]) for r in records]
                n_miss = self._lru_store.count_missing_hashes(hashes)
            except Exception:
                n_miss = len(records)
            if n_miss > 0:
                wait_started = time.perf_counter()
                acquired = self._acquire_landing_op(speculative)
                if not acquired:
                    reason = "foreground_busy"
                    break
                try:
                    survival_rejected = False
                    if speculative and speculative_source == "MANIFEST":
                        survival_reserve = (
                            self._manifest_survival_reserve_slots())
                        try:
                            free_now = int(self._lru_store._allocator.
                                           count_free_accurate())
                        except Exception:
                            free_now = -1
                        # Do not evict useful CPU KV merely to land an early,
                        # lower-confidence prediction. A future exact HASH hint
                        # or the unchanged foreground path may still promote it.
                        if (free_now < 0
                                or free_now < n_miss + survival_reserve):
                            reason = "survival_pressure"
                            survival_rejected = True
                            ok_space = False
                        else:
                            ok_space = self._ensure_cpu_landing_space(
                                n_miss, str(job_id), "ssd_promote_manifest",
                                timeout_s=self._shadow_promote_space_timeout_s,
                                preserve_reserve=True)
                    else:
                        ok_space = self._ensure_cpu_landing_space(
                            n_miss, str(job_id), "ssd_promote",
                            timeout_s=(self._shadow_promote_space_timeout_s
                                       if speculative else 0.10),
                            preserve_reserve=(speculative
                                              and not exact_speculative),
                            reclaim_shadow_pins=not exact_speculative,
                            evict_budget_ms=(
                                self._shadow_exact_evict_budget_ms
                                if exact_speculative else None),
                            min_evict_batch=(
                                int(getattr(
                                    self, "_shadow_promote_chunk_blocks", 32))
                                if exact_speculative else None))
                    landing_wait_s += time.perf_counter() - wait_started
                    if ok_space:
                        sg = self._ssd_tier.promote_inc(
                            self._lru_store, str(job_id), int(start_block),
                            int(start_block) + len(records), list(records),
                            touch_lru=not speculative)
                        promote_timing = dict(getattr(
                            self._ssd_tier, "_last_promote_timing", {}))
                finally:
                    self._landing_op_lock.release()
                if not ok_space:
                    if not survival_rejected:
                        reason = ("cpu_pressure" if speculative
                                  else "cpu_write_failed")
                    if speculative or not self._ssd_promote_blocking:
                        break
                    time.sleep(max(self._ssd_promote_retry_s, 0.001))
                    continue
            else:
                sg = self._ssd_tier.promote_inc(
                    self._lru_store, str(job_id), int(start_block),
                    int(start_block) + len(records), list(records),
                    touch_lru=not speculative)
                promote_timing = dict(getattr(
                    self._ssd_tier, "_last_promote_timing", {}))
            reason = getattr(self._ssd_tier, "_last_promote_fail_reason", "")
            if sg is not None:
                if clear_inflight:
                    self.ssd_clear_inflight(job_id)
                break
            # SSD pin failure means the SSD record itself is stale/lost. CPU
            # landing-space failure is baseline back-pressure and should wait.
            if (speculative or not self._ssd_promote_blocking
                    or reason in ("ssd_pin_failed", "bad_records",
                                  "not_ready")):
                if reason != "cpu_write_failed":
                    if clear_inflight:
                        self.ssd_clear_inflight(job_id)
                break
            now = time.time()
            if now - _last_warn >= self._ssd_promote_warn_s:
                _last_warn = now
                try:
                    free = self._lru_store._allocator.count_free_accurate()
                except Exception:
                    free = -1
                logger.warning(
                    "round-kv PROMOTE waiting job=%s [%d,%d) blocks=%d "
                    "reason=%s cpu_free=%s reserve=%d waited_ms=%.0f",
                    str(job_id)[:32], start_block,
                    start_block + len(records), len(records), reason,
                    free, self._landing_reserve_slots(),
                    (now - _t0) * 1000.0)
            time.sleep(max(self._ssd_promote_retry_s, 0.001))
        _ms = (time.time() - _t0) * 1000.0
        self._promote_tls.last_reason = reason
        self._promote_tls.last_timing = promote_timing
        self._stat_promote_ms += _ms
        if sg is not None:
            self._stat_promote_ok += 1
            self._stat_promote_blocks += len(records)
            timing = promote_timing
            ssd_read_ms = float(timing.get("ssd_read_ms", 0.0))
            ssd_read_blocks = int(timing.get("ssd_read_blocks", 0))
            cpu_write_ms = float(timing.get("cpu_write_ms", 0.0))
            if (not speculative
                    or getattr(self, "_shadow_trace_promote_chunks", False)):
                logger.info(
                    "round-kv PROMOTE ok job=%s [%d,%d) blocks=%d ms=%.0f "
                    "landing_wait_ms=%.1f ssd_read_ms=%.1f "
                    "ssd_read_blocks=%d cpu_write_ms=%.1f "
                    "(SSD->CPU)",
                    str(job_id)[:32], start_block,
                    start_block + len(records), len(records), _ms,
                    landing_wait_s * 1000.0, ssd_read_ms, ssd_read_blocks,
                    cpu_write_ms)
        elif not speculative:
            self._stat_promote_fail += 1
            logger.error(
                "round-kv PROMOTE FAILED job=%s [%d,%d) blocks=%d ms=%.0f "
                "reason=%s — 该请求本段 gap 将不被填充; ssd_pin_failed 才代表 "
                "SSD 记录陈旧/丢失, cpu_write_failed 代表 CPU landing-space 背压",
                str(job_id)[:32], start_block,
                start_block + len(records), len(records), _ms, reason)
        return sg

    def lookup(self, job_id: str, cur_token_ids: list) -> Optional[tuple]:
        """Return (matched_tokens, matched_blocks) for the longest
        block-aligned prefix of `cur_token_ids` covered by the stored
        increments of `job_id`, else None.  Cheap: reads only the
        manifest JSON, not the KV blobs."""
        # ★ scheduler 侧 lazy 开只读表 (同 lookup_resolve), 否则 _lru_store=None 会
        # 落到读 manifest token_ids 的 fallback —— content_addr 下 token_ids 已不存
        # (空) → 永远 None → ARENA_SINK/recovery admit 全 miss → 退回 NCCL (回归).
        # ensure 后走 _lookup_lru → lru_store.lookup → content_addr 时哈希表 resolve.
        self._ensure_lookup_store()
        # Stage 2 LRU dispatch
        if self._lru_store is not None:
            return self._lookup_lru(job_id, cur_token_ids)
        m = self._read_manifest(job_id)
        if not m:
            return None
        stored = m.get("token_ids") or []
        if not stored:
            return None
        n = min(len(stored), len(cur_token_ids))
        lcp = 0
        for i in range(n):
            if stored[i] != cur_token_ids[i]:
                break
            lcp += 1
        matched_blocks = align_blocks(lcp, self.block_size)
        if matched_blocks <= 0:
            return None
        # cap by what is actually stored
        matched_blocks = min(matched_blocks, int(m.get("total_blocks", 0)))
        if matched_blocks <= 0:
            return None
        # ARENA: cap to the longest prefix whose increments are still resident
        # (not overwritten by the ring).  This keeps the connector from asking
        # to load an evicted block — it'll just recompute past valid_end.
        if self._arena and self._arena_mapped and self._hdr is not None:
            valid_end = self._arena_valid_prefix_blocks(job_id)
            matched_blocks = min(matched_blocks, valid_end)
            if matched_blocks <= 0:
                return None
        return matched_blocks * self.block_size, matched_blocks

    def probe_block_reason(self, job_id: str, prompt_token_ids: list,
                           block_idx: int):
        """★ 诊断: 委托 LruArenaStore.probe_block_reason (lookup 断因)。"""
        self._ensure_lookup_store()
        if self._lru_store is None:
            return None
        try:
            return self._lru_store.probe_block_reason(
                str(job_id), list(prompt_token_ids), int(block_idx))
        except Exception as e:  # pragma: no cover
            return {"ht_reason": "probe_error", "err": str(e)[:60]}

    def _arena_valid_prefix_blocks(self, job_id: str) -> int:
        """Longest contiguous-from-0 block prefix of `job_id` whose backing
        slots are still valid in the ring (bump_base >= next_slot - num_slots).
        Reads only the tiny inc_*.slot files + the shared counter."""
        try:
            next_slot = int(self._hdr[0])
        except Exception:
            return 0
        oldest = next_slot - self._num_slots
        valid_end = 0
        for (s, e, path) in self._list_increments(job_id):
            if s != valid_end:
                break                            # gap in coverage
            if not path.endswith(".slot"):
                break                            # non-arena chunk
            base = self._read_slot_index_cached(path)
            if base is None or base < oldest:
                break                            # evicted / missing
            valid_end = e
        return valid_end

    # ------------------------------------------------------------------
    # LOAD (prefill, worker forward thread, before compute)
    # ------------------------------------------------------------------

    def _list_increments(self, job_id) -> list:
        """Return sorted [(start, end, path)] of a job's increment files.
        TTL-cached per job (C): decode bumps the dir mtime every round so an
        mtime cache never hits; within `_inc_ttl` seconds reuse the cached list
        (a load wave then does at most one listdir per job)."""
        now = time.monotonic()
        c = self._inc_cache.get(job_id)
        if c is not None and (now - c[0]) < self._inc_ttl:
            return c[1]
        d = self._job_dir(job_id)
        out = []
        try:
            names = os.listdir(d)
        except OSError:
            self._inc_cache[job_id] = (now, out)
            return out
        for name in names:
            if not name.startswith("inc_"):
                continue
            for ext in (".slot", ".bin", ".safetensors"):
                if name.endswith(ext):
                    try:
                        core = name[len("inc_"):-len(ext)]
                        s_str, e_str = core.split("_")
                        out.append((int(s_str), int(e_str),
                                    os.path.join(d, name)))
                    except Exception:
                        pass
                    break
        out.sort()
        self._inc_cache[job_id] = (now, out)
        return out

    def _read_for_load(self, job_id: str, dst_block_ids: list,
                       src_block_offset: int):
        """CPU-only: read the saved blocks
        [src_block_offset : src_block_offset+len(dst_block_ids)] for
        `job_id` from its increment files, and CONCATENATE per layer so each
        layer becomes ONE contiguous CPU tensor covering the whole gap
        (instead of one small piece per increment file).  Returns
        (dst_block_ids, {layer_name: cpu_tensor}) or None on miss/gap.

        Concatenating here (K increments -> 1 tensor/layer) is what lets the
        scatter do 1 batched H2D per layer instead of K×32 tiny ones.  No
        GPU ops -> safe to run on a load-pool thread in parallel."""
        n = len(dst_block_ids)
        if n <= 0:
            return None
        lo = int(src_block_offset)
        hi = lo + n
        if lo < 0:
            return None
        incs = self._list_increments(job_id)
        if not incs:
            return None
        try:
            import torch
            from safetensors import safe_open
        except Exception:
            return None
        parts: dict = {}                       # layer_name -> [pieces in order]
        block_dim: dict = {}                   # layer_name -> 0 (MLA) or 1 (FA)
        covered = lo
        for (s, e, path) in incs:
            if e <= lo or s >= hi:
                continue                       # no overlap with [lo,hi)
            a = max(s, lo)
            b = min(e, hi)
            if a > covered:
                return None                    # gap in coverage -> miss
            try:
                with safe_open(path, framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    for layer_name, kv in self._kv_caches.items():
                        if layer_name not in keys:
                            return None
                        layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                        sl = f.get_slice(layer_name)
                        shp = sl.get_shape()
                        fl, fh = a - s, b - s      # file-local block range
                        if layer.shape[1] == 2:    # MLA / FlashInfer
                            if shp[0] < fh:
                                return None
                            piece = sl[fl:fh]
                            block_dim[layer_name] = 0
                        elif layer.shape[0] == 2:  # FlashAttention
                            if shp[1] < fh:
                                return None
                            piece = sl[:, fl:fh]
                            block_dim[layer_name] = 1
                        else:
                            return None
                        parts.setdefault(layer_name, []).append(piece)
            except Exception as e:  # pragma: no cover
                logger.warning("RoundKVStore read failed job=%s: %s",
                               job_id, e)
                return None
            covered = b
        if covered < hi:
            return None
        # Concatenate each layer's increment pieces into one contiguous tensor.
        per_layer: dict = {}
        for layer_name, plist in parts.items():
            d = block_dim[layer_name]
            per_layer[layer_name] = (plist[0] if len(plist) == 1
                                     else torch.cat(plist, dim=d)).contiguous()
        return list(dst_block_ids), per_layer

    def _to_device_pinned(self, cpu_t, device):
        """H2D copy through a reusable pinned double-buffer (async on the
        engine stream).  Falls back to a direct pageable copy if pinned
        allocation is unavailable.  The returned GPU tensor is valid on the
        current stream (the subsequent scatter is ordered after it)."""
        import torch
        if not self._use_pinned or not self._is_cuda:
            return cpu_t.to(device)
        n = cpu_t.numel()
        i = self._pin_idx
        self._pin_idx ^= 1
        try:
            buf = self._pin_bufs[i]
            if buf is None or buf.numel() < n:
                buf = torch.empty(n, dtype=cpu_t.dtype, pin_memory=True)
                self._pin_bufs[i] = buf
            # Wait for this buffer's previous H2D before overwriting it.
            ev = self._pin_events[i]
            if ev is not None:
                ev.synchronize()
            buf[:n].copy_(cpu_t.reshape(-1))
            g = buf[:n].to(device, non_blocking=True).reshape(cpu_t.shape)
            nev = torch.cuda.Event()
            nev.record()
            self._pin_events[i] = nev
            return g
        except Exception as e:  # pragma: no cover
            logger.warning("round-kv pinned H2D failed (%s); falling back to "
                           "pageable", e)
            self._use_pinned = False
            return cpu_t.to(device)

    def _scatter_request(self, dst_block_ids, per_layer) -> bool:
        """Batched H2D + scatter for one request: per layer, ONE H2D of the
        contiguous gap tensor (via pinned double-buffer) then ONE indexed
        write into the paged buffer.  32 ops/req instead of K×32."""
        for layer_name, cpu_t in per_layer.items():
            kv = self._kv_caches.get(layer_name)
            if kv is None:
                return False
            layer = kv[0] if isinstance(kv, (list, tuple)) else kv
            src = self._to_device_pinned(cpu_t, layer.device)
            if layer.shape[1] == 2:            # MLA / FlashInfer
                layer[dst_block_ids, ...] = src
            elif layer.shape[0] == 2:          # FlashAttention
                layer[:, dst_block_ids, ...] = src
            else:
                return False
        return True

    def _get_profile_pin(self, n: int, dtype):
        import torch
        b = getattr(self, "_prof_pin", None)
        if b is None or b.numel() < n or b.dtype != dtype:
            b = torch.empty(n, dtype=dtype, pin_memory=True)
            self._prof_pin = b
        return b

    def _profile_load(self, items: list) -> list:
        """DIAGNOSTIC: for each request, time read(CPU) / pin(CPU) / h2d(GPU) /
        scatter(GPU) in ISOLATION — each fenced with cuda.synchronize so no
        stage overlaps/hides another.  Logs 'round-kv PROF2' per big load with
        each stage's ms + GB/s, and CPU-total vs GPU-total.  This pinpoints
        whether the bottleneck is CPU data-prep (read+pin) or GPU (h2d+scatter).
        Slow (serial + syncs) -> diagnostic only."""
        import torch
        results = []
        for (job, dst, off) in items:
            torch.cuda.synchronize()
            t0 = time.time()
            res = self._read_for_load(job, dst, off)     # CPU: file -> pageable
            read_ms = (time.time() - t0) * 1000.0
            if res is None:
                results.append(False)
                continue
            d2, per_layer = res
            idx = None
            pin_ms = h2d_ms = sc_ms = 0.0
            nbytes = 0
            ok = True
            for ln, cpu_t in per_layer.items():
                kv = self._kv_caches.get(ln)
                if kv is None:
                    ok = False
                    break
                layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                if idx is None:
                    idx = torch.as_tensor(d2, device=layer.device,
                                          dtype=torch.long)
                n = cpu_t.numel()
                nbytes += n * cpu_t.element_size()
                buf = self._get_profile_pin(n, cpu_t.dtype)
                tp = time.time()                          # CPU: pageable->pinned
                buf[:n].copy_(cpu_t.reshape(-1))
                pin_ms += (time.time() - tp) * 1000.0
                torch.cuda.synchronize()
                th = time.time()                          # GPU: pinned->device
                g = buf[:n].to(layer.device,
                               non_blocking=True).reshape(cpu_t.shape)
                torch.cuda.synchronize()
                h2d_ms += (time.time() - th) * 1000.0
                ts = time.time()                          # GPU: device->paged
                if layer.shape[0] == 2:
                    layer[:, idx, ...] = g
                elif layer.shape[1] == 2:
                    layer[idx, ...] = g
                torch.cuda.synchronize()
                sc_ms += (time.time() - ts) * 1000.0
            results.append(ok)
            gb = nbytes / 1e9
            if gb >= 0.0:        # log EVERY load (even tiny) for diagnosis
                f = lambda ms: (gb / (ms / 1e3)) if ms > 0 else 0.0
                logger.info(
                    "round-kv PROF2: bytes=%.1fGB | read=%.0fms(%.1fGB/s) "
                    "pin=%.0fms(%.1f) h2d=%.0fms(%.1f) scatter=%.0fms(%.1f) "
                    "| CPU(read+pin)=%.0fms  GPU(h2d+scatter)=%.0fms",
                    gb, read_ms, f(read_ms), pin_ms, f(pin_ms), h2d_ms,
                    f(h2d_ms), sc_ms, f(sc_ms), read_ms + pin_ms,
                    h2d_ms + sc_ms)
        return results

    def _probe_h2d_gbs(self, nbytes: int = 256 * 1024 * 1024) -> float:
        """Measure the H2D bandwidth available RIGHT NOW: a clean, contiguous
        pinned copy with sync.  A low value means the GPU/HBM is already
        saturated (by the forward / KV migration) at the moment a load
        fires -> contention, independent of the load code.  Profiling only."""
        try:
            import torch
            if not self._is_cuda:
                return 0.0
            n = nbytes // 2
            if self._probe_pin is None or self._probe_pin.numel() < n:
                self._probe_pin = torch.empty(n, dtype=torch.float16,
                                              pin_memory=True)
                self._probe_gpu = torch.empty(n, dtype=torch.float16,
                                              device=self._device)
            torch.cuda.synchronize()
            t = time.time()
            self._probe_gpu[:n].copy_(self._probe_pin[:n], non_blocking=True)
            torch.cuda.synchronize()
            dt = time.time() - t
            return nbytes / 1e9 / dt if dt > 0 else 0.0
        except Exception:
            return 0.0

    def _scatter_request_profiled(self, dst_block_ids, per_layer,
                                  acc: list) -> bool:
        """Profiling variant of _scatter_request: attributes pin_copy / h2d /
        index_write time (each fenced with cuda sync) into
        acc=[pin_ms, h2d_ms, idx_ms, bytes]."""
        import torch
        for layer_name, cpu_t in per_layer.items():
            kv = self._kv_caches.get(layer_name)
            if kv is None:
                return False
            layer = kv[0] if isinstance(kv, (list, tuple)) else kv
            nbytes = cpu_t.numel() * cpu_t.element_size()
            t0 = time.time()
            pin = cpu_t if cpu_t.is_pinned() else cpu_t.pin_memory()
            acc[0] += (time.time() - t0) * 1000.0
            torch.cuda.synchronize()
            t1 = time.time()
            src = pin.to(layer.device, non_blocking=True)
            torch.cuda.synchronize()
            t2 = time.time()
            acc[1] += (t2 - t1) * 1000.0
            if layer.shape[1] == 2:
                layer[dst_block_ids, ...] = src
            elif layer.shape[0] == 2:
                layer[:, dst_block_ids, ...] = src
            else:
                return False
            torch.cuda.synchronize()
            acc[2] += (time.time() - t2) * 1000.0
            acc[3] += nbytes
        return True

    def _get_stage_gpu(self, n: int, dtype, device):
        import torch
        if (self._stage_gpu is None or self._stage_gpu.numel() < n
                or self._stage_gpu.dtype != dtype
                or self._stage_gpu.device != device):
            self._stage_gpu = torch.empty(n, dtype=dtype, device=device)
        return self._stage_gpu

    def _next_stage_pin(self, n: int, dtype):
        """Double-buffered pinned staging: alternate buffers so the CPU fill
        of the next chunk overlaps the H2D of the current one.  Waits the
        buffer's previous H2D event before overwriting it."""
        import torch
        if not self._is_cuda:
            return torch.empty(n, dtype=dtype)
        i = self._stage_idx
        self._stage_idx ^= 1
        self._stage_cur = i
        ev = self._stage_events[i]
        if ev is not None:
            ev.synchronize()
        buf = self._stage_pins[i]
        if buf is None or buf.numel() < n or buf.dtype != dtype:
            buf = torch.empty(n, dtype=dtype, pin_memory=True)
            self._stage_pins[i] = buf
        return buf[:n]

    def _stage_pin_record(self):
        if not self._is_cuda:
            return
        import torch
        try:
            ev = torch.cuda.Event()
            ev.record()
            self._stage_events[self._stage_cur] = ev
        except Exception:
            pass

    def _scatter_request_batched(self, dst_block_ids, per_layer) -> bool:
        """Batched H2D + GPU-side scatter for one request.  Instead of 32
        small per-layer H2Ds, copy a chunk of layers into ONE contiguous
        pinned buffer, do ONE big H2D into a reused GPU staging buffer, then
        scatter each layer GPU->GPU with a GPU-tensor index.  Chunked by
        _stage_cap_bytes to bound memory.  This turns ~32*reqs tiny serial
        H2Ds (≈0.85 GB/s) into a handful of big ones (≈probe ~20 GB/s)."""
        import torch
        layers = list(per_layer.items())
        if not layers:
            return False
        kv0 = self._kv_caches.get(layers[0][0])
        if kv0 is None:
            return False
        dev = (kv0[0] if isinstance(kv0, (list, tuple)) else kv0).device
        dtype = layers[0][1].dtype
        idx = torch.as_tensor(dst_block_ids, device=dev, dtype=torch.long)
        cap = max(self._stage_cap_bytes // max(layers[0][1].element_size(), 1),
                  1)
        j = 0
        while j < len(layers):
            # accumulate a chunk of whole layers up to the staging cap
            chunk = []
            nel = 0
            while j < len(layers):
                tn = layers[j][1].numel()
                if chunk and nel + tn > cap:
                    break
                chunk.append(layers[j])
                nel += tn
                j += 1
            pin = self._next_stage_pin(nel, dtype)
            off = 0
            plan = []
            for name, t in chunk:
                tn = t.numel()
                _tp = time.time()
                pin[off:off + tn].copy_(t.reshape(-1))
                self._acc_pin_ms += (time.time() - _tp) * 1000.0
                plan.append((name, off, tn, t.shape))
                off += tn
            gpu = self._get_stage_gpu(nel, dtype, dev)
            gpu[:nel].copy_(pin[:nel], non_blocking=True)   # ONE big H2D
            self._stage_pin_record()
            for name, o, tn, shp in plan:
                kv = self._kv_caches.get(name)
                if kv is None:
                    return False
                layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                src = gpu[o:o + tn].view(shp)
                if layer.shape[1] == 2:            # MLA / FlashInfer
                    layer[idx, ...] = src
                elif layer.shape[0] == 2:          # FlashAttention
                    layer[:, idx, ...] = src
                else:
                    return False
        return True

    def _load_batch_pipelined(self, items: list) -> list:
        """Overlap reads with scatters.  Pool threads do PURE CPU file reads
        (pageable, NO CUDA -> no cudaHostAlloc driver-lock contention); the
        engine scatters each request as soon as its read completes, on the
        copy stream (reusable pinned double-buffer, no per-request alloc).
        read(i+1) thus overlaps scatter(i)."""
        import torch
        from concurrent.futures import as_completed
        # Deferred read of the PREVIOUS load's GPU-scatter time (events are
        # complete by now -> no sync, no stall).  This is the GPU work that
        # ran ASYNC on the copy stream and did NOT block the engine.
        if self._pipe_ev is not None:
            try:
                _e0, _e1, _gbp = self._pipe_ev
                _gpu = _e0.elapsed_time(_e1)
                logger.info(
                    "round-kv LOAD gpu(prev): %.1fGB scatter_gpu_ms=%.0f "
                    "(%.1f GB/s, async — does NOT block engine)", _gbp, _gpu,
                    (_gbp / (_gpu / 1e3)) if _gpu else 0.0)
            except Exception:  # pragma: no cover
                pass
            self._pipe_ev = None
        pool = self._ensure_load_pool()
        results = [False] * len(items)
        nblk = sum(len(d) for (_, d, _) in items)
        gb = nblk * 2.097152 / 1e3
        _t0 = time.time()
        futs = {pool.submit(self._read_for_load, j, d, o): k
                for k, (j, d, o) in enumerate(items)}
        lstream = (self._get_load_stream()
                   if self._load_stream_scatter
                   and (self._is_cuda or self._is_npu) else None)
        sctx = self._stream_context(lstream)
        e0 = e1 = None
        with sctx:
            if lstream is not None and self._is_cuda:
                e0 = self._new_device_event(enable_timing=True)
                e1 = self._new_device_event(enable_timing=True)
                if e0 is not None:
                    e0.record(lstream)
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    res = fut.result()
                except Exception:  # pragma: no cover
                    res = None
                if res is None:
                    continue
                dst, per_layer = res
                try:
                    results[k] = self._scatter_request_batched(dst, per_layer)
                except Exception:  # pragma: no cover
                    results[k] = False
            if lstream is not None and e1 is not None:
                e1.record(lstream)
        if lstream is not None:
            ev = self._record_event(lstream)
            self._current_stream_wait_event(ev)
            if e0 is not None and e1 is not None:
                self._pipe_ev = (e0, e1, gb)   # read next call (no sync)
        elif self._is_npu:
            self._synchronize_device()
        # engine_block_ms = wall time the ENGINE was stuck here.  Scatter is
        # enqueued async on the copy stream, so this ≈ the READ wait (the real,
        # undistorted engine stall — no sync added, unlike the profile path).
        logger.info(
            "round-kv LOAD pipe: reqs=%d blocks=%d fail=%d GB=%.1f "
            "engine_block_ms=%.0f (≈read; blocks engine)",
            len(items), nblk, sum(1 for r in results if not r), gb,
            (time.time() - _t0) * 1000.0)
        return results

    # ------------------------------------------------------------------
    # RAW load — contiguous .bin chunks, bulk H2D, no strided read / no cat
    # ------------------------------------------------------------------

    def _get_raw_pin(self, n: int, dtype):
        import torch
        b = self._raw_pin
        if b is None or b.numel() < n or b.dtype != dtype:
            b = torch.empty(n, dtype=dtype, pin_memory=True)
            self._raw_pin = b
        return b

    def _load_request_raw(self, job_id: str, dst_block_ids: list,
                          src_block_offset: int) -> bool:
        """Load a request's gap from raw BLOCK-MAJOR .bin chunks.  The chunk is
        [nbc, nL, 2, *rest] so the gap [a:b] is a contiguous slice of dim 0 ->
        we mmap + copy + H2D ONLY the gap blocks (no over-H2D of the whole
        chunk for a tiny gap, no strided read).  Then per layer a GPU permute
        (block-major -> [2, blk]) + scatter.  Runs inside the copy-stream."""
        import numpy as np
        import torch
        n = len(dst_block_ids)
        if n <= 0:
            return False
        lo = int(src_block_offset)
        hi = lo + n
        incs = self._list_increments(job_id)
        if not incs:
            return False
        layer_names = list(self._kv_caches.keys())
        if not layer_names:
            return False
        kv0 = self._kv_caches[layer_names[0]]
        layer0 = kv0[0] if isinstance(kv0, (list, tuple)) else kv0
        rest = tuple(layer0.shape[2:])
        if layer0.shape[0] == 2:
            dim = 1                           # FlashAttention
        elif layer0.shape[1] == 2:
            dim = 0                           # MLA / FlashInfer
        else:
            return False
        dtype = layer0.dtype
        dev = layer0.device
        nL = len(layer_names)
        covered = lo
        for (s, e, path) in incs:
            if not path.endswith(".bin"):
                return False                 # raw mode but found non-raw chunk
            if e <= lo or s >= hi:
                continue
            if s > covered:
                return False                 # gap in coverage
            a = max(s, lo)
            b = min(e, hi)
            nbc = e - s
            try:
                arr = np.memmap(path, dtype=np.uint8, mode="r")
                t = torch.from_numpy(arr).view(dtype).view((nbc, nL, 2) + rest)
                sub = t[a - s:b - s]          # [b-a, nL, 2, *rest] CONTIGUOUS
                flat = sub.reshape(-1)        # gap-only (no over-H2D)
                fn = flat.numel()
                # mmap-gap -> double-buffered PINNED -> ASYNC H2D on the copy
                # stream (FIFO-ordered with the scatters; event-guarded pinned
                # reuse).  Only the GAP blocks are moved.
                pin = self._next_stage_pin(fn, dtype)
                pin.copy_(flat)
                gstage = self._get_stage_gpu(fn, dtype, dev)
                gstage[:fn].copy_(pin, non_blocking=True)
                self._stage_pin_record()
                gpu = gstage[:fn].view((b - a, nL, 2) + rest)
                del arr, t, sub, flat
            except Exception as ex:  # pragma: no cover
                logger.warning("round-kv raw load failed job=%s %s: %s",
                               job_id, path, ex)
                return False
            idx = torch.as_tensor(dst_block_ids[a - lo:b - lo], device=dev,
                                  dtype=torch.long)
            for i, ln in enumerate(layer_names):
                kv = self._kv_caches[ln]
                layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                src = gpu[:, i]               # [b-a, 2, *rest]
                if dim == 1:
                    # FA: kv[L][:, idx] wants [2, b-a, *rest] -> permute
                    layer[:, idx, ...] = src.permute(
                        1, 0, *range(2, src.dim()))
                else:
                    # MLA: kv[L][idx] wants [b-a, 2, *rest] == src
                    layer[idx, ...] = src
            covered = b
        return covered >= hi

    def _load_batch_raw(self, items: list) -> list:
        """RAW load for an admit wave: per request, mmap chunks + bulk H2D +
        scatter on the copy stream.  No CPU read pool needed (the strided
        get_slice + cat is gone)."""
        import torch
        results = [False] * len(items)
        if self._pipe_ev is not None:
            try:
                _e0, _e1, _gbp = self._pipe_ev
                _gpu = _e0.elapsed_time(_e1)
                logger.info(
                    "round-kv LOAD gpu(prev): %.1fGB h2d+scatter_ms=%.0f "
                    "(%.1f GB/s)", _gbp, _gpu,
                    (_gbp / (_gpu / 1e3)) if _gpu else 0.0)
            except Exception:  # pragma: no cover
                pass
            self._pipe_ev = None
        nblk = sum(len(d) for (_, d, _) in items)
        gb = nblk * 2.097152 / 1e3
        _t0 = time.time()
        lstream = (self._get_load_stream()
                   if self._load_stream_scatter
                   and (self._is_cuda or self._is_npu) else None)
        sctx = self._stream_context(lstream)
        e0 = e1 = None
        with sctx:
            if lstream is not None and self._is_cuda:
                e0 = self._new_device_event(enable_timing=True)
                e1 = self._new_device_event(enable_timing=True)
                if e0 is not None:
                    e0.record(lstream)
            for k, (j, d, o) in enumerate(items):
                try:
                    results[k] = self._load_request_raw(j, d, o)
                except Exception:  # pragma: no cover
                    results[k] = False
            if lstream is not None and e1 is not None:
                e1.record(lstream)
        if lstream is not None:
            ev = self._record_event(lstream)
            self._current_stream_wait_event(ev)
            if e0 is not None and e1 is not None:
                self._pipe_ev = (e0, e1, gb)
        elif self._is_npu:
            self._synchronize_device()
        logger.info(
            "round-kv LOAD raw: reqs=%d blocks=%d fail=%d GB=%.1f "
            "engine_block_ms=%.0f (mmap+H2D+scatter)",
            len(items), nblk, sum(1 for r in results if not r), gb,
            (time.time() - _t0) * 1000.0)
        return results

    def _load_request_arena(self, job_id: str, dst_block_ids: list,
                            src_block_offset: int, acc=None) -> bool:
        """Load a request's gap DIRECTLY from the resident pinned ARENA.  The
        increment's blocks live in a contiguous slot run [base_off, base_off+n)
        (block-major [n, nL, 2, *rest]); the gap [a:b] is a contiguous slice ->
        ONE async H2D straight from the registered shared pages (no mmap, no
        CPU pinned copy, no per-load alloc).  Then per-layer GPU permute +
        scatter, exactly like the .bin path.  Runs inside the copy stream.
        `acc` (optional [meta,idx,h2d,scat] float list) accumulates per-phase
        CPU-side time (NO cuda sync added) to pin down per-request overhead."""
        # Stage 2 LRU dispatch
        if self._lru_store is not None:
            return self._load_request_arena_lru(
                job_id, dst_block_ids, src_block_offset)
        import torch
        n = len(dst_block_ids)
        if n <= 0:
            return False
        lo = int(src_block_offset)
        hi = lo + n
        _tm = time.time() if acc is not None else 0.0
        incs = self._list_increments(job_id)
        if not incs:
            return False
        layer_names = list(self._kv_caches.keys())
        if not layer_names:
            return False
        dim = self._arena_dim
        rest = self._arena_rest
        nL = self._arena_nL
        dtype = self._arena_dtype
        kv0 = self._kv_caches[layer_names[0]]
        dev = (kv0[0] if isinstance(kv0, (list, tuple)) else kv0).device
        next_slot = int(self._hdr[0])
        oldest = next_slot - self._num_slots
        covered = lo
        for (s, e, path) in incs:
            if not path.endswith(".slot"):
                return False                     # arena mode, non-arena chunk
            if e <= lo or s >= hi:
                continue
            if s > covered:
                return False                     # gap in coverage
            base = self._read_slot_index_cached(path)
            if base is None or base < oldest:
                return False                     # evicted by the ring / missing
            a = max(s, lo)
            b = min(e, hi)
            cnt = b - a
            base_off = base % self._num_slots
            slot_a = base_off + (a - s)          # contiguous (alloc skips wrap)
            if acc is not None:
                acc[0] += time.time() - _tm      # meta: listdir + read .slot
            try:
                src = self._arena_view[slot_a:slot_a + cnt]   # [cnt,nL,2,*rest]
                fn = src.numel()
                gstage = self._get_stage_gpu(fn, dtype, dev)
                _th = time.time() if acc is not None else 0.0
                # DIRECT async H2D from the registered (pinned) arena.
                gstage[:fn].copy_(src.reshape(-1), non_blocking=True)
                gpu = gstage[:fn].view((cnt, nL, 2) + rest)
                if acc is not None:
                    acc[2] += time.time() - _th   # h2d enqueue (CPU-side)
            except Exception as ex:  # pragma: no cover
                logger.warning("round-kv arena load failed job=%s: %s",
                               job_id, ex)
                return False
            _ti = time.time() if acc is not None else 0.0
            idx = torch.as_tensor(dst_block_ids[a - lo:b - lo], device=dev,
                                  dtype=torch.long)
            if acc is not None:
                acc[1] += time.time() - _ti       # build idx (incl. tiny H2D)
            _ts = time.time() if acc is not None else 0.0
            for i, ln in enumerate(layer_names):
                kv = self._kv_caches[ln]
                layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                srcl = gpu[:, i]                  # [cnt, 2, *rest]
                if dim == 1:
                    layer[:, idx, ...] = srcl.permute(
                        1, 0, *range(2, srcl.dim()))
                else:
                    layer[idx, ...] = srcl
            if acc is not None:
                acc[3] += time.time() - _ts       # 32-layer scatter enqueue
            covered = b
            if acc is not None:
                _tm = time.time()
        return covered >= hi

    def _resolve_arena_runs(self, job_id: str, dst_block_ids: list,
                            src_block_offset: int, acc=None):
        """Resolve a request's gap to a list of CONTIGUOUS arena runs
        [(slot_a, cnt, dst_sub), ...] (one per increment it spans), validated
        against the ring.  Returns None if any block is missing/evicted (the
        whole request then falls back to recompute, same as before).  Does NO
        GPU work — just the cheap index lookup — so the batched scatter can
        plan across all requests."""
        n = len(dst_block_ids)
        if n <= 0:
            return None
        lo = int(src_block_offset)
        hi = lo + n
        _tm = time.time() if acc is not None else 0.0
        incs = self._list_increments(job_id)
        if not incs:
            return None
        next_slot = int(self._hdr[0])
        oldest = next_slot - self._num_slots
        runs = []
        covered = lo
        for (s, e, path) in incs:
            if not path.endswith(".slot"):
                return None                      # arena mode, non-arena chunk
            if e <= lo or s >= hi:
                continue
            if s > covered:
                return None                      # gap in coverage
            base = self._read_slot_index_cached(path)
            if base is None or base < oldest:
                return None                      # evicted by the ring / missing
            a = max(s, lo)
            b = min(e, hi)
            cnt = b - a
            base_off = base % self._num_slots
            slot_a = base_off + (a - s)          # contiguous (alloc skips wrap)
            runs.append((slot_a, cnt, list(dst_block_ids[a - lo:b - lo])))
            covered = b
        if acc is not None:
            acc[0] += time.time() - _tm          # meta: listdir + read .slot
        if covered < hi:
            return None
        return runs

    def _load_batch_arena(self, items: list) -> list:
        """ARENA load for an admit wave with BATCHED scatter.  Instead of
        reqs×nL `index_put` launches (which dominated serving — ~9ms/launch),
        we (1) resolve every request to contiguous arena runs, (2) H2D the runs
        into ONE staging buffer [nb, nL, 2, *rest] (chunked by stage cap), and
        (3) do exactly nL `index_put`s per chunk — ONE per layer across ALL
        requests' blocks.  Launches drop from reqs×nL to (chunks×nL)."""
        # Stage 2 LRU dispatch
        if self._lru_store is not None:
            return self._load_batch_arena_lru(items)
        import torch
        results = [False] * len(items)
        if self._pipe_ev is not None:
            try:
                _e0, _e1, _gbp = self._pipe_ev
                _gpu = _e0.elapsed_time(_e1)
                logger.info(
                    "round-kv LOAD gpu(prev): %.1fGB h2d+scatter_ms=%.0f "
                    "(%.1f GB/s)", _gbp, _gpu,
                    (_gbp / (_gpu / 1e3)) if _gpu else 0.0)
            except Exception:  # pragma: no cover
                pass
            self._pipe_ev = None
        nblk = sum(len(d) for (_, d, _) in items)
        gb = nblk * self._slot_bytes / 1e9
        _t0 = time.time()
        drain_ms = -1.0
        if self._sync_first:
            # DIAGNOSTIC: drain prior-step GPU work, then time the load on an
            # idle GPU.  drain_ms = how long the prior forward was still
            # running; the post-drain engine_block then = contention-free load.
            torch.cuda.synchronize()
            drain_ms = (time.time() - _t0) * 1000.0
            _t0 = time.time()
        acc = [0.0, 0.0, 0.0, 0.0]    # CPU-side: meta, idx, h2d-enq, scat-enq
        layer_names = list(self._kv_caches.keys())
        nL = self._arena_nL
        rest = self._arena_rest
        dim = self._arena_dim
        dtype = self._arena_dtype
        kv0 = self._kv_caches[layer_names[0]]
        dev = (kv0[0] if isinstance(kv0, (list, tuple)) else kv0).device
        per_blk_elems = nL * 2
        for x in rest:
            per_blk_elems *= x
        cap_blocks = max(self._stage_cap_bytes // self._slot_bytes, 1)
        # ---- plan: resolve every request to runs, pre-split to <= cap_blocks.
        # all_runs holds only (slot_a, cnt); the dst block ids are flattened in
        # the SAME order into dst_flat and turned into ONE GPU index tensor for
        # the whole wave (vs a per-chunk as_tensor -> many tiny slow H2Ds).
        all_runs = []                 # (slot_a, cnt)  -- arena-source order
        dst_flat = []                 # all dst block ids, same order
        for k, (j, d, o) in enumerate(items):
            try:
                runs = self._resolve_arena_runs(j, d, o, acc)
            except Exception:  # pragma: no cover
                runs = None
            if runs is None:
                results[k] = False
                continue
            results[k] = True
            for (slot_a, cnt, dst_sub) in runs:
                p = 0
                while p < cnt:                   # split big runs to fit a chunk
                    take = min(cap_blocks, cnt - p)
                    all_runs.append((slot_a + p, take))
                    dst_flat.extend(dst_sub[p:p + take])
                    p += take
        # ONE host->device copy for the whole wave's index (then each chunk just
        # slices a contiguous view -- no per-chunk H2D).
        _ti = time.time()
        idx_all = (torch.as_tensor(dst_flat, device=dev, dtype=torch.long)
                   if dst_flat else None)
        acc[1] += time.time() - _ti
        chunks = 0
        nruns = len(all_runs)
        ev_h2d = []          # per-chunk (start,end) GPU events for H2D phase
        ev_scat = []         # ... for scatter phase  (only under sync_first)
        lstream = (self._get_load_stream() if self._load_stream_scatter
                   else None)
        sctx = (torch.cuda.stream(lstream) if lstream is not None
                else _nullctx())
        e0 = e1 = None
        g0 = 0                       # running block offset into idx_all
        with sctx:
            if lstream is not None:
                e0 = torch.cuda.Event(enable_timing=True)
                e0.record(lstream)
            i = 0
            while i < len(all_runs):
                # accumulate runs up to the staging cap
                chunk = []
                nb = 0
                while i < len(all_runs) and (nb == 0
                                             or nb + all_runs[i][1]
                                             <= cap_blocks):
                    chunk.append(all_runs[i])
                    nb += all_runs[i][1]
                    i += 1
                chunks += 1
                _diag = self._sync_first and lstream is not None
                # ---- Phase 1: H2D each run into one staging buffer ----
                _th = time.time()
                gstage = self._get_stage_gpu(nb * per_blk_elems, dtype, dev)
                staging = gstage[:nb * per_blk_elems].view(
                    (nb, nL, 2) + rest)
                if _diag:
                    eh0 = torch.cuda.Event(enable_timing=True)
                    eh1 = torch.cuda.Event(enable_timing=True)
                    eh0.record(lstream)
                # B: coalesce arena-contiguous runs into ONE H2D.
                pos = 0
                ci = 0
                while ci < len(chunk):
                    slot_a, cnt = chunk[ci]
                    span = cnt
                    nj = ci + 1
                    while nj < len(chunk) and chunk[nj][0] == slot_a + span:
                        span += chunk[nj][1]
                        nj += 1
                    staging[pos:pos + span].copy_(
                        self._arena_view[slot_a:slot_a + span],
                        non_blocking=True)
                    pos += span
                    ci = nj
                if _diag:
                    eh1.record(lstream)
                    ev_h2d.append((eh0, eh1))
                acc[2] += time.time() - _th
                # idx for this chunk = a contiguous slice of the wave's index
                # tensor (built once above) -- no per-chunk H2D.
                all_idx = idx_all[g0:g0 + nb]
                g0 += nb
                # ---- Phase 2: scatter staging -> paged KV ----
                _ts = time.time()
                if _diag:
                    es0 = torch.cuda.Event(enable_timing=True)
                    es1 = torch.cuda.Event(enable_timing=True)
                    es0.record(lstream)
                if self._fused_fn is not None:
                    # ONE fused launch does all nL layers (vs nL index_puts).
                    if self._fused_uses_layers:
                        self._fused_fn(staging, all_idx, self._fused_layers,
                                       nb, nL, dim, self._fused_NBLK,
                                       self._fused_P)
                    else:
                        self._fused_fn(staging, all_idx, self._layer_ptrs, nb,
                                       nL, dim, self._fused_NBLK,
                                       self._fused_P)
                else:
                    for li, ln in enumerate(layer_names):
                        kv = self._kv_caches[ln]
                        layer = kv[0] if isinstance(kv, (list, tuple)) else kv
                        srcl = staging[:, li]    # [nb, 2, *rest]
                        if dim == 1:
                            layer[:, all_idx, ...] = srcl.permute(
                                1, 0, *range(2, srcl.dim()))
                        else:
                            layer[all_idx, ...] = srcl
                if _diag:
                    es1.record(lstream)
                    ev_scat.append((es0, es1))
                acc[3] += time.time() - _ts
            if lstream is not None:
                e1 = torch.cuda.Event(enable_timing=True)
                e1.record(lstream)
        gpu_ms = -1.0
        if lstream is not None:
            ev = torch.cuda.Event()
            ev.record(lstream)
            if self._sync_first and e0 is not None and e1 is not None:
                # drained GPU: read the load's own GPU time now (no deferral),
                # so this line is self-contained.
                torch.cuda.synchronize()
                try:
                    gpu_ms = e0.elapsed_time(e1)
                except Exception:  # pragma: no cover
                    gpu_ms = -1.0
            else:
                torch.cuda.current_stream().wait_event(ev)
                if e0 is not None and e1 is not None:
                    self._pipe_ev = (e0, e1, gb)
        eng_ms = (time.time() - _t0) * 1000.0
        # sum the per-phase GPU times (events already complete after the sync)
        gh = gs = -1.0
        if ev_h2d:
            try:
                gh = sum(a.elapsed_time(b) for a, b in ev_h2d)
                gs = sum(a.elapsed_time(b) for a, b in ev_scat)
            except Exception:  # pragma: no cover
                gh = gs = -1.0
        logger.info(
            "round-kv LOAD arena: reqs=%d blocks=%d fail=%d GB=%.2f "
            "engine_block_ms=%.0f | drain_ms=%.0f gpu_ms=%.0f "
            "load_GBps=%.1f | chunks=%d runs=%d launches=%d | "
            "gpu_h2d_ms=%.0f gpu_scat_ms=%.0f | CPU: meta=%.0f "
            "idx=%.0f h2d_enq=%.0f scat_enq=%.0f ms (batched per-layer)",
            len(items), nblk, sum(1 for r in results if not r), gb,
            eng_ms, drain_ms, gpu_ms,
            (gb / (eng_ms / 1e3)) if eng_ms > 0 else 0.0,
            chunks, nruns, chunks * nL, gh, gs,
            acc[0] * 1e3, acc[1] * 1e3, acc[2] * 1e3, acc[3] * 1e3)
        return results

    # ------------------------------------------------------------------
    # ASYNC load — background thread, engine never blocks
    # ------------------------------------------------------------------

    def enqueue_load(self, items: list) -> None:
        """Queue async loads.  `items` = (request_id, job_id, dst_block_ids,
        src_block_offset).  Returns immediately; a bg thread does read+scatter
        and reports completion via drain_loaded().  If not ready, mark done
        right away so the request still unblocks."""
        if not self.ready:
            with self._load_done_lock:
                for it in items:
                    self._load_done.add(it[0])
            return
        self._ensure_async_load()
        for it in items:
            self._load_q.put(it)

    def _ensure_async_load(self) -> None:
        if self._async_load_started:
            return
        self._async_load_started = True
        t = threading.Thread(target=self._async_load_loop, daemon=True,
                             name="RoundKVAsyncLoad")
        t.start()

    def _async_load_loop(self) -> None:
        stream = None
        try:
            if self._is_cuda or self._is_npu:
                self._set_device_for_backend()
                stream = self._new_device_stream()
        except Exception:  # pragma: no cover
            stream = None
        while not self._stop.is_set():
            try:
                it = self._load_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if it is None:
                break
            rid, job_id, dst, off = it[0], it[1], it[2], it[3]
            slot_gen = it[4] if len(it) > 4 else None   # ★ 跨 job 显式 slot
            _t0 = time.time()
            _nblk = len(dst)
            try:
                # Stage 2 LRU dispatch (在 _arena_registered 检查之前, 否则
                # consumer 端会 fall through 到 FIFO _read_for_load).
                if self._lru_store is not None:
                    if stream is not None:
                        with self._stream_context(stream):
                            self._load_request_arena_lru(
                                job_id, dst, off, slot_gen)
                        stream.synchronize()
                    else:
                        self._load_request_arena_lru(
                            job_id, dst, off, slot_gen)
                        self._synchronize_device()
                elif self._arena and self._arena_registered and self._is_cuda:
                    # ARENA: direct H2D from the resident pinned region.
                    if stream is not None:
                        with self._stream_context(stream):
                            self._load_request_arena(job_id, dst, off)
                        stream.synchronize()   # KV present before report-done
                    else:
                        self._load_request_arena(job_id, dst, off)
                        self._synchronize_device()
                else:
                    res = self._read_for_load(job_id, dst, off)
                    if res is not None:
                        d2, per_layer = res
                        if stream is not None:
                            with self._stream_context(stream):
                                self._scatter_request_batched(d2, per_layer)
                            stream.synchronize()  # KV present before done
                        else:
                            self._scatter_request_batched(d2, per_layer)
                            self._synchronize_device()
                # One concise line per async load (low frequency).
                logger.info(
                    "round-kv ASYNC-LOAD: blocks=%d ~%.1fGB ms=%.0f "
                    "(bg, engine not blocked)", _nblk,
                    _nblk * 2.097152 / 1e3, (time.time() - _t0) * 1000.0)
            except Exception as e:  # pragma: no cover
                logger.warning("round-kv async load failed req=%s job=%s: %s",
                               rid, job_id, e)
            finally:
                # Always report done -> the request unblocks (even on miss;
                # it then prefills from whatever is present, same risk as the
                # old sync path on a read miss).
                with self._load_done_lock:
                    self._load_done.add(rid)

    def drain_loaded(self) -> set:
        with self._load_done_lock:
            if not self._load_done:
                return set()
            d = self._load_done
            self._load_done = set()
            return d

    def load_into(self, job_id: str, dst_block_ids: list,
                  src_block_offset: int = 0) -> bool:
        """Single-request load (read + scatter).  Kept for tests / fallback;
        production prefill uses load_batch."""
        if not self.ready:
            return False
        # Stage 2 LRU dispatch (绕过 _arena_registered: consumer 端不 register
        # 但仍需要走 LRU 路径读 LRU 格式的 .slot 文件)
        if self._lru_store is not None:
            ok = self._load_request_arena_lru(
                job_id, dst_block_ids, src_block_offset)
            self._synchronize_device()
            return ok
        if self._arena and self._arena_registered and self._is_cuda:
            ok = self._load_request_arena(job_id, dst_block_ids,
                                          src_block_offset)
            self._synchronize_device()
            return ok
        if self._raw and (self._is_cuda or self._is_npu):
            ok = self._load_request_raw(job_id, dst_block_ids,
                                        src_block_offset)
            self._synchronize_device()
            return ok
        res = self._read_for_load(job_id, dst_block_ids, src_block_offset)
        if res is None:
            return False
        dst, per_layer = res
        if self._batched:
            return self._scatter_request_batched(dst, per_layer)
        return self._scatter_request(dst, per_layer)

    def _ensure_load_pool(self):
        if self._load_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._load_pool = ThreadPoolExecutor(
                max_workers=max(self._load_workers, 1),
                thread_name_prefix="RoundKVLoad")
        return self._load_pool

    def _parallel_copy_arena_slots(self, pool, arena_base: int,
                                   linear_base: int, arena_slots,
                                   slot_bytes: int,
                                   *, arena_is_dst: bool) -> int:
        """Copy linear staging to/from scattered arena slots in large runs.

        The bitmap allocator returns ascending first-fit slots, so most waves
        contain long contiguous runs. Split those runs into bounded chunks to
        retain memory-bandwidth parallelism without one Python task per slot.
        Returns the number of submitted memcpy tasks for diagnostics/tests.
        """
        import ctypes

        slots = [int(slot) for slot in arena_slots]
        if not slots:
            return 0
        max_slots = max(self._host_copy_chunk_bytes // slot_bytes, 1)
        tasks = []
        run_local = 0
        run_slot = slots[0]
        run_len = 1

        def emit(local_start: int, arena_start: int, count: int) -> None:
            offset = 0
            while offset < count:
                take = min(max_slots, count - offset)
                tasks.append((local_start + offset,
                              arena_start + offset, take))
                offset += take

        for local_idx in range(1, len(slots)):
            if slots[local_idx] == slots[local_idx - 1] + 1:
                run_len += 1
                continue
            emit(run_local, run_slot, run_len)
            run_local = local_idx
            run_slot = slots[local_idx]
            run_len = 1
        emit(run_local, run_slot, run_len)

        def copy_task(task) -> None:
            local_idx, arena_slot, count = task
            arena_ptr = arena_base + arena_slot * slot_bytes
            linear_ptr = linear_base + local_idx * slot_bytes
            nbytes = count * slot_bytes
            if arena_is_dst:
                ctypes.memmove(arena_ptr, linear_ptr, nbytes)
            else:
                ctypes.memmove(linear_ptr, arena_ptr, nbytes)

        list(pool.map(copy_task, tasks))
        return len(tasks)

    def load_batch(self, items: list) -> list:
        """Parallel load for a whole admit wave.  `items` is a list of
        (job_id, dst_block_ids, src_block_offset).  The CPU file reads run
        in parallel on the load pool (aggregate RAM bandwidth); the H2D
        scatter runs serially on this (engine/worker) thread to avoid
        multi-thread CUDA.  Turns the wave's load cost from sum(load_i) into
        ~max(read_i) + sum(scatter_i).  Returns per-item success bool."""
        if not self.ready or not items:
            return [False] * len(items)
        # Stage 2 LRU dispatch (在所有 FIFO 路径分支前 — 必须最优先, 否则
        # consumer 端 _arena_registered=False 会 fall through 到 _load_batch_pipelined
        # 走 FIFO safetensors 读路径, 但 LRU 写的是新 .slot 格式, 必崩 "header too large").
        if self._lru_store is not None:
            return self._load_batch_arena_lru(items)
        if self._profile and self._is_cuda:
            # Clean per-stage diagnostic (read/pin/h2d/scatter isolated).
            return self._profile_load(items)
        if self._arena and self._arena_registered and self._is_cuda:
            # ARENA: direct H2D from the resident pinned region (no file read,
            # no mmap->pinned copy, no per-load alloc).
            return self._load_batch_arena(items)
        if self._raw and (self._is_cuda or self._is_npu):
            # RAW contiguous .bin: mmap + bulk H2D + scatter (no strided read).
            return self._load_batch_raw(items)
        if self._pipelined and self._is_cuda:
            # Overlap read (file->pinned, pool) with scatter (copy stream).
            return self._load_batch_pipelined(items)
        pool = self._ensure_load_pool()
        # Phase 1: parallel CPU reads (file IO).
        _t0 = time.time()
        futs = [pool.submit(self._read_for_load, j, d, o)
                for (j, d, o) in items]
        reads = []
        for f in futs:
            try:
                reads.append(f.result())
            except Exception:  # pragma: no cover
                reads.append(None)
        read_ms = (time.time() - _t0) * 1000.0
        # Phase 2 (PROFILE): contention probe + per-segment timing.
        if self._profile:
            probe = self._probe_h2d_gbs()
            _t1 = time.time()
            acc = [0.0, 0.0, 0.0, 0]   # pin_ms, h2d_ms, idx_ms, bytes
            results = []
            for res in reads:
                if res is None:
                    results.append(False)
                    continue
                try:
                    dst, per_layer = res
                    results.append(
                        self._scatter_request_profiled(dst, per_layer, acc))
                except Exception:  # pragma: no cover
                    results.append(False)
            scatter_ms = (time.time() - _t1) * 1000.0
            gbv = acc[3] / 1e9
            logger.info(
                "round-kv PROFILE: reqs=%d bytes=%.2fGB read_ms=%.0f "
                "probe=%.2fGB/s | pin_copy=%.0fms h2d=%.0fms(%.2fGB/s) "
                "index=%.0fms(%.2fGB/s) | total_ms=%.0f",
                len(items), gbv, read_ms, probe, acc[0],
                acc[1], (gbv / (acc[1] / 1000.0)) if acc[1] else 0.0,
                acc[2], (gbv / (acc[2] / 1000.0)) if acc[2] else 0.0,
                read_ms + scatter_ms)
            return results
        # Phase 2: serial, batched H2D scatter (single CUDA thread; pinned
        # double-buffer inside _scatter_request).
        _t1 = time.time()
        results = []
        import torch
        self._acc_pin_ms = 0.0
        lstream = (self._get_load_stream()
                   if (self._batched and self._load_stream_scatter
                       and (self._is_cuda or self._is_npu)) else None)
        sctx = self._stream_context(lstream)
        nblk_tot = sum(len(d) for (_, d, _) in items)
        big = nblk_tot > 1000   # diagnose only the slow (huge-prefix) loads
        gpu_ms = -1.0
        e0 = e1 = None
        with sctx:
            if big and lstream is not None and self._is_cuda:
                e0 = self._new_device_event(enable_timing=True)
                e1 = self._new_device_event(enable_timing=True)
                if e0 is not None:
                    e0.record(lstream)
            for res in reads:
                if res is None:
                    results.append(False)
                    continue
                try:
                    dst, per_layer = res
                    if self._batched:
                        results.append(
                            self._scatter_request_batched(dst, per_layer))
                    else:
                        results.append(self._scatter_request(dst, per_layer))
                except Exception:  # pragma: no cover
                    results.append(False)
            if big and lstream is not None and e1 is not None:
                e1.record(lstream)
        if lstream is not None:
            # Make the forward (default/current stream) wait for the
            # copy-stream load before it reads the KV.  The load thus overlaps
            # the PREVIOUS forward instead of serialising behind it.
            ev = self._record_event(lstream)
            self._current_stream_wait_event(ev)
        elif self._is_npu:
            self._synchronize_device()
        scatter_ms = (time.time() - _t1) * 1000.0
        if e1 is not None:
            # GPU-exec time of H2D+index on the copy stream (one sync; only on
            # the rare big loads).  pin = CPU pin-fill, gpu = actual GPU work.
            try:
                e1.synchronize()
                gpu_ms = e0.elapsed_time(e1)
            except Exception:
                gpu_ms = -1.0
            logger.info(
                "round-kv LOADBIG: reqs=%d blocks=%d bytes~%.1fGB read_ms=%.0f "
                "pin_fill_ms=%.0f gpu_exec_ms=%.0f scatter_ms=%.0f",
                len(items), nblk_tot, nblk_tot * 2.097152 / 1e3, read_ms,
                self._acc_pin_ms, gpu_ms, scatter_ms)
        nblk = sum(len(d) for (_, d, _) in items)
        logger.info(
            "round-kv LOAD batch: reqs=%d blocks=%d fail=%d read_ms=%.0f "
            "scatter_ms=%.0f total_ms=%.0f", len(items), nblk,
            sum(1 for r in results if not r), read_ms, scatter_ms,
            read_ms + scatter_ms)
        return results

    # ------------------------------------------------------------------
    # LOAD (pipelined) — non-blocking; load(layer i+1) || compute(layer i)
    # ------------------------------------------------------------------

    def enqueue_first_layer_prefetch(
            self, *, request_id: str, job_id: str, agent_round: int,
            num_blocks: int, predicted_need_ts: float, generation: int,
            src_block_offset: int = 0, slot_gen=None) -> bool:
        """Queue a best-effort CPU->NPU layer-0 prefetch; never block caller."""
        reject_reason = None
        if not self._shadow_tiering_experiment:
            reject_reason = "experiment-disabled"
        elif self._first_layer_registry is None:
            reject_reason = "registry-disabled"
        elif not self._is_npu:
            reject_reason = "not-npu"
        elif self._npu_transfer_effective_mode != "staging_per_layer":
            reject_reason = "not-pipelined"
        elif num_blocks <= 0:
            reject_reason = "no-blocks"
        elif predicted_need_ts <= time.time():
            reject_reason = "deadline-passed"
        if reject_reason is not None:
            if self._shadow_trace_intents:
                logger.info("shadow layer0 enqueue rejected job=%s reason=%s",
                            str(job_id)[:32], reject_reason)
            return False
        if self._first_layer_prefetch_thread is None:
            self._first_layer_prefetch_thread = threading.Thread(
                target=self._first_layer_prefetch_loop,
                daemon=True, name="RoundKVFirstLayerPrefetch")
            self._first_layer_prefetch_thread.start()
        item = (str(request_id), str(job_id), int(agent_round),
                int(num_blocks), float(predicted_need_ts), int(generation),
                int(src_block_offset), list(slot_gen) if slot_gen else None)
        try:
            self._first_layer_prefetch_q.put_nowait(item)
            return True
        except queue.Full:
            if self._shadow_trace_intents:
                logger.info("shadow layer0 enqueue rejected job=%s reason=queue-full",
                            str(job_id)[:32])
            return False

    def _first_layer_prefetch_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._first_layer_prefetch_q.get(timeout=0.2)
            except queue.Empty:
                if self._first_layer_registry is not None:
                    self._first_layer_registry.expire()
                continue
            try:
                self._prefetch_first_layer(*item)
            except Exception as e:
                logger.debug("shadow first-layer prefetch failed: %s", e)

    def _prefetch_first_layer(
            self, request_id: str, job_id: str, agent_round: int,
            num_blocks: int, predicted_need_ts: float, generation: int,
            src_block_offset: int, slot_gen) -> bool:
        import torch
        from .tiering_intent import StagedPrefix, TieringIntent

        missing = []
        if time.time() >= predicted_need_ts:
            missing.append("deadline-passed")
        if self._lru_store is None:
            missing.append("lru-store")
        if self._arena_view is None:
            missing.append("arena-view")
        if self._fused_layers is None:
            missing.append("fused-layers")
        if self._first_layer_registry is None:
            missing.append("registry")
        if missing:
            if self._shadow_trace_intents:
                logger.info("shadow layer0 prefetch rejected job=%s reason=%s",
                            job_id[:32], ",".join(missing))
            return False
        dummy_dst = list(range(num_blocks))
        load_item = ((job_id, dummy_dst, src_block_offset, slot_gen)
                     if slot_gen else
                     (job_id, dummy_dst, src_block_offset))
        handle = self._lru_store.load_batch_pin([load_item])
        if not handle.per_item_ok or not handle.per_item_ok[0]:
            handle.release()
            if self._shadow_trace_intents:
                logger.info("shadow layer0 prefetch missed CPU job=%s blocks=%d",
                            job_id[:32], num_blocks)
            return False
        nb = len(handle.slot_ids)
        if nb <= 0:
            handle.release()
            return False
        rest = tuple(self._arena_rest)
        stage = torch.empty((nb, 1, 2) + rest,
                            dtype=self._arena_dtype, device=self._device)
        size_bytes = stage.numel() * stage.element_size()
        if size_bytes > self._shadow_staging_capacity_bytes:
            handle.release()
            del stage
            return False
        pinned = None
        try:
            pinned = torch.empty((nb, 2) + rest,
                                 dtype=self._arena_dtype,
                                 device="cpu", pin_memory=True)
        except Exception:
            pass
        slot_ids_cpu = torch.tensor(handle.slot_ids, dtype=torch.int64)
        source = self._arena_view[slot_ids_cpu, 0].contiguous()
        stream = self._get_load_stream()
        with self._stream_context(stream):
            if pinned is not None:
                pinned.copy_(source)
                stage[:, 0].copy_(pinned, non_blocking=True)
            else:
                stage[:, 0].copy_(source, non_blocking=True)
            event = self._record_event(stream)
        if event is not None:
            event.synchronize()
        elif stream is not None:
            stream.synchronize()
        else:
            self._synchronize_device()
        valid = handle.post_load_validate()
        slots = tuple(int(value) for value in handle.slot_ids)
        gens = tuple(int(value) for value in handle.gens)
        handle.release()
        if not valid or time.time() >= predicted_need_ts:
            del stage
            if self._shadow_trace_intents:
                logger.info(
                    "shadow layer0 prefetch discarded job=%s valid=%s "
                    "deadline_passed=%s", job_id[:32], valid,
                    time.time() >= predicted_need_ts)
            return False
        intent = TieringIntent(
            action="DIRECT_TO_PREFILL", job_id=job_id,
            agent_round=agent_round, source_step=generation,
            admit_offset=1, predicted_need_ts=predicted_need_ts,
            generation=generation, prefix_blocks=nb)
        entry = StagedPrefix(
            intent=intent, slot_ids=slots, slot_gens=gens,
            size_bytes=size_bytes, payload=stage, release=lambda: None,
            created_ts=time.time())
        ok = self._first_layer_registry.put(entry)
        if ok:
            logger.info(
                "shadow layer0 prefetched req=%s job=%s round=%d blocks=%d "
                "bytes=%d need_in_ms=%.1f",
                request_id, job_id[:32], agent_round, nb, size_bytes,
                (predicted_need_ts - time.time()) * 1000.0)
        return ok

    def _get_load_stream(self):
        if self._load_stream is None and (self._is_cuda or self._is_npu):
            self._set_device_for_backend()
            self._load_stream = self._new_device_stream()
            if self._load_stream is not None:
                logger.info(
                    "round-kv LOAD stream enabled backend=%s device=%s",
                    self._device_type, self._device)
        return self._load_stream

    def _plan_request(self, job_id: str, dst_block_ids: list,
                      src_block_offset: int):
        """Validate coverage and return (dst_block_ids, [(path, fl, fh)])
        for the gap [src_off, src_off+n), contiguous across increments, or
        None on miss.  Computed ONCE per request so the per-layer driver
        loop only does get_slice + H2D."""
        n = len(dst_block_ids)
        if n <= 0:
            return None
        lo = int(src_block_offset)
        hi = lo + n
        if lo < 0:
            return None
        incs = self._list_increments(job_id)
        if not incs:
            return None
        pieces = []
        covered = lo
        for (s, e, path) in incs:
            if e <= lo or s >= hi:
                continue
            a = max(s, lo)
            b = min(e, hi)
            if a > covered:
                return None
            pieces.append((path, a - s, b - s))
            covered = b
        if covered < hi:
            return None
        return list(dst_block_ids), pieces

    def _plr_publish_remaining(self) -> None:
        """Unblock every forward waiter after driver completion/failure."""
        for layer_name, issued in self._plr_issued.items():
            if not issued.is_set():
                self._plr_events.setdefault(layer_name, None)
                issued.set()

    def _plr_set_driver_stage(self, stage: str, layer_name=None,
                              layer_index: int = -1) -> None:
        if not _LICHT_STALL_PROBE:
            return
        self._plr_driver_stage = stage
        self._plr_driver_layer_name = layer_name
        self._plr_driver_layer_index = int(layer_index)
        self._plr_driver_stage_started = time.monotonic()

    def _plr_driver_stack(self) -> str:
        driver = self._plr_driver
        ident = getattr(driver, "ident", None)
        if ident is None:
            return "<driver has no thread ident>"
        frame = sys._current_frames().get(ident)
        if frame is None:
            return "<driver frame unavailable>"
        return "".join(traceback.format_stack(frame)).rstrip()

    def _plr_log_slow_wait(self, layer_name: str, wait_started: float) -> None:
        names = list(self._kv_caches)
        try:
            requested_index = names.index(layer_name)
        except ValueError:
            requested_index = -1
        issued_names = [name for name, event in self._plr_issued.items()
                        if event.is_set()]
        driver = self._plr_driver
        stage_age = (time.monotonic() - self._plr_driver_stage_started
                     if self._plr_driver_stage_started else -1.0)
        logger.warning(
            "ROUNDKV-LAYER-STALL generation=%d wait_s=%.1f "
            "requested_index=%d requested_layer=%s issued=%d/%d "
            "last_issued=%s driver_alive=%s driver_index=%d "
            "driver_layer=%s driver_stage=%s stage_age_s=%.1f error=%r\n"
            "ROUNDKV-LAYER-STALL driver stack:\n%s",
            self._plr_generation, time.monotonic() - wait_started,
            requested_index, layer_name, len(issued_names),
            len(self._plr_issued), issued_names[-1] if issued_names else None,
            bool(driver and driver.is_alive()),
            self._plr_driver_layer_index, self._plr_driver_layer_name,
            self._plr_driver_stage, stage_age, self._plr_error,
            self._plr_driver_stack())

    def _start_load_npu_staging_per_layer(
            self, items: list, prefetch_keys=None) -> None:
        if (self._lru_store is None or self._fused_fn is None
                or self._fused_layers is None):
            raise RuntimeError("per-layer staged scatter is unavailable")
        bh = self._lru_store.load_batch_pin(items)
        if not bh.slot_ids:
            bh.release()
            self._plr_active = False
            return
        cached_first_layer = {}
        if (self._first_layer_registry is not None and prefetch_keys
                and len(prefetch_keys) == len(items)):
            for index, key in enumerate(prefetch_keys):
                begin, end = bh.item_ranges[index]
                if begin < 0 or end <= begin:
                    continue
                entry = self._first_layer_registry.consume(
                    job_id=str(key[0]), agent_round=int(key[1]),
                    slot_ids=bh.slot_ids[begin:end],
                    slot_gens=bh.gens[begin:end])
                if entry is not None:
                    cached_first_layer[index] = (entry, begin, end)
                    if self._shadow_trace_intents:
                        logger.info(
                            "shadow layer0 consumed job=%s round=%d blocks=%d",
                            str(key[0])[:32], int(key[1]), end - begin)
        self._plr_generation += 1
        generation = self._plr_generation
        self._plr_handle = bh
        self._plr_events = {}
        self._plr_issued = {
            name: threading.Event() for name in self._kv_caches
        }
        self._plr_gate = threading.Semaphore(0)
        self._plr_gate_released = set()
        self._plr_error = None
        self._plr_active = True
        self._plr_set_driver_stage("thread_starting")
        driver = threading.Thread(
            target=self._npu_staging_per_layer_driver,
            args=(list(items), bh, generation, cached_first_layer), daemon=True,
            name="RoundKVNpuLayerStage")
        self._plr_driver = driver
        driver.start()

    def _npu_staging_per_layer_driver(
            self, items: list, bh, generation: int,
            cached_first_layer=None) -> None:
        """Issue one layer at a time on the NPU copy stream."""
        import torch

        self._plr_set_driver_stage("set_device")
        self._set_device_for_backend()
        self._plr_set_driver_stage("get_load_stream")
        stream = self._get_load_stream()
        cpu_refs = []
        cached_first_layer = cached_first_layer or {}
        cached_positions = {
            position
            for _entry, begin, end in cached_first_layer.values()
            for position in range(begin, end)
        }
        last_event = None
        try:
            nb = len(bh.slot_ids)
            self._plr_set_driver_stage("build_indices")
            slot_ids = torch.tensor(bh.slot_ids, dtype=torch.int64)
            dst_idx = torch.tensor(bh.dst_block_ids, dtype=torch.int64,
                                   device=self._device)
            self._plr_src = slot_ids
            self._plr_dst = dst_idx
            rest = tuple(self._arena_rest)
            layer_block_bytes = (
                2 * self._fused_P * self._fused_layers[0].element_size())
            cap_blocks = max(self._stage_cap_bytes // layer_block_bytes, 1)
            stage_blocks = min(nb, cap_blocks)
            staging = torch.empty(
                (stage_blocks, 1, 2) + rest, dtype=self._arena_dtype,
                device=self._device)
            pinned_stage = None
            if nb <= cap_blocks:
                try:
                    pinned_stage = torch.empty(
                        (stage_blocks, 2) + rest, dtype=self._arena_dtype,
                        device="cpu", pin_memory=True)
                except Exception as e:
                    logger.debug("round-kv NPU pinned pipeline stage unavailable: %s",
                                 e)

            for li, (layer_name, layer) in enumerate(zip(
                    self._kv_caches, self._fused_layers)):
                if li:
                    self._plr_set_driver_stage(
                        "gate_acquire", layer_name, li)
                    self._plr_gate.acquire()
                    if generation != self._plr_generation:
                        return
                    if last_event is not None:
                        self._plr_set_driver_stage(
                            "previous_event_synchronize", layer_name, li)
                        last_event.synchronize()
                    else:
                        self._plr_set_driver_stage(
                            "device_synchronize", layer_name, li)
                        self._synchronize_device()
                    cpu_refs.clear()

                with self._stream_context(stream):
                    if li == 0:
                        for entry, begin, end in cached_first_layer.values():
                            cached_stage = entry.payload
                            take = end - begin
                            if cached_stage.shape[0] != take:
                                continue
                            self._plr_set_driver_stage(
                                "cached_fused_scatter", layer_name, li)
                            self._fused_fn(
                                cached_stage, dst_idx[begin:end], [layer],
                                take, 1, self._arena_dim,
                                self._fused_NBLK, self._fused_P)
                    positions = (list(range(nb)) if li > 0 else
                                 [p for p in range(nb)
                                  if p not in cached_positions])
                    for pos_start in range(0, len(positions), cap_blocks):
                        pos = positions[pos_start:pos_start + cap_blocks]
                        take = len(pos)
                        if take <= 0:
                            continue
                        self._plr_set_driver_stage(
                            "arena_gather", layer_name, li)
                        src_cpu = self._arena_view[
                            slot_ids[pos], li].contiguous()
                        stage = staging[:take]
                        if pinned_stage is not None:
                            self._plr_set_driver_stage(
                                "host_to_pinned", layer_name, li)
                            pinned_stage[:take].copy_(src_cpu)
                            self._plr_set_driver_stage(
                                "h2d_copy", layer_name, li)
                            stage[:, 0].copy_(pinned_stage[:take],
                                              non_blocking=True)
                        else:
                            self._plr_set_driver_stage(
                                "h2d_copy", layer_name, li)
                            stage[:, 0].copy_(src_cpu, non_blocking=True)
                        self._plr_set_driver_stage(
                            "fused_scatter", layer_name, li)
                        self._fused_fn(
                            stage, dst_idx[pos], [layer], take, 1,
                            self._arena_dim, self._fused_NBLK,
                            self._fused_P)
                        if pinned_stage is None:
                            cpu_refs.append(src_cpu)
                    self._plr_set_driver_stage(
                        "record_event", layer_name, li)
                    last_event = self._record_event(stream)
                self._plr_events[layer_name] = last_event
                self._plr_issued[layer_name].set()
                self._plr_set_driver_stage(
                    "issued", layer_name, li)

                # The next layer's gate synchronizes last_event before any
                # cached tensor can be dropped. A one-layer model reaches the
                # final synchronize below instead.
                if li > 0 and cached_first_layer:
                    for entry, _begin, _end in cached_first_layer.values():
                        entry.release()
                    cached_first_layer.clear()

            if last_event is not None:
                self._plr_set_driver_stage(
                    "final_event_synchronize",
                    self._plr_driver_layer_name,
                    self._plr_driver_layer_index)
                last_event.synchronize()
            else:
                self._synchronize_device()
            cpu_refs.clear()
            if cached_first_layer:
                for entry, _begin, _end in cached_first_layer.values():
                    entry.release()
                cached_first_layer.clear()
            self._log_npu_transfer_active("load")
            logger.info(
                "round-kv STAGING-PER-LAYER pipeline: reqs=%d blocks=%d "
                "layers=%d stage_blocks=%d",
                len(items), len(bh.slot_ids), self._arena_nL, stage_blocks)
        except Exception as e:
            self._plr_error = e
            try:
                if stream is not None:
                    stream.synchronize()
                else:
                    self._synchronize_device()
            except Exception:
                pass
            self._npu_fallback_to_torch(
                "staging_per_layer_pipeline_scatter", e)
            try:
                self._load_batch_arena_lru(items)
                self._synchronize_device()
            except Exception as fallback_error:
                logger.warning(
                    "round-kv staging_per_layer torch retry failed: %s",
                    fallback_error)
        finally:
            if cached_first_layer:
                for entry, _begin, _end in cached_first_layer.values():
                    entry.release()
                cached_first_layer.clear()
            self._plr_set_driver_stage("publish_remaining")
            self._plr_publish_remaining()
            self._plr_set_driver_stage("finished")

    def start_load_pipelined(self, items: list, prefetch_keys=None) -> None:
        """★ 逐层流水加载: 在 copy stream 上把整波各层的 arena 直读 scatter 一次性
        发出 (各记一个 CUDA event), 立即返回; forward 每层前 wait_layer(layer) 让
        compute stream 等该层 event → 第 i 层算时 copy stream 已在搬第 i+1 层, 重叠.

        每个 producer forward 都调: 空 items 只 deactivate (wait_layer 变 no-op).
        前提: LRU + per-layer 直读 kernel 可用; 否则回退批量 load_batch (同步, 不流水).
        """
        # 上一波先收尾 (unpin), 防 pin 泄漏
        if self._plr_active:
            self.finish_pipelined()
        if not self.ready or not items:
            self._plr_active = False
            self._plr_events = {}
            self._plr_handle = None
            self._plr_issued = {}
            self._plr_gate = None
            self._plr_driver = None
            return
        if (self._is_npu and self._npu_transfer_effective_mode
                == "staging_per_layer"):
            try:
                self._start_load_npu_staging_per_layer(
                    items, prefetch_keys=prefetch_keys)
            except Exception as e:
                self._npu_fallback_to_torch(
                    "staging_per_layer_pipeline_setup", e)
                self._plr_active = False
                self.load_batch(items)
            return
        # 回退: 非 CUDA / 无 LRU / 无 per-layer kernel / 直读未就绪
        if (not self._is_cuda or self._lru_store is None
                or self._arena_direct_layer_fn is None
                or self._arena_direct_fn is None):
            self._plr_active = False
            self.load_batch(items)
            return
        try:
            self._start_load_arena_pipelined(items)
        except Exception as e:  # pragma: no cover
            logger.warning("round-kv PIPELINE start failed (%s); fallback "
                           "batched", e)
            self._plr_active = False
            self._plr_events = {}
            self._plr_handle = None
            self.load_batch(items)

    def _start_load_arena_pipelined(self, items: list) -> None:
        import torch
        # 上一波逐层总耗时 (event 已完成, 不阻塞)
        if self._plr_pipe_ev is not None:
            try:
                _e0, _e1, _gb = self._plr_pipe_ev
                _ms = _e0.elapsed_time(_e1)
                logger.info(
                    "round-kv PIPELINE gpu(prev): %.2fGB layer_scatter_ms=%.1f "
                    "(%.1f GB/s, 与 forward 重叠)", _gb, _ms,
                    (_gb / (_ms / 1e3)) if _ms else 0.0)
            except Exception:
                pass
            self._plr_pipe_ev = None

        _t0 = time.time()
        # 1) resolve + pin 整波 (含跨 job 4 元组), 一次
        bh = self._lru_store.load_batch_pin(items)
        nblk = len(bh.slot_ids)
        if nblk == 0:
            bh.release()                 # 无可复用块 -> 不流水, forward 全重算
            self._plr_active = False
            self._plr_events = {}
            self._plr_handle = None
            return
        src_slots = torch.tensor(bh.slot_ids, dtype=torch.int64,
                                 device=self._device)
        dst_idx = torch.tensor(bh.dst_block_ids, dtype=torch.int64,
                               device=self._device)
        gb = nblk * self._slot_bytes / 1e9
        lstream = self._get_load_stream()
        events = {}
        e0 = e1 = None
        # 2) 逐层在 copy stream launch per-layer scatter + 记 event
        with torch.cuda.stream(lstream):
            e0 = torch.cuda.Event(enable_timing=True)
            e0.record(lstream)
            for i, ln in enumerate(self._arena_direct_layer_names):
                layer_ptr = int(self._arena_direct_layers[i].data_ptr())
                self._arena_direct_layer_fn(
                    int(self._arena_addr), src_slots, dst_idx, layer_ptr,
                    nblk, self._arena_nL, i, self._arena_dim,
                    self._arena_direct_NBLK, self._arena_direct_P)
                ev = torch.cuda.Event()
                ev.record(lstream)
                events[ln] = ev
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record(lstream)
        # ★ 关键: 索引 tensor 被 copy stream 跨 32 层引用, 必须 (1) record_stream
        # 告诉 allocator copy stream 在用, (2) 留活到 finish_pipelined (forward 后).
        # 否则函数返回即被复用覆写 → scatter 读乱 slot 越界 → 下个 gemm 爆 CUBLAS.
        try:
            src_slots.record_stream(lstream)
            dst_idx.record_stream(lstream)
        except Exception:
            pass
        self._plr_src = src_slots
        self._plr_dst = dst_idx
        self._plr_events = events
        self._plr_handle = bh
        self._plr_active = True
        self._plr_pipe_ev = (e0, e1, gb)
        logger.info(
            "round-kv PIPELINE start: reqs=%d blocks=%d GB=%.2f layers=%d "
            "issue_ms=%.0f (copy stream, 逐层 event)",
            len(items), nblk, gb, len(events), (time.time() - _t0) * 1000.0)

    def wait_layer(self, layer_name: str) -> None:
        """forward 每层前调: 让 compute stream 等该层 copy event (GPU 侧等, 不阻塞
        CPU). 第 i 层算时 copy stream 已在搬后面的层, 实现重叠. 无流水时 no-op."""
        if not self._plr_active:
            return
        issued = self._plr_issued.get(layer_name)
        if issued is not None:
            if _LICHT_STALL_PROBE:
                wait_started = time.monotonic()
                timeout = max(_LICHT_STALL_TIMEOUT_S, 0.1)
                while not issued.wait(timeout=timeout):
                    self._plr_log_slow_wait(layer_name, wait_started)
            else:
                issued.wait()
        ev = self._plr_events.get(layer_name)
        if ev is not None:
            self._current_stream_wait_event(ev)
        if (issued is not None and self._plr_gate is not None
                and layer_name not in self._plr_gate_released):
            self._plr_gate_released.add(layer_name)
            self._plr_gate.release()

    def finish_pipelined(self) -> None:
        """forward 后调 (wait_for_save): 确保各层 copy 真完成 → post-load gen 校验
        → unpin. 必须等 copy 完成再 unpin: 否则 pin 早释放, slot 可能被淘+复用,
        而 copy stream 还在读它 → 脏数据. 此时 copy(~百 ms) 早被 forward 盖掉, 同步
        最后一层 event 通常 ~0 等待."""
        if not self._plr_active:
            return
        bh = self._plr_handle
        driver = self._plr_driver
        # If a model skipped a wait hook, let the driver drain before cleanup.
        if driver is not None and driver.is_alive():
            gate = self._plr_gate
            if gate is not None:
                for _ in self._kv_caches:
                    gate.release()
            driver.join()
        events = dict(self._plr_events)
        self._plr_active = False
        self._plr_events = {}
        self._plr_handle = None
        self._plr_issued = {}
        self._plr_gate = None
        self._plr_gate_released = set()
        self._plr_driver = None
        if events:
            try:
                # 同步最后一层 copy event = 等所有 scatter 落地 (copy stream 顺序)
                next(reversed(events.values())).synchronize()
            except Exception:
                pass
        # copy 已全部落地, 索引 tensor 可释放 (留活到此防 forward 中被复用覆写)
        self._plr_src = None
        self._plr_dst = None
        self._plr_error = None
        if bh is None:
            return
        try:
            if not bh.post_load_validate():
                self._lru_postload_fail_count += 1
                import licht_arena_atomic as arena_atomic
                mismatch_details = []
                for slot_id, addr, expected_gen in zip(
                        bh.slot_ids, bh.slot_state_addrs, bh.gens):
                    current_gen = arena_atomic.get_gen(addr)
                    if current_gen == expected_gen:
                        continue
                    try:
                        refcnt = arena_atomic.refcnt_get(
                            self._lru_store._hdr.slot_refcnt_addr(slot_id))
                        is_free = self._lru_store._allocator.is_free(slot_id)
                    except Exception:
                        refcnt = -1
                        is_free = None
                    mismatch_details.append({
                        "slot": int(slot_id),
                        "expected_gen": int(expected_gen),
                        "current_gen": int(current_gen),
                        "pin": int(arena_atomic.get_pin(addr)),
                        "refcnt": int(refcnt),
                        "free": is_free,
                    })
                    if len(mismatch_details) >= 8:
                        break
                logger.error(
                    "round-kv PIPELINE post-load gen MISMATCH (canary,total=%d):"
                    " pin/evict 不变量被破坏 details=%s",
                    self._lru_postload_fail_count, mismatch_details)
        finally:
            bh.release()

    # ------------------------------------------------------------------
    # Lifecycle / cleanup
    # ------------------------------------------------------------------

    def has(self, job_id: str) -> bool:
        return os.path.exists(self._manifest_path(job_id))

    def delete(self, job_id: str) -> None:
        """Remove a job's whole increment history (trajectory end /
        eviction).  Best-effort."""
        # Stage 2 LRU dispatch
        if self._lru_store is not None:
            try:
                self._delete_lru(job_id)
            except Exception as e:  # pragma: no cover
                logger.debug("LRU delete failed job=%s: %s", job_id, e)
            self._last_stored.pop(job_id, None)
            self._inc_cache.pop(job_id, None)
            return
        with self._job_lock(job_id):
            self._last_stored.pop(job_id, None)
            self._inc_cache.pop(job_id, None)
            try:
                shutil.rmtree(self._job_dir(job_id))
            except FileNotFoundError:
                pass
            except OSError as e:  # pragma: no cover
                logger.debug("RoundKVStore.delete failed job=%s: %s",
                             job_id, e)
        # Phase A: clear reverse-index so this job's old slot mappings
        # no longer protect them in _arena_alloc.  Physical slots are
        # still occupied with this job's bytes (until bump overwrites),
        # but lookup() will miss (manifest gone) so they're effectively
        # free.
        with self._arena_lock:
            slots = self._job_to_slots.pop(str(job_id), None)
            if slots:
                for sid in slots:
                    cur = self._slot_to_inc.get(sid)
                    if cur is not None and cur[0] == str(job_id):
                        del self._slot_to_inc[sid]
            self._finished_jobs.discard(str(job_id))

    def mark_finished(self, job_id: str) -> None:
        """Phase A: scheduler signals the trajectory's last step has
        finished — the job's KV history is no longer needed.  We:
        (1) mark the job as finished so its slots are immediately
            considered overwritable in _arena_alloc (no longer
            protected even if inc_start==0),
        (2) asynchronously delete the manifest + reverse-index so
            lookup() stops returning hits.
        Best-effort: any errors are logged and swallowed so a buggy
        scheduler call can't kill the store."""
        if not job_id:
            return
        jid = str(job_id)
        with self._arena_lock:
            self._finished_jobs.add(jid)
        # Run the actual delete on a daemon thread so we don't block
        # the scheduler.  delete() takes per-job lock + rmtree -> ms
        # range, not worth blocking on.
        try:
            t = threading.Thread(target=self.delete, args=(jid,),
                                 daemon=True, name=f"RKVDel-{jid[:16]}")
            t.start()
        except Exception as e:  # pragma: no cover
            logger.debug("mark_finished thread launch failed job=%s: %s",
                         jid, e)

    def _is_protected(self, slot_id: int) -> bool:
        """Phase A: slot is protected iff it currently belongs to an
        ACTIVE (non-finished) job's HEAD increment (inc_start == 0).
        Head increment is the prompt prefix -> shared across rounds of
        the same job -> don't let bump overwrite it while the job is
        still running.  Caller must hold _arena_lock."""
        e = self._slot_to_inc.get(slot_id)
        if e is None:
            return False
        job_id, inc_start, _ = e
        if job_id in self._finished_jobs:
            return False
        return inc_start == 0

    def shutdown(self) -> None:
        self._stop.set()
        self._reclaim_shadow_cpu_pins(1 << 60)
        if self._first_layer_prefetch_thread is not None:
            self._first_layer_prefetch_thread.join(timeout=2.0)
        if self._first_layer_registry is not None:
            self._first_layer_registry.clear()
        for _ in self._threads:
            try:
                self._queue.put_nowait(None)
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=2.0)
        if self._load_pool is not None:
            try:
                self._load_pool.shutdown(wait=False)
            except Exception:
                pass
        self._promote_stop = True
        if self._promote_thread is not None:
            try:
                self._promote_q.put_nowait((
                    -1, next(self._promote_seq), None))
            except Exception:
                pass
            self._promote_thread.join(timeout=2.0)
        if self._ssd_tier is not None:
            try:
                self._ssd_tier.close()
            except Exception:
                pass
        if self._is_npu and self._arena_registered and self._arena_addr:
            try:
                from vllm.v1.core.sched.licht_v3.fused_scatter import (
                    unregister_npu_host_memory)
                unregister_npu_host_memory(self._arena_addr)
                logger.info("round-kv NPU DIRECT DMA UNREGISTERED: host=0x%x",
                            self._arena_addr)
            except Exception as e:
                logger.warning("round-kv NPU host unregister failed: %s", e)
            finally:
                self._arena_registered = False
                self._arena_device_addr = 0


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False
