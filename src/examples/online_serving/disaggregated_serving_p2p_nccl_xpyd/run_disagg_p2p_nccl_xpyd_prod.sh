#!/usr/bin/env bash

set -Eeuo pipefail

# Production launcher for P2P NCCL XpYd disaggregated serving.
# Example:
#   ./run_disagg_p2p_nccl_xpyd_prod.sh --prefill-gpus 0 --decode-gpus 1,2

MODEL_PATH="/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct"
PREFILL_GPUS="7"
DECODE_GPUS="4,5,6"

PROXY_DISCOVERY_HOST="0.0.0.0"
PROXY_DISCOVERY_PORT="${PROXY_DISCOVERY_PORT:-30001}"
PROXY_API_HOST="0.0.0.0"
PROXY_API_PORT="${PROXY_API_PORT:-10234}"

PROXY_IP_FOR_WORKERS="127.0.0.1"
PREFILL_HTTP_PORT_BASE="${PREFILL_HTTP_PORT_BASE:-20003}"
DECODE_HTTP_PORT_BASE="${DECODE_HTTP_PORT_BASE:-20005}"
PREFILL_KV_PORT_BASE="${PREFILL_KV_PORT_BASE:-21001}"
DECODE_KV_PORT_BASE="${DECODE_KV_PORT_BASE:-22001}"
# Avoid HCCL's fixed default ports (host 60001 / NPU 16666), which can
# collide with a stale or concurrent communicator. Explicit caller values
# take precedence; all launcher children inherit the selected ranges.
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60010-60110}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-16667-16767}"
# LICHT-V3 StepEvent channel: prefill scheduler PUBLISHes its per-step
# state here; the decode-side ShadowScheduler SUBSCRIBEs to run the
# K_queue (stage1/2) + step-time predictors.  prefill[i] binds base+i*2;
# decode[i] connects to the matching prefill (round-robin if D>P).
STEP_EVENT_PORT_BASE="${STEP_EVENT_PORT_BASE:-25001}"
# Independent predictor process. Decode PUSHes tiny round-finish events to
# base+i*2; the sidecar subscribes to the matching StepEvent port.
SHADOW_TOOL_EVENT_PORT_BASE="${SHADOW_TOOL_EVENT_PORT_BASE:-25002}"
SHADOW_INTENT_PORT_BASE="${SHADOW_INTENT_PORT_BASE:-26001}"

PREFILL_GPU_MEMORY_UTILIZATION=0.75
DECODE_GPU_MEMORY_UTILIZATION=0.95
# CUDA graph on the DECODE worker only (prefill stays --enforce-eager: graphs
# don't help variable-length chunked prefill and risk the long-ctx path).
# Decode-only cudagraph + eager-prefill is an officially supported P/D pattern
# (gpu_model_runner.py:~1680).  Default OFF (both eager, unchanged).  Enable
# with --decode-cuda-graph.  NOTE: capture needs spare VRAM; at gpu-mem-util
# 0.95 it may OOM at "Capturing CUDA graphs" — if so, lower
# DECODE_GPU_MEMORY_UTILIZATION to ~0.90.  Verify trace_replay outputs still
# match after enabling (correctness check that the KV-connector hooks captured
# cleanly).
DECODE_CUDA_GRAPH=true

# DistServe-style direct block migration mode.
# Decode actively pops bridge metadata and migrates blocks from prefill.
KV_SEND_TYPE="BLOCK_MIGRATE"
# LICHT cross-round KV reuse: when set to a host-shared dir (e.g.
# /dev/shm/licht_round_kv for a RAM/"CPU" tier, or an SSD mount), decode
# persists each finished round's full-sequence KV there and the next
# round's prefill loads that prefix straight into GPU (skipping recompute).
# Empty here = use the default below.  Under --licht-v3 it auto-enables
# at /dev/shm/licht_round_kv unless --no-round-kv is given.  Override with
# --round-kv-reuse-path PATH (also works without --licht-v3).
ROUND_KV_REUSE_PATH=""
ROUND_KV_DEFAULT_PATH="/dev/shm/licht_round_kv"
NO_ROUND_KV=false
# ---- SSD 三层存储 (最冷层, ssd_tier.py) ----
# CPU arena 驱逐时把活跃 job 的 inc 降级到 SSD (P1); prefill claim / decode
# Phase2 defer 时从 SSD promote 回 CPU (P2).  数据 = SSD 上单个 fallocate 大
# 文件 (SSD_PATH/arena.data), 账本元数据 = shm (SSD_META_PATH).  跨进程共享,
# prefill + decode 两端必须同一 PATH/META (两端同一 export 保证).  之前每次
# 手动 export, 现固化进脚本. 关掉: --no-ssd-tier.
SSD_TIER=true                                   # --no-ssd-tier 关
SSD_PATH="/remote-home/licht_ssd"             # SSD 数据文件目录; --ssd-path 改
SSD_META_PATH="/dev/shm/licht_ssd_meta"         # 账本 (shm)
SSD_GB="512"                                    # 数据文件大小; --ssd-gb 改
SSD_CAPTURE_MODE="${LICHT_SSD_CAPTURE_MODE:-direct}" # ring (SATA) / direct (NVMe)
# capture 暂存环 (decode->写进程 SHM SPSC 环) 每环大小 MB.  每个引擎进程建一个
# 环 (3 decode + 1 prefill), 环在 /dev/shm.  默认 512MB 太小: 驱逐突发瞬间灌爆
# -> 94% 环满丢 (2026-07-07 复盘: 盘平均只写 81MB/s 远未到上限, 瓶颈是突发+小环).
# 提到 5120MB(5GB): 3 decode 环峰值 ~15GB, 4 环兜底 ~20GB, 远小于 shm 空闲 ~100GB.
SSD_STAGE_MB="1024"                             # 每环暂存 MB; --ssd-stage-mb 改
# 洞成因探针 (2026-07-13): promote resolve 撞洞停下时记成因分布 (ht_miss=从没写/
# gen_mismatch=被淘复用/refcnt0=被淘或共享释放) + frontier。判"改 frontier vs 扩盘/
# 共享"该走哪条. 只读诊断, 周期打 SSD-HOLE-PROBE 日志. 测完置 false 关.
SSD_HOLE_PROBE=true
SSD_WRITER_ON=false
# 连续性 capture (Phase1a, 2026-07-14): 被淘的 inc 按 block 升序(边界优先)拷进 SSD
# 环、撞满即停, 让丢弃落在无害远尾而非边界 (救实测 28% 的 ① 洞). 不动驱逐顺序.
# A/B 用: true 开 / false 关(原 tail-first 逐 inc 拷). --ssd-contig-capture 开.
SSD_CONTIG_CAPTURE=true
# 收益闸门 (搬<算才 claim): 2026-07-05 用户决策默认【关】—— 慢盘上先保证
# SSD 端到端复用跑通, 再谈经济学.  开门 (=1): --ssd-gate.
SSD_GATE=false
# Layer-wise pipelined round-kv load: prefill loads layer i+1's reused
# prefix while computing layer i (vs the default: read+scatter all layers
# before the forward, blocking).  Off by default; enable with
# --round-kv-pipeline (or env LICHT_ROUND_KV_PIPELINE=1).
ROUND_KV_PIPELINE=true
# Diagnostic profiling of the round-kv load (contention probe + per-segment
# pin_copy/h2d/index timing).  Adds cuda syncs => slower; use only to find
# the bottleneck, then turn off.  Enable with --round-kv-profile.
ROUND_KV_PROFILE=false
# Background HBM headroom dual-probe (pure-H2D vs H2D+scatter, every ~30ms),
# to see how much DMA/SM bandwidth is available DURING the real forward.
# Diagnostic; adds a small constant load — turn off after.  Enable --hbm-probe.
HBM_PROBE=false
# Round-kv ASYNC load (default OFF): async parks requests for a variable
# load-dependent time, which breaks the LICHT-V3 admit predictor.  Default is
# SYNCHRONOUS (admit a batch -> load all their KV -> run together).  Pass
# --round-kv-async to experiment with the non-blocking async load.
ROUND_KV_ASYNC=false
# Round-kv RAW storage (default ON): store KV as contiguous .bin chunks and
# load via mmap + bulk H2D + GPU scatter (no safetensors, no strided read).
# Kills the read bottleneck.  --no-round-kv-raw -> old safetensors path (A/B).
ROUND_KV_RAW=true
# Round-kv ARENA (default ON): resident shared PINNED arena (LMCache-style).
# decode memcpys KV into a /dev/shm region that prefill cudaHostRegisters once,
# so a load is a DIRECT H2D (~24GB/s) — no per-load file read / mmap->pinned
# copy / page faults.  Supersedes RAW.  --no-round-kv-arena -> RAW .bin path.
# --round-kv-arena-gb N sizes the arena (default 400; ring-evicts oldest when
# full; prefill pays a one-time ~N/2 s cudaHostRegister at startup).
ROUND_KV_ARENA=true
ROUND_KV_ARENA_GB="${LICHT_ROUND_KV_ARENA_GB:-64}"
# DIAGNOSTIC: drain the GPU before each round-kv load + time it, to tell
# contention-with-prior-forward apart from op-inefficiency.  --round-kv-sync-first.
ROUND_KV_SYNC_FIRST=false
# Fused multi-layer scatter backend kernel: CUDA uses csrc/, Ascend/NPU uses
# csrc_npu/.  It replaces per-layer Python scatter with backend extension
# launches on the round-kv load path.  If the backend extension is not built,
# Python falls back to the old per-layer scatter with a clear warning.
ROUND_KV_FUSED=true
# CPU<->NPU round-kv data path. This is the single user-facing selector:
#   dma               registered CPU arena <-> paged KV via ACL DMA
#   staging           CPU <-> NPU staging + Ascend C fused scatter/gather
#   torch             final PyTorch copy/index baseline
#   staging_per_layer one-layer NPU staging + Ascend C fused scatter/gather;
#                     pipelined load overlaps layer i+1 with compute layer i.
# dma/staging/staging_per_layer fall back directly to torch, never to each other.
# Full NPU staged path under test: bounded per-layer NPU/CPU pinned staging,
# fused double-UB AscendC scatter/gather, and load/forward overlap.
ROUND_KV_TRANSFER_MODE="staging_per_layer"
# Keep the staged buffers bounded under gpu-memory-utilization=0.95. The
# allocation is one NPU layer stage plus one equally sized CPU pinned stage.
ROUND_KV_STAGE_MB="${LICHT_ROUND_KV_STAGE_MB:-512}"
# Background writers may write CPU arena/files in parallel, but only this many
# workers may occupy NPU gather/DMA resources at once. Start at one to protect
# forward latency; raise only after queue/latency profiling.
ROUND_KV_NPU_STORE_CONCURRENCY="${LICHT_ROUND_KV_NPU_STORE_CONCURRENCY:-1}"
ROUND_KV_WRITERS="${LICHT_ROUND_KV_WRITERS:-4}"
# Emits only slow-store and queue-backpressure diagnostics; unlike PROFILE it
# does not insert per-load synchronization.
ROUND_KV_PROBE=false
# One-run deadlock diagnosis. Emits only after a wait/task has made no
# progress for STALL_PROBE_TIMEOUT_S, including the exact layer and worker
# thread stacks. Set STALL_PROBE=false after the investigation.
STALL_PROBE=false
STALL_PROBE_TIMEOUT_S=10
# Stage 2 LRU arena (slot-paged bitmap alloc + per-job LRU + tail-first evict +
# self-heal, cross-process mutex + reader pin). Replaces the FIFO ring arena.
# --round-kv-lru to enable (opt-in until serving-validated).
# 注意: 必须小写 "true" — 下面 export 的判断是 [[ ... == "true" ]], 大写 True
# 不匹配会静默退回 FIFO arena (内容寻址 dedup 只在 LRU 路径生效, 会失效).
ROUND_KV_LRU=true
# Stage 6 内容寻址 dedup (LICHT_ARENA_CONTENT_ADDR): 全局 hash 表 + per-slot
# refcnt, 跨 job 共享 prefix 只存一份 (store 命中 refcnt++ 不重复分配 slot, 不
# 重复 D2H).  需 ROUND_KV_LRU=true.  prefill/decode 两端由同一 export 继承,
# 取值自动一致 (两端必须相同, 否则 .slot v1/v2 不匹配会毁数据).  默认关;
# --arena-content-addr 开启.  调试看 dedup 命中率: 额外 export LICHT_ARENA_DEBUG=1.
ARENA_CONTENT_ADDR=false
NO_ARENA_CONTENT_ADDR=false   # --no-arena-content-addr: opt out even under --licht-v3
# decode(consumer)也 cudaHostRegister arena → 走直读 kernel(无 GPU staging).
# 默认开. 关掉则 consumer 复用 load 走逐请求 staging, 把整段前缀一次性搬上 GPU,
# 长前缀(SWE-bench 等)在 gpu-mem-util~0.95 下 OOM(load_request CUDA OOM 刷屏).
# 代价: decode 启动多付一次 cudaHostRegister(256GB arena ~分钟级) + 双向 pin.
# --no-arena-consumer-direct 退回旧 consumer-mmap-only.
ARENA_CONSUMER_DIRECT=true
# P2 提带宽: mbind(MPOL_INTERLEAVE) 把 256GB arena 摊到所有 NUMA 节点, 缓解单节点
# 内存控制器饱和 (大复用 load 读 + store 写争用). 默认关 (拓扑相关, 单 GPU DMA 可能
# 跨 socket 反略降, 建议 A/B). --arena-numa-interleave 开.
ARENA_NUMA_INTERLEAVE=true
# Bind each worker to its GPU's local NUMA node (numactl) so pinned buffers
# and H2D transfers are node-local (~2x H2D on multi-socket boxes).  Defaults
# ON under --licht-v3; disable with --no-numa-bind, or force on standalone
# with --numa-bind.
NUMA_BIND=false
NO_NUMA_BIND=false
REQUEST_COMPLETION_TIMEOUT_S=600
GET_RETRY_TIMEOUT_S=60
GET_RETRY_INTERVAL_S=0.005

DTYPE="bfloat16"
# Keep 0 as "auto": use model's own max context length.
MAX_MODEL_LEN=0
MAX_NUM_BATCHED_TOKENS=125440
MAX_MODEL_LEN_EXPLICIT=false
MAX_NUM_BATCHED_TOKENS_EXPLICIT=false
ROPE_SCALING="${ROPE_SCALING:-}"
BRB_REFERENCE_FILE="${BRB_REFERENCE_FILE:-}"
BRB_OVERRIDE_FILE="${BRB_OVERRIDE_FILE:-}"
MODEL_PROFILE="llama-default"
MAX_NUM_SEQS=256
SEED=1024
LICHT=false
LICHT_V2=false
LICHT_V3=false
LICHT_V3_SHADOW_SIDECAR="${LICHT_V3_SHADOW_SIDECAR:-1}"
SHADOW_TIERING_EXPERIMENT=false
# Prefetch trigger policy: off (default), shadow (timeline prediction), eager
# (on waiting entry), or lookup (after scheduler tiered lookup resolves SSD).
PREFETCH_TIMING="${LICHT_V3_PREFETCH_TIMING:-off}"
ARENA_FOREIGN_SCAN=true
ARENA_FOREIGN_BUDGET_MS="${LICHT_ARENA_BG_FOREIGN_BUDGET_MS:-25}"
# --prefill-opt: FINAL optimal prefill stack (all env-gated, prefill-only):
#   shorts-first longcap_fcfs : shorts get priority + are UNcapped; longs are
#       throttled only when KV is near-full -- a new long is rejected if total
#       ACTUAL usage + its footprint would leave shorts less than
#       LICHT_SHORT_RESERVE (0.2) free (LICHT_LONGCAP_ORDER=short +
#       LICHT_LONG_THETA presence enables it). When KV is abundant longs flow
#       freely (replaces the old fixed "longs <= 30% footprint" cap, which
#       blocked longs even at low real usage).
#   C=5120 boundary           : short/long split (LICHT_LONG_C; also drives the
#       dynamic_chunk cstar).
#   reservation               : oldest waiting long gets a reserved slot so a
#       short flood can't starve it (LICHT_LONG_RESV=1).
#   FCFS-break                : a long that can't be admitted STOPS the long lane
#       (strict FCFS among longs; younger longs can't jump it) -> fixes the
#       big-prefix-long starvation (max 230->148) (LICHT_LONGCAP_FCFS_BREAK=1).
#   dynamic_chunk (mode F)    : per-step chunk size = sqrt(num/den) from calibrated
#       beta_r/b. num = re-read (brb*sum lam*D*C) + shared "big waits for shorts"
#       (T_short*sum lam*C / N_long); den = drag (W_soft * sum lam*D). T_short is
#       running shorts only; W_soft counts running shorts + waiting (SHORT_SET=all).
#       Cures mode E over-chunking (LICHT_DYN_CHUNK=F + SHORT_SET=all + BRB_FILE).
# vs fcfs: p50 47->3s (15x), p99/max higher (longs wait). Requires the LICHT-V2
# timeline scheduler (auto-enabled below). Off = no change to scheduling.
PREFILL_OPT=false
ASCEND_BASELINE=false         # same-codebase feature-off non-PD baseline
PREFILL_FCFS=false           # --prefill-fcfs: LICHT-V3 + pure-FCFS priority + 默认
                             # dynamic_chunk[C+kmax16] (no longcap); 叠加 --no-chunk
                             # 则整段 prefill. Diagnostic baseline; 与 --prefill-opt 互斥.
TEST_OLD=false               # --test: 与 --prefill-opt 叠加, 在当前代码上【近似复现】
                             # 旧方案 390b27a(F chunk + footprint OFF), 对比前缀暴跌.
NO_CHUNK=false               # --no-chunk: 关掉 chunked prefill (dynamic + 固定5242 都不要),
                             # 把 long_prefill_token_threshold 顶满 max_model_len -> 整个
                             # prompt 一次 prefill (不切). 可与 --prefill-opt 叠加(只关
                             # chunk, 调度不变), 做 "chunk vs 不chunk" 的干净 A/B.
LAPS=false                   # --laps: LAPS C_eff dual-queue prefill scheduler
LAPS_THRESHOLD=8192
PREFILL_SJFD=false           # --prefill-sjfd: 同 --prefill-fcfs 但 scheme=sjf_deadline
                             # (SJF + slowdown-deadline aging; s53 基线 M2)
FIXED_CHUNK=""               # --fixed-chunk N: 固定 chunk 基线 (s53 M1/M2). 关闭
                             # dynamic chunk, 用 --long-prefill-token-threshold N
                             # 实现 (与 5.2 prefill-only chunkN 语义同源).
LEGACY_RESERVATIONS=false    # --legacy-reservations: 967c2c6 reservation behavior.
PREFILL_OPT_THETA=0.3       # long-lane KV ceiling (head-of-line safe; sweep best)
PREFILL_OPT_LONGC=5120       # short/long boundary C (sweep best for break stack)
PREFILL_OPT_CLOW=2048        # dynamic_chunk mode F: smooth long/short band low (lambda=0 below)
PREFILL_OPT_CHIGH=5120       # dynamic_chunk mode F: smooth band high (lambda=1 above)
PREFILL_OPT_SHORT_RESERVE=0.2 # keep this fraction of KV free for shorts (lower = use more KV)

# Reactive decode load balancing. The proxy samples each decode worker's
# Prometheus scheduler gauges and routes new requests away from overloaded
# workers. Existing scheduler/Phase2 admission logic is unchanged.
LICHT_DECODE_LB="${LICHT_DECODE_LB:-1}"
LICHT_DECODE_LB_POLL_SECONDS="${LICHT_DECODE_LB_POLL_SECONDS:-5.0}"
LICHT_DECODE_LB_HIGH_WATERMARK="${LICHT_DECODE_LB_HIGH_WATERMARK:-32}"
LICHT_DECODE_LB_LOW_WATERMARK="${LICHT_DECODE_LB_LOW_WATERMARK:-12}"
LICHT_DECODE_LB_SUPPRESS_METRICS_LOG="${LICHT_DECODE_LB_SUPPRESS_METRICS_LOG:-1}"
export LICHT_DECODE_LB LICHT_DECODE_LB_POLL_SECONDS
export LICHT_DECODE_LB_HIGH_WATERMARK LICHT_DECODE_LB_LOW_WATERMARK

WAIT_TIMEOUT_SECONDS=1200
SHUTDOWN_GRACE_SECONDS=20
CLIENT_STOP_GRACE_SECONDS=20
# Monitoring dumps are merged and fsynced as large JSON files.  Give the
# first SIGINT path a separate, longer window so SIGTERM cannot interrupt the
# atomic monitoring_timestamps rename while it is still writing.
# Large prefill monitoring dumps can take several minutes to JSON-serialize,
# fsync, and atomically rename while the engine is shutting down.  Keep the
# workers in their SIGINT shutdown path long enough to finish; escalating to
# SIGTERM leaves monitoring_timestamps.tmp.* behind and loses the tail.
TIMESTAMP_FINALIZATION_TIMEOUT_SECONDS=900
FAIL_ON_WAIT_TIMEOUT=false
PYSPY_GIL=false
PYSPY_RATE=50

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYSPY_OUTPUT_DIR="${SCRIPT_DIR}/pyspy_profiles"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
LICHT_V3_CSRC_ARENA="${REPO_ROOT}/vllm/v1/core/sched/licht_v3/csrc_arena"
export PYTHONPATH="${REPO_ROOT}:${LICHT_V3_CSRC_ARENA}${PYTHONPATH:+:${PYTHONPATH}}"
TRACE_REPLAY_PATH="${REPO_ROOT}/trace_data/mixed"
# LICHT-V3 tool-time predictor bundle (tool_call_time): bash family → ML
# p50/p95, editor/submit family → bucket-median 查表.  Unset/missing →
# the predictor degrades to a constant fallback.  Override: --tool-predictor-dir.
TOOL_PREDICTOR_DIR="${REPO_ROOT}/tool_call_time/runs/run_2902_v2"
PROXY_SCRIPT="${SCRIPT_DIR}/disagg_proxy_p2p_nccl_xpyd_prod.py"
CLIENT_PID_FILE="${REPO_ROOT}/output/.multiturn_trace_client.pid"
STOP_CLIENT_ON_EXIT=true

PIDS=()
EXPECTED_TIMESTAMP_FILES=()
CLEANUP_REASON="unknown"
CLEANUP_STATUS=0

usage() {
  cat <<EOF
Usage:
  $0 [options]

Options:
  --model-path PATH            Model path (default: ${MODEL_PATH})
  --prefill-gpus IDS           Comma-separated prefill GPU IDs (default: ${PREFILL_GPUS})
  --decode-gpus IDS            Comma-separated decode GPU IDs (default: ${DECODE_GPUS})
  --proxy-discovery-host HOST  Proxy ZMQ bind host (default: ${PROXY_DISCOVERY_HOST})
  --proxy-discovery-port PORT  Proxy ZMQ bind port (default: ${PROXY_DISCOVERY_PORT})
  --proxy-api-host HOST        Proxy HTTP bind host (default: ${PROXY_API_HOST})
  --proxy-api-port PORT        Proxy HTTP bind port (default: ${PROXY_API_PORT})
  --proxy-ip-for-workers IP    Worker-visible proxy IP (default: ${PROXY_IP_FOR_WORKERS})
  --kv-send-type MODE          KV transfer mode, GET enables pull (default: ${KV_SEND_TYPE})
  --round-kv-reuse-path PATH   Host-shared dir for cross-round KV reuse
                               (e.g. /dev/shm/licht_round_kv).  Under
                               --licht-v3 this defaults to
                               ${ROUND_KV_DEFAULT_PATH}
  --no-round-kv                Disable cross-round KV reuse even under
                               --licht-v3 (for A/B comparison)
  --round-kv-transfer-mode MODE
                               CPU<->NPU transfer mode: dma, staging, torch,
                               or staging_per_layer (one-layer pipelined
                               staging). Default: ${ROUND_KV_TRANSFER_MODE}.
                               Optimized modes fall back directly to torch;
                               they never fall back to one another.
  --no-ssd-tier                Disable the SSD cold tier (default ON under
                               --licht-v3; demote CPU->SSD + promote SSD->CPU).
  --ssd-path DIR               SSD data-file dir (default: ${SSD_PATH}).
  --ssd-gb N                   SSD data-file size in GB (default: ${SSD_GB}).
  --ssd-stage-mb N             capture 暂存环每环 MB (default: ${SSD_STAGE_MB}; 每引擎一环, 在 shm).
  --ssd-capture-mode MODE      CPU eviction capture: direct for NVMe, ring for
                               the legacy SATA sidecar path (default: ${SSD_CAPTURE_MODE}).
  --ssd-gate                   Enable the promote benefit-gate (搬<算才搬).
                               Default OFF: always promote (2026-07-05 decision).
  --round-kv-pipeline          Layer-wise pipelined load: load layer i+1's
                               reused prefix while computing layer i (instead
                               of loading all layers before the forward).
                               Off by default; env LICHT_ROUND_KV_PIPELINE=1.
  --round-kv-profile           Diagnostic: log a contention probe + per-segment
                               (pin_copy/h2d/index) timing for each round-kv
                               load.  Adds cuda syncs (slower) — diagnostic
                               only.  Look for 'round-kv PROFILE:' in the log.
  --hbm-probe                  Diagnostic: background dual-probe measuring
                               pure-H2D (DMA) vs H2D+scatter (SM) bandwidth
                               available during the real forward.  Look for
                               'round-kv HBM-PROBE:' in the log.  Turn off after.
  --arena-content-addr         Stage 6 内容寻址 dedup: 跨 job 共享 prefix 只存一
                               份 (hash 表 + refcnt).  需 --round-kv-lru.  两端
                               自动一致 (同一 export 继承).  默认关.
  --no-arena-consumer-direct   decode 不 register arena (退回逐请求 staging).
                               默认 decode 也 register 走直读 (无 staging, 避免
                               长前缀复用 load 把整段搬 GPU 导致 CUDA OOM).
  --arena-numa-interleave      mbind arena 跨 NUMA 节点摊内存带宽 (缓解大复用
                               load 读 + store 写 争用单节点). 默认关, 拓扑相关,
                               建议 A/B 实测.
  --numa-bind                  Bind each worker to its GPU's local NUMA node
                               (numactl) for faster pinned H2D.  Defaults ON
                               under --licht-v3.
  --no-numa-bind               Disable NUMA binding even under --licht-v3
  --request-completion-timeout SECONDS
                               Timeout before forcing request KV cleanup
                               (default: ${REQUEST_COMPLETION_TIMEOUT_S})
  --get-retry-timeout SECONDS  Bridge/IPC retry timeout per request
                               (default: ${GET_RETRY_TIMEOUT_S})
  --get-retry-interval SECONDS Bridge/IPC retry polling interval
                               (default: ${GET_RETRY_INTERVAL_S})
  --py-spy-gil                Run every prefill/decode server under py-spy as
                               its parent; profile all Python subprocesses and
                               GIL-holding threads until shutdown.
  --py-spy-rate HZ            py-spy sample rate (default: ${PYSPY_RATE})
  --py-spy-output-dir DIR      Profile output directory
                               (default: ${PYSPY_OUTPUT_DIR})
  --max-model-len N            0=auto (follow model max context), >0=override
  --max-num-batched-tokens N   0=auto, >0=override
  --max-num-seqs N             Maximum concurrent sequences per worker
  --ascend-baseline            Four standalone Ascend vLLM replicas using the
                               same NPU set, native NPU prefix caching, and no
                               PD/LICHT/round-KV/SSD/custom prefill operators or
                               chunked prefill. Decode requests use reactive
                               waiting-first routing by default.
  --no-chunk                   关闭 chunked prefill (整 prompt 一次 prefill;
                               long_prefill_token_threshold=max_model_len).
                               可叠加 --prefill-opt(只关 chunk, 调度不变).
  --legacy-reservations        使用 967c2c6 的 reservation 逻辑，仅在当前
                               容量不足且未来可容纳时建立 reservation.
  --test                       与 --prefill-opt 叠加: 近似复现旧方案 390b27a
                               (F chunk + footprint OFF), 对比前缀暴跌.
                               [近似] scheduler.py 有非 env 改动, 100%一致用 worktree.
  --licht                      Enable LICHT algorithm switch
                               (prefill dynamic priority + decode FCFS)
  --licht-v2                   Enable LICHT-V2 (prefill timeline scheduler)
  --licht-v3                   Enable LICHT-V3 (LICHT-V2 timeline + the
                               tool/K_queue/step predictors)
  --shadow-tiering-experiment  Enable the experimental eligible-step shadow,
                               snapshot logging and KV tiering intents. Requires
                               --licht-v3; default off.
  --prefetch-timing MODE       Prefetch trigger: off, shadow, eager, or lookup
                               (default: ${PREFETCH_TIMING}).
  --arena-foreign-scan        Enable shared-arena background eviction of cold
                               KV written by the other prefill/decode process,
                               without enabling shadow tiering. Requires
                               --licht-v3; default off.
  --arena-foreign-budget-ms N Maximum time budget per foreign-arena scan slice
                               (default: ${ARENA_FOREIGN_BUDGET_MS})
  --tool-predictor-dir PATH    LICHT-V3 tool-time predictor bundle dir
                               (default: ${TOOL_PREDICTOR_DIR})
  --trace-replay-path PATH     Trace replay JSON path for workers
                               (default: ${TRACE_REPLAY_PATH})
  --wait-timeout SECONDS       Wait timeout for each worker endpoint (default: ${WAIT_TIMEOUT_SECONDS})
  --fail-on-wait-timeout       Exit launcher if any worker readiness check times out
                               (default: continue running and wait for Ctrl+C)
  --shutdown-grace-seconds N   Grace window per signal phase before force kill
                               (default: ${SHUTDOWN_GRACE_SECONDS})
  --timestamp-finalization-timeout-seconds N
                               Maximum time after SIGINT to wait for all
                               monitoring_timestamps tmp files to be atomically
                               finalized (default: ${TIMESTAMP_FINALIZATION_TIMEOUT_SECONDS})
  --client-pid-file PATH       PID file for multiturn_trace_client.py
                               (default: ${CLIENT_PID_FILE})
  --no-stop-client-on-exit     Do not signal client process on launcher exit
  --client-stop-grace-seconds N
                               Grace time for client shutdown before escalation
                               (default: ${CLIENT_STOP_GRACE_SECONDS})
  -h, --help                   Show this help

Notes:
  1) You can independently choose P and D GPU lists.
  2) Keep prefill/decode counts flexible; prefill remains round-robin and
     decode uses reactive waiting-first routing by default.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path)
      MODEL_PATH="$2"
      shift 2
      ;;
    --prefill-gpus)
      PREFILL_GPUS="$2"
      shift 2
      ;;
    --decode-gpus)
      DECODE_GPUS="$2"
      shift 2
      ;;
    --proxy-discovery-host)
      PROXY_DISCOVERY_HOST="$2"
      shift 2
      ;;
    --proxy-discovery-port)
      PROXY_DISCOVERY_PORT="$2"
      shift 2
      ;;
    --proxy-api-host)
      PROXY_API_HOST="$2"
      shift 2
      ;;
    --proxy-api-port)
      PROXY_API_PORT="$2"
      shift 2
      ;;
    --proxy-ip-for-workers)
      PROXY_IP_FOR_WORKERS="$2"
      shift 2
      ;;
    --kv-send-type)
      KV_SEND_TYPE="$2"
      shift 2
      ;;
    --round-kv-reuse-path)
      ROUND_KV_REUSE_PATH="$2"
      shift 2
      ;;
    --no-round-kv)
      NO_ROUND_KV=true
      shift
      ;;
    --round-kv-transfer-mode)
      ROUND_KV_TRANSFER_MODE="$2"
      shift 2
      ;;
    --no-ssd-tier)
      SSD_TIER=false
      shift
      ;;
    --ssd-path)
      SSD_PATH="$2"
      shift 2
      ;;
    --ssd-gb)
      SSD_GB="$2"
      shift 2
      ;;
    --ssd-stage-mb)
      SSD_STAGE_MB="$2"
      shift 2
      ;;
    --ssd-capture-mode)
      SSD_CAPTURE_MODE="$2"
      shift 2
      ;;
    --ssd-contig-capture)
      SSD_CONTIG_CAPTURE=true
      shift
      ;;
    --ssd-gate)
      SSD_GATE=true
      shift
      ;;
    --round-kv-pipeline)
      ROUND_KV_PIPELINE=true
      shift
      ;;
    --round-kv-profile)
      ROUND_KV_PROFILE=true
      shift
      ;;
    --hbm-probe)
      HBM_PROBE=true
      shift
      ;;
    --py-spy-gil)
      PYSPY_GIL=true
      shift
      ;;
    --py-spy-rate)
      PYSPY_RATE="$2"
      shift 2
      ;;
    --py-spy-output-dir)
      PYSPY_OUTPUT_DIR="$2"
      shift 2
      ;;
    --round-kv-async)
      ROUND_KV_ASYNC=true
      shift
      ;;
    --no-round-kv-raw)
      ROUND_KV_RAW=false
      shift
      ;;
    --no-round-kv-arena)
      ROUND_KV_ARENA=false
      shift
      ;;
    --round-kv-arena-gb)
      ROUND_KV_ARENA_GB="$2"
      shift 2
      ;;
    --round-kv-sync-first)
      ROUND_KV_SYNC_FIRST=true
      shift
      ;;
    --round-kv-fused)
      ROUND_KV_FUSED=true
      shift
      ;;
    --round-kv-lru)
      ROUND_KV_LRU=true
      shift
      ;;
    --arena-content-addr)
      ARENA_CONTENT_ADDR=true
      shift
      ;;
    --no-arena-content-addr)
      NO_ARENA_CONTENT_ADDR=true
      ARENA_CONTENT_ADDR=false
      shift
      ;;
    --no-arena-consumer-direct)
      ARENA_CONSUMER_DIRECT=false
      shift
      ;;
    --arena-numa-interleave)
      ARENA_NUMA_INTERLEAVE=true
      shift
      ;;
    --numa-bind)
      NUMA_BIND=true
      shift
      ;;
    --no-numa-bind)
      NO_NUMA_BIND=true
      NUMA_BIND=false
      shift
      ;;
    --decode-cuda-graph)
      DECODE_CUDA_GRAPH=true
      shift
      ;;
    --request-completion-timeout)
      REQUEST_COMPLETION_TIMEOUT_S="$2"
      shift 2
      ;;
    --get-retry-timeout)
      GET_RETRY_TIMEOUT_S="$2"
      shift 2
      ;;
    --get-retry-interval)
      GET_RETRY_INTERVAL_S="$2"
      shift 2
      ;;
    --max-model-len)
      MAX_MODEL_LEN="$2"
      MAX_MODEL_LEN_EXPLICIT=true
      shift 2
      ;;
    --max-num-batched-tokens)
      MAX_NUM_BATCHED_TOKENS="$2"
      MAX_NUM_BATCHED_TOKENS_EXPLICIT=true
      shift 2
      ;;
    --max-num-seqs)
      MAX_NUM_SEQS="$2"
      shift 2
      ;;
    --ascend-baseline|--ascend-pd-baseline)
      ASCEND_BASELINE=true
      shift
      ;;
    --licht)
      LICHT=true
      shift
      ;;
    --licht-v2)
      LICHT_V2=true
      shift
      ;;
    --licht-v3)
      LICHT_V3=true
      shift
      ;;
    --shadow-tiering-experiment)
      SHADOW_TIERING_EXPERIMENT=true
      PREFETCH_TIMING="shadow"
      shift
      ;;
    --prefetch-timing)
      PREFETCH_TIMING="$2"
      shift 2
      ;;
    --arena-foreign-scan)
      ARENA_FOREIGN_SCAN=true
      shift
      ;;
    --arena-foreign-budget-ms)
      ARENA_FOREIGN_BUDGET_MS="$2"
      shift 2
      ;;
    --prefill-opt)
      PREFILL_OPT=true
      shift
      ;;
    --prefill-fcfs)
      PREFILL_FCFS=true
      shift
      ;;
    --prefill-sjfd)
      PREFILL_SJFD=true
      shift
      ;;
    --fixed-chunk)
      FIXED_CHUNK="$2"
      shift 2
      ;;
    --laps)
      LAPS=true
      shift
      ;;
    --laps-threshold)
      LAPS_THRESHOLD="$2"
      shift 2
      ;;
    --no-chunk)
      NO_CHUNK=true
      shift
      ;;
    --legacy-reservations)
      LEGACY_RESERVATIONS=true
      shift
      ;;
    --test)
      TEST_OLD=true
      shift
      ;;
    --prefill-opt-theta)
      PREFILL_OPT_THETA="$2"
      shift 2
      ;;
    --tool-predictor-dir)
      TOOL_PREDICTOR_DIR="$2"
      shift 2
      ;;
    --trace-replay-path)
      TRACE_REPLAY_PATH="$2"
      shift 2
      ;;
    --wait-timeout)
      WAIT_TIMEOUT_SECONDS="$2"
      shift 2
      ;;
    --fail-on-wait-timeout)
      FAIL_ON_WAIT_TIMEOUT=true
      shift
      ;;
    --shutdown-grace-seconds)
      SHUTDOWN_GRACE_SECONDS="$2"
      shift 2
      ;;
    --timestamp-finalization-timeout-seconds)
      TIMESTAMP_FINALIZATION_TIMEOUT_SECONDS="$2"
      shift 2
      ;;
    --client-pid-file)
      CLIENT_PID_FILE="$2"
      shift 2
      ;;
    --no-stop-client-on-exit)
      STOP_CLIENT_ON_EXIT=false
      shift
      ;;
    --client-stop-grace-seconds)
      CLIENT_STOP_GRACE_SECONDS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ "${ASCEND_BASELINE}" == "true" ]]; then
  baseline_conflicts=()
  [[ "${LICHT}" == "true" ]] && baseline_conflicts+=(--licht)
  [[ "${LICHT_V2}" == "true" ]] && baseline_conflicts+=(--licht-v2)
  [[ "${LICHT_V3}" == "true" ]] && baseline_conflicts+=(--licht-v3)
  [[ "${PREFILL_OPT}" == "true" ]] && baseline_conflicts+=(--prefill-opt)
  [[ "${PREFILL_FCFS}" == "true" ]] && baseline_conflicts+=(--prefill-fcfs)
  [[ "${PREFILL_SJFD}" == "true" ]] && baseline_conflicts+=(--prefill-sjfd)
  [[ "${LAPS}" == "true" ]] && baseline_conflicts+=(--laps)
  [[ "${SHADOW_TIERING_EXPERIMENT}" == "true" ]] &&
    baseline_conflicts+=(--shadow-tiering-experiment)
  [[ "${TEST_OLD}" == "true" ]] && baseline_conflicts+=(--test)
  if [[ ${#baseline_conflicts[@]} -gt 0 ]]; then
    echo "--ascend-baseline cannot be combined with: ${baseline_conflicts[*]}" >&2
    exit 2
  fi

  # Normalize every feature toggle before any store, sidecar, or worker can
  # observe it. The normal optimized path is untouched when this mode is off.
  KV_SEND_TYPE="NONE"
  NO_ROUND_KV=true
  ROUND_KV_REUSE_PATH=""
  ROUND_KV_PIPELINE=false
  ROUND_KV_PROFILE=false
  HBM_PROBE=false
  ROUND_KV_ASYNC=false
  ROUND_KV_RAW=false
  ROUND_KV_ARENA=false
  ROUND_KV_SYNC_FIRST=false
  ROUND_KV_FUSED=false
  ROUND_KV_LRU=false
  ROUND_KV_PROBE=false
  STALL_PROBE=false
  ARENA_CONTENT_ADDR=false
  ARENA_CONSUMER_DIRECT=false
  ARENA_NUMA_INTERLEAVE=false
  SSD_TIER=false
  SSD_WRITER_ON=false
  NUMA_BIND=false
  NO_NUMA_BIND=true
  NO_CHUNK=true
fi

if [[ "${PREFETCH_TIMING}" == "shadow" || "${PREFETCH_TIMING}" == "early_eager" ]]; then
  # early_eager (A6, s53) rides the shadow sidecar/arena pipeline: same
  # arrival-hint visibility, naive deadlines, no replay refresh.
  SHADOW_TIERING_EXPERIMENT=true
fi

if [[ "${LAPS}" == "true" ]]; then
  [[ "${LICHT_V3}" == "true" ]] || {
    echo "--laps requires --licht-v3" >&2; exit 2;
  }
  [[ "${PREFILL_OPT}" != "true" && "${PREFILL_FCFS}" != "true" && "${PREFILL_SJFD}" != "true" ]] || {
    echo "--laps cannot be combined with --prefill-opt/--prefill-fcfs/--prefill-sjfd" >&2; exit 2;
  }
  [[ "${SHADOW_TIERING_EXPERIMENT}" != "true" ]] || {
    echo "--laps cannot be combined with --shadow-tiering-experiment" >&2; exit 2;
  }
  NO_CHUNK=true
fi

if [[ "${SHADOW_TIERING_EXPERIMENT}" == "true" && "${LICHT_V3}" != "true" ]]; then
  echo "--shadow-tiering-experiment requires --licht-v3" >&2
  exit 2
fi

if [[ "${PREFILL_FCFS}" == "true" && "${PREFILL_SJFD}" == "true" ]]; then
  echo "--prefill-fcfs and --prefill-sjfd are mutually exclusive" >&2
  exit 2
fi
if [[ -n "${FIXED_CHUNK}" ]]; then
  if [[ "${NO_CHUNK}" == "true" ]]; then
    echo "--fixed-chunk cannot be combined with --no-chunk" >&2
    exit 2
  fi
  if [[ "${PREFILL_OPT}" == "true" || "${LAPS}" == "true" ]]; then
    echo "--fixed-chunk is for the fcfs/sjfd fixed-chunk baselines only" >&2
    exit 2
  fi
fi

case "${PREFETCH_TIMING}" in
  off|shadow|eager|lookup|early_eager) ;;
  *)
    echo "--prefetch-timing must be one of: off, shadow, eager, lookup, early_eager" >&2
    exit 2
    ;;
esac

case "${ROUND_KV_TRANSFER_MODE}" in
  dma|staging|torch|staging_per_layer)
    ;;
  *)
    echo "Invalid --round-kv-transfer-mode: ${ROUND_KV_TRANSFER_MODE}" >&2
    echo "Expected one of: dma, staging, torch, staging_per_layer" >&2
    exit 2
    ;;
esac
# Remove the two superseded controls so inherited shell state cannot produce
# an ambiguous configuration. Workers consume only this normalized selector.
export LICHT_ROUND_KV_TRANSFER_MODE="${ROUND_KV_TRANSFER_MODE}"
export LICHT_ROUND_KV_STAGE_MB="${ROUND_KV_STAGE_MB}"
export LICHT_ROUND_KV_NPU_STORE_CONCURRENCY="${ROUND_KV_NPU_STORE_CONCURRENCY}"
export LICHT_ROUND_KV_WRITERS="${ROUND_KV_WRITERS}"
export LICHT_ROUND_KV_LOAD_WORKERS="${LICHT_ROUND_KV_LOAD_WORKERS:-12}"
export LICHT_ROUND_KV_HOST_COPY_CHUNK_MB="${LICHT_ROUND_KV_HOST_COPY_CHUNK_MB:-32}"
if [[ "${ROUND_KV_PROBE}" == "true" ]]; then
  export LICHT_PROBE=1
fi
if [[ "${STALL_PROBE}" == "true" ]]; then
  export LICHT_STALL_PROBE=1
  export LICHT_STALL_TIMEOUT_S="${STALL_PROBE_TIMEOUT_S}"
fi

# Production HCCL path: decode posts recv/scatter work to a per-peer queue so
# its scheduler can keep polling bridge-ready requests.  Prefill gives the
# previous batch's transfers priority before starting another large forward;
# otherwise HCCL and a 170k-token activation compete for HBM/runtime resources.
export LICHT_HCCL_ASYNC_RECV="${LICHT_HCCL_ASYNC_RECV:-1}"
# Block-major D2H/H2D keeps Phase2 source release bounded, so prefill no
# longer needs to drain every bridge/send before starting its next step.
# Set LICHT_HCCL_TRANSFER_BARRIER=1 for a conservative diagnostic fallback.
export LICHT_HCCL_TRANSFER_BARRIER="${LICHT_HCCL_TRANSFER_BARRIER:-0}"
export LICHT_HCCL_TRANSFER_BARRIER_TIMEOUT_S="${LICHT_HCCL_TRANSFER_BARRIER_TIMEOUT_S:-15}"
# High-volume per-request metadata and HCCL timing logs are off in production.
# Enable both temporarily with:
#   LICHT_P2P_DIAGNOSTICS=1 bash run_disagg_p2p_nccl_xpyd_prod.sh ...
export LICHT_P2P_DIAGNOSTICS="${LICHT_P2P_DIAGNOSTICS:-0}"
export LICHT_HCCL_PROFILE="${LICHT_HCCL_PROFILE:-0}"
# Bound large-request staging to two reusable buffers per side.  Without this,
# a long request allocates one multi-GiB contiguous tensor before HCCL starts;
# that allocator stall is invisible in send_ms and delays the matching recv.
export LICHT_HCCL_PIPELINE="${LICHT_HCCL_PIPELINE:-1}"
export LICHT_HCCL_PIPELINE_MB="${LICHT_HCCL_PIPELINE_MB:-1024}"
export LICHT_HCCL_PIPELINE_MIN_MB="${LICHT_HCCL_PIPELINE_MIN_MB:-256}"
export LICHT_HCCL_FUSED_STAGING_MB="${LICHT_HCCL_FUSED_STAGING_MB:-1024}"
# The bounded pipeline removes the old large-contiguous-staging cliff, so a
# scheduler step can coalesce requests into a few GiB instead of paying one
# HCCL rendezvous for every 448 MiB of KV.
export LICHT_HCCL_BATCH_MAX_MB="${LICHT_HCCL_BATCH_MAX_MB:-4096}"
# Pipeline buffers and chunked MLP activations are bounded and reusable.  Do
# not purge their allocator cache after every wave; doing so adds 5-7 seconds
# to the first MLP layer of the next large prefill.
export LICHT_HCCL_BARRIER_EMPTY_CACHE="${LICHT_HCCL_BARRIER_EMPTY_CACHE:-0}"
export LICHT_NPU_MLP_CHUNK_TOKENS=0
# Ascend eager-prefill attention: use the shape-flexible fusion kernel by
# default. Set LICHT_NPU_PREFILL_FUSION_ATTN=0 for the legacy ATB path.
export LICHT_NPU_PREFILL_FUSION_ATTN="${LICHT_NPU_PREFILL_FUSION_ATTN:-1}"

# Bug A fix: the 128x128 compressed causal mask is content-constant every
# step; rebuilding + reassigning it churns device memory that an in-flight
# async prefix-v2 kernel may still be reading -> intermittent ATB
# "invalid compress mask" crash.  Cache one persistent tensor and reuse it.
# Set LICHT_CACHE_PREFIX_MASK=0 for the original per-step rebuild.
export LICHT_CACHE_PREFIX_MASK="${LICHT_CACHE_PREFIX_MASK:-1}"

# LICHT-V3 = LICHT-V2 timeline + the three predictors.  The K_queue
# (stage1/2) and step-time predictors live in the decode-side
# ShadowScheduler, which only initialises when this env var is set.
# Without it, only the tool-time predictor (v3_predictions.jsonl) writes;
# v3_shadow_predictions.jsonl and v3_step_time.jsonl stay empty.  Export
# so the decode worker (a setsid child) inherits it.
if [[ "${LICHT_V3}" == "true" ]]; then
  export LICHT_V3_PREFETCH_TIMING="${PREFETCH_TIMING}"
  # Never run model inference/simulation inside an engine process.
  export LICHT_V3_USE_SHADOW_SCHED=0
  # Step critical-path timing is general LICHT-V3 observability.  Keep it
  # independent of the optional SSD shadow-tiering experiment so A/B runs
  # retain comparable scheduler/KV/forward/postprocess phase breakdowns.
  export LICHT_STEP_PHASE_TRACE="${LICHT_STEP_PHASE_TRACE:-1}"
  # Stage-1 predicts arrival at EngineCore's next input-drain boundary, not
  # merely tool completion.  Stage-2 observations continuously replace this
  # cold-start margin with per-tool-bucket measurements in the sidecar.
  if [[ "${SHADOW_TIERING_EXPERIMENT}" == "true" ]]; then
    export LICHT_V3_SHADOW_TIERING_EXPERIMENT=1
    # N+5 replay starts from the scheduler's already-committed LICHT timeline.
    # Rebuilding it from the post-allocation free count loses imminent release
    # events and causes systematic false negatives under high load.
    export LICHT_V3_REPLAY_AUTHORITATIVE_FIRST_TIMELINE=1
    export LICHT_V3_REPLAY_EXACT_DEGENERATE=1
    export LICHT_V3_SHADOW_PROMOTE_QUEUE="${LICHT_V3_SHADOW_PROMOTE_QUEUE:-128}"
    # Exact proxy hashes and Phase2 repairs must not be trapped behind early
    # manifest speculation. Background ranges are chunked; exact HASH work
    # prepares only mandatory capacity while MANIFEST keeps the survival
    # reserve. Formal landing retains lock priority in both cases.
    export LICHT_V3_SHADOW_PROMOTE_HIGH_RESERVE="${LICHT_V3_SHADOW_PROMOTE_HIGH_RESERVE:-32}"
    export LICHT_V3_SHADOW_PROMOTE_CHUNK_BLOCKS="${LICHT_V3_SHADOW_PROMOTE_CHUNK_BLOCKS:-32}"
    export LICHT_V3_SHADOW_PROMOTE_SPACE_TIMEOUT_S="${LICHT_V3_SHADOW_PROMOTE_SPACE_TIMEOUT_S:-0.01}"
    export LICHT_V3_SHADOW_PROMOTE_RETRY_WINDOW_S="${LICHT_V3_SHADOW_PROMOTE_RETRY_WINDOW_S:-0.25}"
    export LICHT_V3_SHADOW_PROMOTE_RETRY_INTERVAL_S="${LICHT_V3_SHADOW_PROMOTE_RETRY_INTERVAL_S:-0.005}"
    # The CPU arena is shared by prefill and decode. Let the background
    # watermark evictor reclaim cold jobs written by either process; the
    # cross-process job claim and authoritative gen/refcount checks serialize
    # the operation. Without this, each worker skips the other's LRU records
    # and exact N+1 prefetch collapses under sustained arena pressure.
    export LICHT_ARENA_BG_FOREIGN_SCAN="${LICHT_ARENA_BG_FOREIGN_SCAN:-1}"
    # Bound each leader-owned foreign scan slice. This keeps stale manifest
    # walks off the prefill critical path while a shared lock prevents all
    # prefill/decode workers from scanning the same victim set concurrently.
    export LICHT_ARENA_BG_FOREIGN_BUDGET_MS="${ARENA_FOREIGN_BUDGET_MS}"
    # Exact tokenized N+1 work prepares mandatory landing capacity by evicting
    # cold, unpinned CPU KV in bounded slices. Formal landing always retains
    # lock priority; MANIFEST work remains opportunistic.
    export LICHT_V3_SHADOW_EXACT_PREPARE_TIMEOUT_S="${LICHT_V3_SHADOW_EXACT_PREPARE_TIMEOUT_S:-0.75}"
    export LICHT_V3_SHADOW_EXACT_RETRY_WINDOW_S="${LICHT_V3_SHADOW_EXACT_RETRY_WINDOW_S:-3.0}"
    export LICHT_V3_SHADOW_EXACT_EVICT_BUDGET_MS="${LICHT_V3_SHADOW_EXACT_EVICT_BUDGET_MS:-2.0}"
    export LICHT_V3_SHADOW_FORMAL_LRU_GRACE_S="${LICHT_V3_SHADOW_FORMAL_LRU_GRACE_S:-0.05}"
    export LICHT_V3_SHADOW_FORMAL_EVICT_BUDGET_MS="${LICHT_V3_SHADOW_FORMAL_EVICT_BUDGET_MS:-5.0}"
    export LICHT_V3_SHADOW_STORE_PREPARE_TIMEOUT_S="${LICHT_V3_SHADOW_STORE_PREPARE_TIMEOUT_S:-0.25}"
    export LICHT_V3_SHADOW_MANIFEST_SURVIVAL_SLOTS="${LICHT_V3_SHADOW_MANIFEST_SURVIVAL_SLOTS:-0}"
    export LICHT_V3_SHADOW_MANIFEST_SURVIVAL_FRAC="${LICHT_V3_SHADOW_MANIFEST_SURVIVAL_FRAC:-0.125}"
    export LICHT_V3_SHADOW_CPU_PIN="${LICHT_V3_SHADOW_CPU_PIN:-1}"
    export LICHT_V3_SHADOW_CPU_PIN_MAX_FRAC="${LICHT_V3_SHADOW_CPU_PIN_MAX_FRAC:-0.15}"
    export LICHT_V3_SHADOW_CPU_PIN_GRACE_S="${LICHT_V3_SHADOW_CPU_PIN_GRACE_S:-1.0}"
    export LICHT_V3_SHADOW_PREFETCH_EXPIRE_GRACE_S="${LICHT_V3_SHADOW_PREFETCH_EXPIRE_GRACE_S:-10.0}"
    # Aggregate-only eviction attribution: three lines per 30 seconds. This
    # is separate from TRACE_INTENTS, which also enables per-request lifecycle
    # logs and is intentionally not enabled by the launcher.
    export LICHT_V3_SHADOW_TRACE_EVICT_ATTR="${LICHT_V3_SHADOW_TRACE_EVICT_ATTR:-1}"
    # Replay and accuracy reporting remain N+5; actual SSD->CPU movement uses
    # the independently configured short horizon.
    export LICHT_V3_SHADOW_SSD_PROMOTE_HORIZON="${LICHT_V3_SHADOW_SSD_PROMOTE_HORIZON:-1}"
    # Lifecycle aggregates remain available through TRACE_INTENTS. Per-range
    # and per-hint success logs are disabled by default to avoid GIL/disk load.
    export LICHT_V3_SHADOW_TRACE_PROMOTE_CHUNKS="${LICHT_V3_SHADOW_TRACE_PROMOTE_CHUNKS:-0}"
    export LICHT_V3_SHADOW_TRACE_WORKER_HINTS="${LICHT_V3_SHADOW_TRACE_WORKER_HINTS:-0}"
    export LICHT_V3_SHADOW_TRACE_LIFECYCLE_VERBOSE="${LICHT_V3_SHADOW_TRACE_LIFECYCLE_VERBOSE:-0}"
    export LICHT_ARENA_TRACE_INFLIGHT="${LICHT_ARENA_TRACE_INFLIGHT:-0}"
    export LICHT_V3_PREFILL_TOKENIZED_HINT="${LICHT_V3_PREFILL_TOKENIZED_HINT:-1}"
    export LICHT_V3_STAGE1_ARRIVAL_MARGIN_S="${LICHT_V3_STAGE1_ARRIVAL_MARGIN_S:-0.65}"
    export LICHT_V3_FORMAL_MEMORY_UTILIZATION="${PREFILL_GPU_MEMORY_UTILIZATION}"
    export LICHT_V3_SHADOW_STAGING_FRACTION="${LICHT_V3_SHADOW_STAGING_FRACTION:-0.05}"
    # Keep CPU->NPU prediction isolated from the SSD->CPU experiment. It has
    # a separate precision threshold and is explicitly opt-in.
    export LICHT_V3_SHADOW_DEVICE_STAGING_ENABLE="${LICHT_V3_SHADOW_DEVICE_STAGING_ENABLE:-0}"
    # Stage-1 direct prefetch has its own conservative rollout gate. Both
    # device paths remain slot/gen fail-closed.
    export LICHT_V3_STAGE1_DIRECT_ENABLE="${LICHT_V3_STAGE1_DIRECT_ENABLE:-0}"
  else
    export LICHT_V3_SHADOW_TIERING_EXPERIMENT=0
    unset LICHT_V3_REPLAY_AUTHORITATIVE_FIRST_TIMELINE
    unset LICHT_V3_REPLAY_EXACT_DEGENERATE
    unset LICHT_V3_SHADOW_PROMOTE_QUEUE
    unset LICHT_V3_SHADOW_PROMOTE_HIGH_RESERVE
    unset LICHT_V3_SHADOW_PROMOTE_CHUNK_BLOCKS
    unset LICHT_V3_SHADOW_PROMOTE_SPACE_TIMEOUT_S
    unset LICHT_V3_SHADOW_PROMOTE_RETRY_WINDOW_S
    unset LICHT_V3_SHADOW_PROMOTE_RETRY_INTERVAL_S
    if [[ "${ARENA_FOREIGN_SCAN}" == "true" ]]; then
      export LICHT_ARENA_BG_FOREIGN_SCAN=1
      export LICHT_ARENA_BG_FOREIGN_BUDGET_MS="${ARENA_FOREIGN_BUDGET_MS}"
    else
      unset LICHT_ARENA_BG_FOREIGN_SCAN
      unset LICHT_ARENA_BG_FOREIGN_BUDGET_MS
    fi
    unset LICHT_V3_SHADOW_EXACT_PREPARE_TIMEOUT_S
    unset LICHT_V3_SHADOW_EXACT_RETRY_WINDOW_S
    unset LICHT_V3_SHADOW_EXACT_EVICT_BUDGET_MS
    unset LICHT_V3_SHADOW_FORMAL_LRU_GRACE_S
    unset LICHT_V3_SHADOW_FORMAL_EVICT_BUDGET_MS
    unset LICHT_V3_SHADOW_STORE_PREPARE_TIMEOUT_S
    unset LICHT_V3_SHADOW_MANIFEST_SURVIVAL_SLOTS
    unset LICHT_V3_SHADOW_MANIFEST_SURVIVAL_FRAC
    unset LICHT_V3_SHADOW_CPU_PIN
    unset LICHT_V3_SHADOW_CPU_PIN_MAX_FRAC
    unset LICHT_V3_SHADOW_CPU_PIN_GRACE_S
    unset LICHT_V3_SHADOW_TRACE_EVICT_ATTR
    unset LICHT_V3_SHADOW_PREFETCH_EXPIRE_GRACE_S
    unset LICHT_V3_SHADOW_SSD_PROMOTE_HORIZON
    unset LICHT_V3_SHADOW_TRACE_PROMOTE_CHUNKS
    unset LICHT_V3_SHADOW_TRACE_WORKER_HINTS
    unset LICHT_V3_SHADOW_TRACE_LIFECYCLE_VERBOSE
    unset LICHT_ARENA_TRACE_INFLIGHT
    unset LICHT_V3_PREFILL_TOKENIZED_HINT
  fi
  export LICHT_V3_SHADOW_SIDECAR="${LICHT_V3_SHADOW_SIDECAR:-1}"
  # Tool-time predictor bundle (bash→ML p50/p95, editor/submit→bucket 查表).
  # Without this the predictor runs in constant-fallback mode.
  if [[ -f "${TOOL_PREDICTOR_DIR}/bundle.json" ]]; then
    export LICHT_V3_TOOL_PREDICTOR_DIR="${TOOL_PREDICTOR_DIR}"
  else
    echo "WARN: tool predictor bundle not found at ${TOOL_PREDICTOR_DIR}/bundle.json"
    echo "      → tool-time prediction will use the constant fallback."
    echo "      Set a valid dir with --tool-predictor-dir, e.g. tool_call_time/runs/run_2902_v2"
  fi
  # Cross-round KV reuse defaults ON under LICHT-V3 (decode persists each
  # finished round's KV; next-round prefill loads the prefix instead of
  # recomputing).  Disable with --no-round-kv; override dir with
  # --round-kv-reuse-path.
  if [[ "${NO_ROUND_KV}" != "true" && -z "${ROUND_KV_REUSE_PATH}" ]]; then
    ROUND_KV_REUSE_PATH="${ROUND_KV_DEFAULT_PATH}"
  fi
  # NUMA binding also defaults ON under LICHT-V3 (faster pinned H2D for the
  # round-kv load).  Disable with --no-numa-bind.
  if [[ "${NO_NUMA_BIND}" != "true" ]]; then
    NUMA_BIND=true
  fi
fi

# Layer-wise pipelined round-kv load (opt-in; works with/without --licht-v3).
# Exported into the workers' env; the store reads LICHT_ROUND_KV_PIPELINE.
if [[ "${ROUND_KV_PIPELINE}" == "true" ]]; then
  export LICHT_ROUND_KV_PIPELINE=1
fi
if [[ "${ROUND_KV_PROFILE}" == "true" ]]; then
  export LICHT_ROUND_KV_PROFILE=1
fi
if [[ "${HBM_PROBE}" == "true" ]]; then
  export LICHT_HBM_PROBE=1
fi
if [[ "${ROUND_KV_ASYNC}" == "true" ]]; then
  export LICHT_ROUND_KV_ASYNC=1
fi
# Phase 1 (save-on-preempt): when scheduler preempts a running decode
# req, save its KV increment to arena before freeing; on re-admit it
# reloads from arena instead of doing a full recompute of prompt+outputs.
export LICHT_PHASE1_SAVE_ON_PREEMPT=1
# Phase 2 (PD path selector): at PD-handoff admission, if projected
# decode KV occupancy after admitting this req would exceed the
# threshold, route the handoff via CPU arena (ARENA_SINK RPC) instead
# of NCCL GPU->GPU.  Prefill D2H's the KV and releases its GPU blocks
# immediately; decode loads from arena once it has space.  Solves the
# RELEASE-timeout/force-free pathology (prefill GPU blocked when decode
# is full).  Default threshold 0.80.
export LICHT_PHASE2_ADMISSION_GATE=1
export LICHT_PHASE2_GATE_THRESHOLD=0.90
# SINK 自愈: ARENA_SINK 写入复核出真实 LCP < manifest 声称的 total (中间被 dedup
# 淘空一段, 单数字 manifest 表达不了中间洞) 时, 把 manifest+进度回退到真实 LCP,
# 下次从洞口重存填洞 (数据在 hold 的 GPU 块里) → 一次收敛, 取代无限 SINK-RETRY +
# GPU 块泄漏. 两端都 export (prefill 存得多, decode 也存少量在途 KV). 默认即开,
# 这里显式声明. 关掉: LICHT_SINK_HEAL=0 (回到旧的无限重试, 仅 A/B 用).
export LICHT_SINK_HEAL=1
# ★ 猎杀探针 (2026-07-04, decode3 卡死请求复盘): inflight 保护在场时块仍
# 消失 (verify=FULL 13 分钟后 ht_miss, 两层皆无). 头号嫌疑 = 内容共享块的
# refcnt 经其它非 inflight job 的淘汰衰减到 0 被释放 (inflight 只挡"选中本
# job 为受害者", 挡不住共享槽的旁路释放). 开 FREE_TRACE: 每次 refcnt→0 真
# 释放打一行 ARENA-FREE (slot/hash/victim_job/是否在途), 复现后拿 SHORT-WHY
# 的 hash 反查释放现场. info 级, 高频, 定罪后关闭.
export LICHT_ARENA_FREE_TRACE=1
# ★ 临时 hitprobe: 诊断 vLLM prefix-hit 指标 vs 真实复用 (prefill+decode 都开).
# 全局 export 保证两个引擎都拿到 (靠 shell 继承有时不稳). 关: HITPROBE=false.
HITPROBE=true
if [[ "${HITPROBE}" == "true" ]]; then
  export LICHT_HITPROBE=1
fi
if [[ "${ROUND_KV_RAW}" != "true" ]]; then
  export LICHT_ROUND_KV_RAW=0
fi
if [[ "${ROUND_KV_ARENA}" != "true" ]]; then
  export LICHT_ROUND_KV_ARENA=0
fi
if [[ -n "${ROUND_KV_ARENA_GB}" ]]; then
  export LICHT_ROUND_KV_ARENA_GB="${ROUND_KV_ARENA_GB}"
fi
if [[ "${ROUND_KV_SYNC_FIRST}" == "true" ]]; then
  export LICHT_ROUND_KV_SYNC_FIRST=1
fi
if [[ "${ROUND_KV_FUSED}" == "true" ]]; then
  export LICHT_ROUND_KV_FUSED=1
fi
if [[ "${ROUND_KV_LRU}" == "true" ]]; then
  export LICHT_ROUND_KV_LRU=1
fi
# --licht-v3 implies Stage-6 content-addr dedup ON by default (opt out with
# --no-arena-content-addr).  Both ends inherit the same export -> stays
# consistent (the hard requirement).
if [[ "${LICHT_V3}" == "true" && "${NO_ARENA_CONTENT_ADDR}" != "true" \
      && "${ARENA_CONTENT_ADDR}" != "true" ]]; then
  ARENA_CONTENT_ADDR=true
  echo "  (auto) --licht-v3 -> ARENA_CONTENT_ADDR=true"
fi
# Stage 6 内容寻址 dedup.  ★ 一次 export, prefill+decode 两个 setsid 子进程都
# 继承同一值 (两端一致是硬要求).  仅在 LRU arena 路径生效.
if [[ "${ARENA_CONTENT_ADDR}" == "true" ]]; then
  if [[ "${ROUND_KV_LRU}" != "true" ]]; then
    echo "WARN: --arena-content-addr 需要 --round-kv-lru (LRU arena), 当前 LRU 未开 → 内容寻址不会生效"
  fi
  export LICHT_ARENA_CONTENT_ADDR=1
fi
# decode 也 register arena 走直读 (默认开). 关掉 -> consumer 逐请求 staging.
if [[ "${ARENA_CONSUMER_DIRECT}" == "true" ]]; then
  export LICHT_ARENA_CONSUMER_DIRECT=1
else
  export LICHT_ARENA_CONSUMER_DIRECT=0
fi
# arena NUMA interleave (默认关, A/B 用). 两端同一 export 继承.
if [[ "${ARENA_NUMA_INTERLEAVE}" == "true" ]]; then
  export LICHT_ARENA_NUMA_INTERLEAVE=1
fi
# ---- SSD 三层存储 (最冷层). ★ 一次 export, prefill+decode 两端继承同一
# PATH/META (跨进程共享的硬要求). 之前每次手动 export, 现固化. ----
if [[ "${SSD_TIER}" == "true" ]]; then
  # SSD 需要 LRU arena (降级 hook 挂在 bg evictor 上) + 内容寻址 (promote 靠
  # hash 重探). 缺任一则 SSD 无从生效, 直接告警不启用, 避免静默空转.
  if [[ "${ROUND_KV_LRU}" != "true" || "${ARENA_CONTENT_ADDR}" != "true" ]]; then
    echo "WARN: --ssd-tier 需要 LRU arena + 内容寻址 (--licht-v3 默认已开); 当前未满足 → SSD 层不启用"
  else
    mkdir -p "${SSD_PATH}" 2>/dev/null || true
    # ★ 清跨 run 残留账本 (2026-07-04 复盘: 旧 _ssd_meta 的槽布局/内容与本 run
    # 的 arena.data 不一致 → promote 取到陈旧地图. 每 run 起前清, SsdTier
    # open_or_create 会 flock 重建). 数据大文件保留 (fallocate 复用, 省 200G 预写).
    rm -rf "${SSD_META_PATH}" 2>/dev/null || true
    export LICHT_SSD_TIER=1
    export LICHT_SSD_PATH="${SSD_PATH}"
    export LICHT_SSD_META_PATH="${SSD_META_PATH}"
    export LICHT_SSD_GB="${SSD_GB}"
    export LICHT_SSD_STAGE_MB="${SSD_STAGE_MB}"
    case "${SSD_CAPTURE_MODE}" in
      direct|ring) ;;
      *) echo "ERROR: --ssd-capture-mode must be direct or ring" >&2; exit 2 ;;
    esac
    export LICHT_SSD_CAPTURE_MODE="${SSD_CAPTURE_MODE}"
    # Baseline: claim and synchronously restore the complete SSD suffix.  Keep
    # enough CPU landing space for SSD promote/ARENA_SINK and wait instead of
    # converting temporary CPU pressure into a permanent prefix miss.
    export LICHT_SSD_PROMOTE_MAX_MB="${LICHT_SSD_PROMOTE_MAX_MB:-0}"
    export LICHT_SSD_PROMOTE_BLOCKING="${LICHT_SSD_PROMOTE_BLOCKING:-1}"
    export LICHT_CPU_LANDING_RESERVE_FRAC="${LICHT_CPU_LANDING_RESERVE_FRAC:-0.10}"
    export LICHT_CPU_LANDING_RESERVE_SLOTS="${LICHT_CPU_LANDING_RESERVE_SLOTS:-0}"
    export LICHT_SSD_PROMOTE_RETRY_S="${LICHT_SSD_PROMOTE_RETRY_S:-0.05}"
    export LICHT_SSD_PROMOTE_WARN_S="${LICHT_SSD_PROMOTE_WARN_S:-1.0}"
    if [[ "${SSD_CONTIG_CAPTURE}" == "true" ]]; then
      export LICHT_SSD_CONTIG_CAPTURE=1
    fi
    if [[ "${SSD_HOLE_PROBE}" == "true" ]]; then
      export LICHT_SSD_HOLE_PROBE=1
    fi
    # 收益闸门 (默认关 = 无条件搬). --ssd-gate 打开恢复经济学.
    if [[ "${SSD_GATE}" == "true" ]]; then
      export LICHT_SSD_PROMOTE_GATE=1
    else
      export LICHT_SSD_PROMOTE_GATE=0
    fi
    # ★ Q2 (2026-07-06): SSD 写在独立 sidecar 进程做, 和 decode 隔离. decode
    #   只 capture (memmove 进 shm 环); sidecar drain 环 -> 写 SSD (含 fdatasync).
    #   环在 /dev/shm, sidecar glob 发现. 下面 proxy 之后起.
    if [[ "${SSD_CAPTURE_MODE}" == "ring" ]]; then
      export LICHT_SSD_RING_DIR="${SSD_RING_DIR:-/dev/shm}"
      rm -f "${LICHT_SSD_RING_DIR}"/licht_ssd_stage_*.ring 2>/dev/null || true
      SSD_WRITER_ON=true
      echo "  SSD tier: ON  mode=ring path=${SSD_PATH} (${SSD_GB}GB) meta=${SSD_META_PATH} stage=${SSD_STAGE_MB}MB/环"
    else
      unset LICHT_SSD_RING_DIR
      SSD_WRITER_ON=false
      echo "  SSD tier: ON  mode=direct path=${SSD_PATH} (${SSD_GB}GB) meta=${SSD_META_PATH} (CPU arena -> NVMe, no ring/sidecar)"
    fi
    # 洞探针的 capture bloom: 每 run 清, 避免陈旧位把 ①(capture尝试过) 算多
    rm -f /dev/shm/licht_capture_bloom 2>/dev/null || true
  fi
else
  # 显式关: 确保不残留上次 shell 的 export 泄漏进子进程.
  unset LICHT_SSD_TIER LICHT_SSD_PATH LICHT_SSD_META_PATH LICHT_SSD_GB LICHT_SSD_CAPTURE_MODE
  unset LICHT_SSD_PROMOTE_MAX_MB LICHT_SSD_PROMOTE_BLOCKING LICHT_SSD_PROMOTE_GATE
  unset LICHT_CPU_LANDING_RESERVE_FRAC LICHT_CPU_LANDING_RESERVE_SLOTS
  unset LICHT_SSD_PROMOTE_RETRY_S LICHT_SSD_PROMOTE_WARN_S
fi

# Baseline workers must not inherit hidden optimizations from the caller's
# shell or from the production defaults above. Trace replay intentionally
# remains enabled: it controls workload input rather than scheduler behavior.
if [[ "${ASCEND_BASELINE}" == "true" ]]; then
  while IFS='=' read -r baseline_env_name _; do
    [[ "${baseline_env_name}" == LICHT_* ]] || continue
    unset "${baseline_env_name}"
  done < <(env)
  unset VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN
  unset VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK
fi

assert_ascend_pd_baseline_env() {
  [[ "${ASCEND_BASELINE}" == "true" ]] || return 0
  local leaked=() name
  while IFS='=' read -r name _; do
    [[ "${name}" == LICHT_* ]] && leaked+=("${name}")
  done < <(env)
  [[ -n "${VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN:-}" ]] &&
    leaked+=(VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN)
  [[ -n "${VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK:-}" ]] &&
    leaked+=(VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK)
  if [[ ${#leaked[@]} -gt 0 ]]; then
    echo "Ascend PD baseline environment is contaminated: ${leaked[*]}" >&2
    exit 2
  fi
}

if [[ ! -f "${PROXY_SCRIPT}" ]]; then
  echo "Proxy script not found: ${PROXY_SCRIPT}"
  exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model path does not exist: ${MODEL_PATH}"
  exit 1
fi

# Bind model-specific serving limits to the model structure instead of its
# directory spelling. Qwen3 ships with a 40,960-token config but officially
# supports 131,072 tokens with static YaRN. The mixed trace reaches beyond the
# native limit, so both optimized and baseline runs must use the same override.
# Explicit CLI/env values always win; the Llama production defaults are left
# unchanged.
MODEL_ARCH="$(python3 - "${MODEL_PATH}/config.json" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1]))
architectures = config.get("architectures") or []
print(architectures[0] if architectures else "")
PY
)"
MODEL_LAYERS="$(python3 - "${MODEL_PATH}/config.json" <<'PY'
import json
import sys

print(int(json.load(open(sys.argv[1])).get("num_hidden_layers") or 0))
PY
)"
MODEL_HIDDEN_SIZE="$(python3 - "${MODEL_PATH}/config.json" <<'PY'
import json
import sys

print(int(json.load(open(sys.argv[1])).get("hidden_size") or 0))
PY
)"
if [[ "${MODEL_ARCH}" == "Qwen3ForCausalLM" ]]; then
  if [[ "${MAX_MODEL_LEN_EXPLICIT}" != "true" ]]; then
    MAX_MODEL_LEN=131072
  fi
  if [[ -z "${ROPE_SCALING}" ]]; then
    ROPE_SCALING='{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}'
  fi
  if [[ "${MAX_NUM_BATCHED_TOKENS_EXPLICIT}" != "true" ]]; then
    if [[ "${MODEL_LAYERS}" == "36" && "${MODEL_HIDDEN_SIZE}" == "2560" ]]; then
      MAX_NUM_BATCHED_TOKENS=214400
      MODEL_PROFILE="qwen3-4b-yarn-131k"
    else
      echo "Unsupported Qwen3 dense profile: layers=${MODEL_LAYERS}, hidden=${MODEL_HIDDEN_SIZE}; pass --max-num-batched-tokens explicitly" >&2
      exit 2
    fi
  else
    MODEL_PROFILE="qwen3-explicit-budget-yarn-131k"
  fi
fi

# Accept a single file OR a directory (TraceStore loads every *.json in a dir,
# so several datasets can be replayed together).  Comma-separated lists are
# supported by the loaders but not validated here.
if [[ ! -e "${TRACE_REPLAY_PATH}" ]]; then
  echo "Trace replay path does not exist: ${TRACE_REPLAY_PATH}"
  exit 1
fi

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm command not found. Please activate your vLLM environment first."
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 command not found"
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl command not found"
  exit 1
fi

if ! command -v jq >/dev/null 2>&1; then
  echo "jq command not found"
  exit 1
fi

cleanup() {
  set +e
  trap - INT TERM EXIT
  echo "Launcher cleanup triggered: reason=${CLEANUP_REASON}, status=${CLEANUP_STATUS}"

  stop_client_if_needed() {
    if [[ "${STOP_CLIENT_ON_EXIT}" != "true" ]]; then
      return 0
    fi

    if [[ ! -f "${CLIENT_PID_FILE}" ]]; then
      return 0
    fi

    local client_pid
    client_pid="$(head -n 1 "${CLIENT_PID_FILE}" | tr -cd '0-9')"
    if [[ -z "${client_pid}" ]]; then
      echo "Client PID file malformed: ${CLIENT_PID_FILE}"
      return 0
    fi

    if ! kill -0 "${client_pid}" 2>/dev/null; then
      echo "Client PID ${client_pid} is not running; removing stale pid file"
      rm -f "${CLIENT_PID_FILE}" 2>/dev/null || true
      return 0
    fi

    local cmdline=""
    if [[ -r "/proc/${client_pid}/cmdline" ]]; then
      cmdline="$(tr '\0' ' ' < "/proc/${client_pid}/cmdline" 2>/dev/null || true)"
    fi
    if [[ "${cmdline}" != *"multiturn_trace_client.py"* ]]; then
      echo "PID ${client_pid} from ${CLIENT_PID_FILE} is not multiturn_trace_client.py; skip client stop"
      return 0
    fi

    echo "Stopping client process ${client_pid} (grace=${CLIENT_STOP_GRACE_SECONDS}s)..."
    kill -INT "${client_pid}" 2>/dev/null || true

    local deadline=$((SECONDS + CLIENT_STOP_GRACE_SECONDS))
    while kill -0 "${client_pid}" 2>/dev/null && (( SECONDS < deadline )); do
      sleep 1
    done

    if kill -0 "${client_pid}" 2>/dev/null; then
      kill -TERM "${client_pid}" 2>/dev/null || true
      deadline=$((SECONDS + CLIENT_STOP_GRACE_SECONDS))
      while kill -0 "${client_pid}" 2>/dev/null && (( SECONDS < deadline )); do
        sleep 1
      done
    fi

    if kill -0 "${client_pid}" 2>/dev/null; then
      kill -KILL "${client_pid}" 2>/dev/null || true
    fi

    rm -f "${CLIENT_PID_FILE}" 2>/dev/null || true
  }

  all_timestamps_ready() {
    MISSING_TIMESTAMP_FILES=()
    INVALID_MONITORING_TIMESTAMP_FILES=()
    PENDING_MONITORING_TMP_FILES=()
    if [[ ${#EXPECTED_TIMESTAMP_FILES[@]} -eq 0 ]]; then
      return 0
    fi

    local f
    for f in "${EXPECTED_TIMESTAMP_FILES[@]}"; do
      if [[ ! -s "${f}" ]]; then
        MISSING_TIMESTAMP_FILES+=("${f}")
        continue
      fi

      if [[ "$(basename "${f}")" == "monitoring_timestamps" ]]; then
        if ! jq -e . "${f}" >/dev/null 2>&1; then
          INVALID_MONITORING_TIMESTAMP_FILES+=("${f}")
        fi
        if compgen -G "${f}.tmp.*" >/dev/null; then
          PENDING_MONITORING_TMP_FILES+=("${f}")
        fi
      fi
    done

    [[ ${#MISSING_TIMESTAMP_FILES[@]} -eq 0 && \
       ${#INVALID_MONITORING_TIMESTAMP_FILES[@]} -eq 0 && \
       ${#PENDING_MONITORING_TMP_FILES[@]} -eq 0 ]]
  }

  print_timestamp_integrity_issues() {
    local f
    for f in "${MISSING_TIMESTAMP_FILES[@]}"; do
      echo "  - missing/empty: ${f}"
    done
    for f in "${INVALID_MONITORING_TIMESTAMP_FILES[@]}"; do
      echo "  - invalid JSON (jq failed): ${f}"
    done
    for f in "${PENDING_MONITORING_TMP_FILES[@]}"; do
      echo "  - tmp still present: ${f}.tmp.*"
    done
  }

  # A recorder may finish writing and fsync its tmp file but die before the
  # final os.replace().  Recover only a fully valid JSON tmp; never promote a
  # truncated file, since preserving the last good final dump is safer.
  salvage_monitoring_tmps() {
    local f tmp candidate candidate_size size
    for f in "${EXPECTED_TIMESTAMP_FILES[@]}"; do
      [[ "$(basename "${f}")" == "monitoring_timestamps" ]] || continue
      candidate=""
      candidate_size=0
      for tmp in "${f}".tmp.*; do
        [[ -f "${tmp}" ]] || continue
        if ! jq -e . "${tmp}" >/dev/null 2>&1; then
          continue
        fi
        size=$(stat -c '%s' "${tmp}" 2>/dev/null || echo 0)
        if (( size > candidate_size )); then
          candidate="${tmp}"
          candidate_size=${size}
        fi
      done
      if [[ -n "${candidate}" ]]; then
        echo "Recovering complete monitoring dump: ${candidate} -> ${f}"
        mv -f "${candidate}" "${f}"
      fi
    done
  }

  wait_for_groups_and_timestamps() {
    local timeout="$1"
    local deadline=$((SECONDS + timeout))
    while (( SECONDS < deadline )); do
      local alive=0
      for pid in "${PIDS[@]}"; do
        if kill -0 -- "-${pid}" 2>/dev/null; then
          alive=1
          break
        fi
      done
      if (( alive == 0 )); then
        if all_timestamps_ready; then
          return 0
        fi
      fi
      sleep 1
    done
    return 1
  }

  stop_client_if_needed

  if [[ ${#PIDS[@]} -gt 0 ]]; then
    echo "Stopping ${#PIDS[@]} processes (grace=${SHUTDOWN_GRACE_SECONDS}s)..."

    # 1) First attempt: signal only the vLLM API parent.  Sending SIGINT to
    #    the whole process group makes API and EngineCore enter shutdown at
    #    the same time; EngineCore can then be interrupted in
    #    finally -> monitoring.dump() before os.replace().  The API launcher
    #    owns the EngineCore child and forwards a graceful shutdown through
    #    vLLM's normal lifecycle.
    for pid in "${PIDS[@]}"; do
      kill -INT "${pid}" 2>/dev/null || true
    done
    # Do not escalate to SIGTERM after the short per-phase grace window while
    # monitoring dumps are still being merged/fsynced.  SIGTERM at that point
    # leaves monitoring_timestamps.tmp.* behind and loses the phase logs.
    wait_for_groups_and_timestamps \
      "${TIMESTAMP_FINALIZATION_TIMEOUT_SECONDS}" || true
    salvage_monitoring_tmps

    # 2) Second attempt: SIGTERM for any survivors.
    for pid in "${PIDS[@]}"; do
      if kill -0 -- "-${pid}" 2>/dev/null; then
        kill -TERM -- "-${pid}" 2>/dev/null || true
      fi
    done
    wait_for_groups_and_timestamps "${SHUTDOWN_GRACE_SECONDS}" || true
    salvage_monitoring_tmps

    if ! all_timestamps_ready; then
      echo "Warning: strong timestamp integrity check not yet satisfied:"
      print_timestamp_integrity_issues
      echo "Waiting extra ${SHUTDOWN_GRACE_SECONDS}s for graceful finalization..."
      wait_for_groups_and_timestamps "${SHUTDOWN_GRACE_SECONDS}" || true
      salvage_monitoring_tmps
    fi

    # 3) Last resort: SIGKILL (only after strong integrity checks pass).
    if all_timestamps_ready; then
      for pid in "${PIDS[@]}"; do
        if kill -0 -- "-${pid}" 2>/dev/null; then
          kill -KILL -- "-${pid}" 2>/dev/null || true
        fi
      done
    else
      echo "Skipping SIGKILL to avoid truncating monitoring dumps."
      print_timestamp_integrity_issues
    fi
  fi
  wait 2>/dev/null || true
}

on_int() {
  CLEANUP_REASON="INT"
  CLEANUP_STATUS=130
  cleanup
  exit 130
}

on_term() {
  CLEANUP_REASON="TERM"
  CLEANUP_STATUS=143
  cleanup
  exit 143
}

on_exit() {
  local status=$?
  CLEANUP_STATUS="${status}"
  if [[ "${CLEANUP_REASON}" == "unknown" ]]; then
    CLEANUP_REASON="EXIT"
  fi
  cleanup
}

# Echo a `numactl --cpunodebind=N --membind=N` prefix that binds a worker to
# the NUMA node local to GPU $1 (derived from sysfs), or nothing if disabled /
# unavailable / node unknown.  numactl needs no privileges.
numa_wrap_for_gpu() {
  local gpu="$1" busid node
  [[ "${NUMA_BIND}" == "true" ]] || { echo ""; return; }
  command -v numactl >/dev/null 2>&1 || { echo ""; return; }
  busid="$(nvidia-smi -i "${gpu}" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null \
            | tr '[:upper:]' '[:lower:]' | sed 's/^0000//')"
  [[ -n "${busid}" ]] || { echo ""; return; }
  node="$(cat "/sys/bus/pci/devices/${busid}/numa_node" 2>/dev/null)"
  if [[ "${node}" =~ ^[0-9]+$ ]] && (( node >= 0 )); then
    echo "numactl --cpunodebind=${node} --membind=${node}"
  else
    echo ""
  fi
}

wait_for_http_ready() {
  local port="$1"
  local timeout="$2"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if curl --noproxy '*' -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "HTTP ready on port ${port}"
      return 0
    fi
    local now
    now="$(date +%s)"
    if (( now - start_ts >= timeout )); then
      echo "Timeout waiting for HTTP endpoint on port ${port}"
      return 1
    fi
    sleep 1
  done
}

IFS=',' read -r -a PREFILL_GPU_ARRAY <<< "${PREFILL_GPUS}"
IFS=',' read -r -a DECODE_GPU_ARRAY <<< "${DECODE_GPUS}"

if [[ ${#PREFILL_GPU_ARRAY[@]} -eq 0 || -z "${PREFILL_GPU_ARRAY[0]}" ]]; then
  echo "At least one prefill GPU is required"
  exit 1
fi

if [[ ${#DECODE_GPU_ARRAY[@]} -eq 0 || -z "${DECODE_GPU_ARRAY[0]}" ]]; then
  echo "At least one decode GPU is required"
  exit 1
fi

echo "Configuration:"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  MODEL_PROFILE=${MODEL_PROFILE} arch=${MODEL_ARCH} layers=${MODEL_LAYERS} hidden=${MODEL_HIDDEN_SIZE}"
echo "  PREFILL_GPUS=${PREFILL_GPUS}"
echo "  DECODE_GPUS=${DECODE_GPUS}"
echo "  HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE}"
echo "  HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE}"
echo "  KV_SEND_TYPE=${KV_SEND_TYPE}"
echo "  ROUND_KV_REUSE_PATH=${ROUND_KV_REUSE_PATH:-(disabled)}"
echo "  ROUND_KV_PIPELINE=${ROUND_KV_PIPELINE} (layer-wise load overlap)"
echo "  ROUND_KV_PROFILE=${ROUND_KV_PROFILE} (diagnostic load timing)"
echo "  HBM_PROBE=${HBM_PROBE} (diagnostic HBM headroom probe)"
echo "  ROUND_KV_ASYNC=${ROUND_KV_ASYNC} (async load, engine non-blocking)"
echo "  ROUND_KV_RAW=${ROUND_KV_RAW} (contiguous .bin, no strided read)"
echo "  ROUND_KV_LRU=${ROUND_KV_LRU} (stage2 slot-paged LRU arena)"
if [[ "${ASCEND_BASELINE}" == "true" ]]; then
  echo "  ROUND_KV_TRANSFER_MODE=(disabled)"
else
  echo "  ROUND_KV_TRANSFER_MODE=${ROUND_KV_TRANSFER_MODE} (CPU<->NPU; fallback=torch)"
fi
echo "  ROUND_KV_STAGE_MB=${ROUND_KV_STAGE_MB} (one NPU layer stage + one CPU pinned stage)"
echo "  ROUND_KV_NPU_STORE_CONCURRENCY=${ROUND_KV_NPU_STORE_CONCURRENCY} (protect forward)"
echo "  HCCL_TRANSFER_BARRIER=${LICHT_HCCL_TRANSFER_BARRIER:-(disabled)} (1 waits for outbound drain)"
echo "  HCCL_PROFILE=${LICHT_HCCL_PROFILE:-(disabled)} (per-batch transfer diagnostics)"
echo "  ROUND_KV_WRITERS=${ROUND_KV_WRITERS} (CPU persistence workers)"
echo "  ROUND_KV_PROBE=${ROUND_KV_PROBE} (slow-store/backpressure logs)"
echo "  STALL_PROBE=${STALL_PROBE} (slow layer/HCCL/thread-stack diagnostics; ${STALL_PROBE_TIMEOUT_S}s)"
echo "  ARENA_CONTENT_ADDR=${ARENA_CONTENT_ADDR} (stage6 跨 job dedup: hash表+refcnt)"
echo "  ARENA_CONSUMER_DIRECT=${ARENA_CONSUMER_DIRECT} (decode 也 register arena 走直读, 防长前缀 staging OOM)"
echo "  ARENA_NUMA_INTERLEAVE=${ARENA_NUMA_INTERLEAVE} (arena 跨 NUMA 摊带宽, A/B 用)"
echo "  SSD_TIER=${SSD_TIER} (三层最冷层; path=${SSD_PATH} ${SSD_GB}GB gate=${SSD_GATE})"
echo "  REQUEST_COMPLETION_TIMEOUT_S=${REQUEST_COMPLETION_TIMEOUT_S}"
echo "  GET_RETRY_TIMEOUT_S=${GET_RETRY_TIMEOUT_S}"
echo "  GET_RETRY_INTERVAL_S=${GET_RETRY_INTERVAL_S}"
echo "  MAX_MODEL_LEN=${MAX_MODEL_LEN} (0 means auto/model default)"
echo "  MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS} (0 means auto)"
echo "  ASCEND_BASELINE=${ASCEND_BASELINE} (feature-off four-replica non-PD baseline)"
echo "  LICHT=${LICHT}"
echo "  LICHT_V2=${LICHT_V2}"
echo "  SHADOW_TIERING_EXPERIMENT=${SHADOW_TIERING_EXPERIMENT} (default off)"
echo "  PREFETCH_TIMING=${PREFETCH_TIMING} (shadow/eager/lookup)"
echo "  ARENA_FOREIGN_SCAN=${ARENA_FOREIGN_SCAN} budget_ms=${ARENA_FOREIGN_BUDGET_MS}"
echo "  LICHT_DECODE_LB=${LICHT_DECODE_LB} (waiting-first reactive routing)"
echo "  LICHT_DECODE_LB_WATERMARKS=${LICHT_DECODE_LB_HIGH_WATERMARK}/${LICHT_DECODE_LB_LOW_WATERMARK}"
echo "  LICHT_DECODE_LB_SUPPRESS_METRICS_LOG=${LICHT_DECODE_LB_SUPPRESS_METRICS_LOG}"
echo "  LICHT_V3=${LICHT_V3}"
echo "  TOOL_PREDICTOR_DIR=${TOOL_PREDICTOR_DIR}"
echo "  TRACE_REPLAY_PATH=${TRACE_REPLAY_PATH}"
echo "  FAIL_ON_WAIT_TIMEOUT=${FAIL_ON_WAIT_TIMEOUT}"
echo "  SHUTDOWN_GRACE_SECONDS=${SHUTDOWN_GRACE_SECONDS}"
echo "  TIMESTAMP_FINALIZATION_TIMEOUT_SECONDS=${TIMESTAMP_FINALIZATION_TIMEOUT_SECONDS}"
echo "  CLIENT_PID_FILE=${CLIENT_PID_FILE}"
echo "  STOP_CLIENT_ON_EXIT=${STOP_CLIENT_ON_EXIT}"
echo "  CLIENT_STOP_GRACE_SECONDS=${CLIENT_STOP_GRACE_SECONDS}"
echo "  PROXY_DISCOVERY=tcp://${PROXY_DISCOVERY_HOST}:${PROXY_DISCOVERY_PORT}"
echo "  PROXY_API=http://${PROXY_API_HOST}:${PROXY_API_PORT}"
echo ""
assert_ascend_pd_baseline_env

trap on_int INT
trap on_term TERM
trap on_exit EXIT

cd "${SCRIPT_DIR}"

rm -rf "${SCRIPT_DIR}/agentmem_exp"/prefill_* \
       "${SCRIPT_DIR}/agentmem_exp"/decode_* \
       "${SCRIPT_DIR}/agentmem_exp"/standalone_* 2>/dev/null || true

# A sidecar is started in its own session. If an older launcher was killed
# before its final cleanup, that sidecar can survive and keep the fixed tool
# port bound. Stop only processes whose command line is this exact module and
# one of this launcher's bind addresses; unrelated Python services are never
# matched.
stop_stale_shadow_sidecars() {
  local proc pid cmd port matched
  local stale=()
  for proc in /proc/[0-9]*/cmdline; do
    [[ -r "${proc}" ]] || continue
    pid="${proc#/proc/}"
    pid="${pid%/cmdline}"
    cmd="$(tr '\0' ' ' < "${proc}" 2>/dev/null || true)"
    [[ "${cmd}" == *"-m vllm.v1.core.sched.licht_v3.shadow_sidecar"* ]] || continue
    matched=false
    for i in "${!PREFILL_GPU_ARRAY[@]}"; do
      port=$((SHADOW_TOOL_EVENT_PORT_BASE + i * 2))
      if [[ "${cmd}" == *"--tool-bind-addr tcp://0.0.0.0:${port}"* ]]; then
        matched=true
        break
      fi
    done
    [[ "${matched}" == "true" ]] && stale+=("${pid}")
  done
  [[ ${#stale[@]} -gt 0 ]] || return 0
  echo "Stopping stale LICHT-V3 shadow sidecars: ${stale[*]}"
  kill -TERM "${stale[@]}" 2>/dev/null || true
  local deadline=$((SECONDS + 5))
  while (( SECONDS < deadline )); do
    local alive=false
    for pid in "${stale[@]}"; do
      kill -0 "${pid}" 2>/dev/null && alive=true
    done
    [[ "${alive}" == "false" ]] && break
    sleep 0.1
  done
  for pid in "${stale[@]}"; do
    kill -0 "${pid}" 2>/dev/null && kill -KILL "${pid}" 2>/dev/null || true
  done
}

if [[ "${LICHT_V3}" == "true" && "${LICHT_V3_SHADOW_SIDECAR}" == "1" ]]; then
  stop_stale_shadow_sidecars
  rm -f "${SCRIPT_DIR}/agentmem_exp"/shadow_sidecar_*.jsonl \
        "${SCRIPT_DIR}/agentmem_exp"/shadow_step_events_*.jsonl 2>/dev/null || true
fi

# Start each run with a clean cross-round KV store (avoid stale files from
# a prior run lingering / filling the medium).
if [[ -n "${ROUND_KV_REUSE_PATH}" ]]; then
  rm -rf "${ROUND_KV_REUSE_PATH}" 2>/dev/null || true
  mkdir -p "${ROUND_KV_REUSE_PATH}" 2>/dev/null || true
  # Experimental sidecar opens only the arena metadata/hash table.  Exporting
  # the selected path avoids assuming the default when --round-kv-reuse-path
  # is used; normal LICHT-V3 behavior is unchanged.
  if [[ "${LICHT_V3_SHADOW_TIERING_EXPERIMENT:-0}" == "1" ]]; then
    export LICHT_V3_SHADOW_CPU_ARENA_PATH="${ROUND_KV_REUSE_PATH}"
  fi
fi

mkdir -p "${SCRIPT_DIR}/agentmem_exp"
EXPECTED_TIMESTAMP_FILES=()
if [[ "${PYSPY_GIL}" == "true" ]]; then
  if ! command -v py-spy >/dev/null 2>&1; then
    echo "--py-spy-gil requested but py-spy is not installed" >&2
    exit 2
  fi
  mkdir -p "${PYSPY_OUTPUT_DIR}"
  echo "py-spy GIL profiling enabled: rate=${PYSPY_RATE}Hz output=${PYSPY_OUTPUT_DIR}"
  echo "  Profiles are finalized when this launcher shuts the workers down."
fi

echo "Starting proxy..."
PROXY_EXTRA_ARGS=()
if [[ "${ASCEND_BASELINE}" == "true" ]]; then
  BASELINE_GPU_ARRAY=("${PREFILL_GPU_ARRAY[@]}" "${DECODE_GPU_ARRAY[@]}")
  declare -A baseline_seen_gpus=()
  STANDALONE_UPSTREAM_ARRAY=()
  for i in "${!BASELINE_GPU_ARRAY[@]}"; do
    gpu_id="${BASELINE_GPU_ARRAY[$i]}"
    if [[ -n "${baseline_seen_gpus[${gpu_id}]:-}" ]]; then
      echo "Duplicate NPU ${gpu_id} in standalone baseline GPU set" >&2
      exit 2
    fi
    baseline_seen_gpus[${gpu_id}]=1
    STANDALONE_UPSTREAM_ARRAY+=(
      "${PROXY_IP_FOR_WORKERS}:$((PREFILL_HTTP_PORT_BASE + i * 2))")
  done
  STANDALONE_UPSTREAMS="$(IFS=,; echo "${STANDALONE_UPSTREAM_ARRAY[*]}")"
  PROXY_EXTRA_ARGS+=(--standalone-upstreams "${STANDALONE_UPSTREAMS}")
else
  export LICHT_V3_PROXY_HINT_HOST="${PROXY_IP_FOR_WORKERS}"
  export LICHT_V3_PROXY_HINT_BASE_PORT="${SHADOW_TOOL_EVENT_PORT_BASE}"
  PROXY_EXTRA_ARGS+=(--kv-send-type "${KV_SEND_TYPE}")
fi
setsid python3 "${PROXY_SCRIPT}" \
  --host "${PROXY_API_HOST}" \
  --api-port "${PROXY_API_PORT}" \
  --discovery-host "${PROXY_DISCOVERY_HOST}" \
  --discovery-port "${PROXY_DISCOVERY_PORT}" \
  "${PROXY_EXTRA_ARGS[@]}" \
  > proxy_prod.log 2>&1 &
PIDS+=("$!")

if [[ "${LICHT_V3}" == "true" && "${LICHT_V3_SHADOW_SIDECAR}" == "1" ]]; then
  echo "Starting LICHT-V3 predictor sidecars (out-of-process)..."
  for i in "${!PREFILL_GPU_ARRAY[@]}"; do
    step_addr="tcp://${PROXY_IP_FOR_WORKERS}:$((STEP_EVENT_PORT_BASE + i * 2))"
    tool_addr="tcp://0.0.0.0:$((SHADOW_TOOL_EVENT_PORT_BASE + i * 2))"
    event_log="${SCRIPT_DIR}/agentmem_exp/shadow_sidecar_${i}.jsonl"
    intent_addr=""
    snapshot_log=""
    if [[ "${SHADOW_TIERING_EXPERIMENT}" == "true" ]]; then
      snapshot_log="${SCRIPT_DIR}/agentmem_exp/shadow_step_events_${i}.jsonl"
      intent_addr="tcp://0.0.0.0:$((SHADOW_INTENT_PORT_BASE + i))"
    fi
    setsid env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python3 -m vllm.v1.core.sched.licht_v3.shadow_sidecar \
      --step-sub-addr "${step_addr}" \
      --tool-bind-addr "${tool_addr}" \
      --predictor-dir "${TOOL_PREDICTOR_DIR}" \
      --model "${MODEL_PATH}" \
      --event-log "${event_log}" \
      --snapshot-log "${snapshot_log}" \
      --intent-bind-addr "${intent_addr}" \
      > "shadow_sidecar_${i}.log" 2>&1 &
    PIDS+=("$!")
  done
fi

# ★ Q2: SSD 写进程 sidecar (只在 SSD tier 开时). 等账本 meta 就绪后 drain
#   各 decode 的 shm 环 -> SSD. 和 proxy 一样 setsid, cleanup 按 PGID 收.
if [[ "${SSD_WRITER_ON}" == "true" ]]; then
  echo "Starting SSD writer sidecar..."
  setsid python3 -m vllm.v1.core.sched.licht_v3.ssd_writer_process \
    > ssd_writer_prod.log 2>&1 &
  PIDS+=("$!")
fi

PREFILL_PORTS=()
DECODE_PORTS=()
if [[ "${ASCEND_BASELINE}" == "true" ]]; then
  echo "Starting standalone baseline workers..."
  if (( MAX_MODEL_LEN > 0 )); then
    BASELINE_MODEL_LEN="${MAX_MODEL_LEN}"
  else
    BASELINE_MODEL_LEN="$(python3 -c "import json;c=json.load(open('${MODEL_PATH}/config.json'));print(c.get('max_position_embeddings') or c.get('max_seq_len') or 131072)" 2>/dev/null || echo 131072)"
  fi
  for i in "${!BASELINE_GPU_ARRAY[@]}"; do
    gpu_id="${BASELINE_GPU_ARRAY[$i]}"
    http_port=$((PREFILL_HTTP_PORT_BASE + i * 2))
    PREFILL_PORTS+=("${http_port}")
    baseline_output_dir="${SCRIPT_DIR}/agentmem_exp/standalone_${http_port}"
    rm -rf "${baseline_output_dir}"
    mkdir -p "${baseline_output_dir}"
    EXPECTED_TIMESTAMP_FILES+=(
      "${baseline_output_dir}/scheduler_timestamps"
      "${baseline_output_dir}/monitoring_timestamps"
    )
    BASELINE_EXTRA_ARGS=(
      --max-model-len "${BASELINE_MODEL_LEN}"
      --long-prefill-token-threshold "${BASELINE_MODEL_LEN}"
      --no-enable-chunked-prefill
      --enable-prefix-caching
    )
    if [[ -n "${ROPE_SCALING}" ]]; then
      BASELINE_EXTRA_ARGS+=(--rope-scaling "${ROPE_SCALING}")
    fi
    if (( MAX_NUM_BATCHED_TOKENS > 0 )); then
      BASELINE_EXTRA_ARGS+=(
        --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
    fi
    assert_ascend_pd_baseline_env
    echo "  standalone[$i]: gpu=${gpu_id}, http_port=${http_port}, round-robin upstream"
    if command -v npu-smi >/dev/null 2>&1; then
      DEVICE_VISIBLE_ENV="ASCEND_RT_VISIBLE_DEVICES"
    else
      DEVICE_VISIBLE_ENV="CUDA_VISIBLE_DEVICES"
    fi
    env -u ASCEND_LAUNCH_BLOCKING "${DEVICE_VISIBLE_ENV}=${gpu_id}" \
      VLLM_USE_V1=1 VLLM_TRACE_REPLAY_PATH="${TRACE_REPLAY_PATH}" \
      RUN_OUTPUT_DIR="${baseline_output_dir}" \
      AGENTMEM_INSTANCE_TAG="standalone_${http_port}" \
      setsid vllm serve "${MODEL_PATH}" \
      --host 0.0.0.0 \
      --port "${http_port}" \
      --tensor-parallel-size 1 \
      --seed "${SEED}" \
      --dtype "${DTYPE}" \
      --max-num-seqs "${MAX_NUM_SEQS}" \
      --trust-remote-code \
      --gpu-memory-utilization "${PREFILL_GPU_MEMORY_UTILIZATION}" \
      "${BASELINE_EXTRA_ARGS[@]}" \
      > "baseline_prod_$((i + 1)).log" 2>&1 &
    PIDS+=("$!")
  done
else
echo "Starting prefill workers..."
# ASCEND_LAUNCH_BLOCKING is useful for locating the first failing prefill
# operator, but it is incompatible with decode ACL graph capture: the runtime
# rejects synchronization on a captured stream (error 107027).  Preserve an
# explicitly exported value for prefill, then force it off for decode below.
PREFILL_ASCEND_LAUNCH_BLOCKING="${PREFILL_ASCEND_LAUNCH_BLOCKING:-${ASCEND_LAUNCH_BLOCKING:-0}}"
echo "  prefill: ASCEND_LAUNCH_BLOCKING=${PREFILL_ASCEND_LAUNCH_BLOCKING}"
for i in "${!PREFILL_GPU_ARRAY[@]}"; do
  gpu_id="${PREFILL_GPU_ARRAY[$i]}"
  http_port=$((PREFILL_HTTP_PORT_BASE + i * 2))
  kv_port=$((PREFILL_KV_PORT_BASE + i * 2))
  PREFILL_PORTS+=("${http_port}")

  echo "  prefill[$i]: gpu=${gpu_id}, http_port=${http_port}, kv_port=${kv_port}"
  PREFILL_EXTRA_ARGS=()
  if [[ "${PREFILL_ENFORCE_EAGER:-1}" == "1" ]]; then
    PREFILL_EXTRA_ARGS+=(--enforce-eager)
  fi
  if (( MAX_MODEL_LEN > 0 )); then
    PREFILL_EXTRA_ARGS+=(--max-model-len "${MAX_MODEL_LEN}")
  fi
  if [[ -n "${ROPE_SCALING}" ]]; then
    PREFILL_EXTRA_ARGS+=(--rope-scaling "${ROPE_SCALING}")
  fi
  if (( MAX_NUM_BATCHED_TOKENS > 0 )); then
    PREFILL_EXTRA_ARGS+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
  fi
  # --no-chunk: 把 long_prefill_token_threshold 顶满 max_model_len -> 整 prompt 一次
  # prefill (源码约束: 该阈值不能超 max_model_len, 0 会被自动算成 0.04*maxlen=5242,
  # 所以必须显式设成 =maxlen). 需 max_num_batched_tokens >= maxlen 才装得下单步.
  if [[ "${NO_CHUNK}" == "true" ]]; then
    # Isolate/prewarm a large SwiGLU output block after KV initialization.
    # This protects the no-chunk runtime reserve without changing allocator
    # split settings or dynamic-chunk behavior.
    export VLLM_ASCEND_NOCHUNK_SWIGLU_MEMPOOL=0
    if [[ -z "${NOCHUNK_LPTT:-}" ]]; then     # 只解析一次, 后续 prefill 复用
      if (( MAX_MODEL_LEN > 0 )); then
        NOCHUNK_LPTT="${MAX_MODEL_LEN}"
      else
        # MAX_MODEL_LEN=auto: 从模型 config 取真实上下文长度, 并钉死 --max-model-len
        # 保证阈值 == maxlen (否则 auto 值若小于它会触发源码的 ">maxlen" 报错).
        NOCHUNK_LPTT="$(python3 -c "import json;c=json.load(open('${MODEL_PATH}/config.json'));print(c.get('max_position_embeddings') or c.get('max_seq_len') or 131072)" 2>/dev/null || echo 131072)"
      fi
    fi
    if (( MAX_MODEL_LEN <= 0 )); then
      PREFILL_EXTRA_ARGS+=(--max-model-len "${NOCHUNK_LPTT}")
    fi
    PREFILL_EXTRA_ARGS+=(--long-prefill-token-threshold "${NOCHUNK_LPTT}")
  else
    unset VLLM_ASCEND_NOCHUNK_SWIGLU_MEMPOOL
  fi
  if [[ "${LICHT}" == "true" ]]; then
    PREFILL_EXTRA_ARGS+=(--licht)
  fi
  if [[ "${LICHT_V2}" == "true" ]]; then
    PREFILL_EXTRA_ARGS+=(--licht-v2)
  fi
  if [[ "${LICHT_V3}" == "true" ]]; then
    PREFILL_EXTRA_ARGS+=(--licht-v3)
  fi
  # LICHT-V3: prefill PUBLISHes StepEvents so the decode shadow can record
  # K_queue + step-time predictions.  Export (NOT inline via a variable —
  # bash only treats LITERAL `VAR=val cmd` as an assignment) so the
  # backgrounded `setsid vllm serve` child inherits it.  Per-worker port.
  if [[ "${LICHT_V3}" == "true" ]]; then
    export LICHT_V3_STEP_EVENT_PUB_ADDR="tcp://0.0.0.0:$((STEP_EVENT_PORT_BASE + i * 2))"
    if [[ "${SHADOW_TIERING_EXPERIMENT}" == "true" ]]; then
      export LICHT_V3_SHADOW_INTENT_SUB_ADDR="tcp://${PROXY_IP_FOR_WORKERS}:$((SHADOW_INTENT_PORT_BASE + i))"
      export LICHT_V3_PREFILL_TOKENIZED_HINT_ADDR="tcp://${PROXY_IP_FOR_WORKERS}:$((SHADOW_TOOL_EVENT_PORT_BASE + i * 2))"
    else
      unset LICHT_V3_SHADOW_INTENT_SUB_ADDR
      unset LICHT_V3_PREFILL_TOKENIZED_HINT_ADDR
    fi
  fi

  prefill_output_dir="${SCRIPT_DIR}/agentmem_exp/prefill_${http_port}"
  rm -rf "${prefill_output_dir}"
  mkdir -p "${prefill_output_dir}"
  EXPECTED_TIMESTAMP_FILES+=(
    "${prefill_output_dir}/scheduler_timestamps"
    "${prefill_output_dir}/monitoring_timestamps"
  )

  NUMA_WRAP="$(numa_wrap_for_gpu "${gpu_id}")"
  [[ -n "${NUMA_WRAP}" ]] && echo "  prefill[$i]: numa-bind gpu ${gpu_id} via '${NUMA_WRAP}'"
  PYSPY_WRAP=()
  if [[ "${PYSPY_GIL}" == "true" ]]; then
    pyspy_output="${PYSPY_OUTPUT_DIR}/prefill_$((i + 1))_gil.json"
    PYSPY_WRAP=(py-spy record --subprocesses --threads --gil
      --full-filenames --rate "${PYSPY_RATE}" --format speedscope
      --output "${pyspy_output}" --)
    echo "  prefill[$i]: py-spy -> ${pyspy_output}"
  fi

  # --prefill-opt: optimal prefill stack (longcap_fcfs + theta + dynamic_chunk).
  # env-gated; needs the LICHT-V2 timeline (already on under --licht-v2/--licht-v3).
  # export (NOT inline) so the backgrounded setsid vllm serve child inherits it.
  # Ascend splitfuse otherwise index-selects C x max_model_len on CPU before
  # slicing to the active context. Keep calibration and serving on the same
  # direct C x (D+C) mask path; set this to 0 externally to bisect/regress.
  if [[ "${ASCEND_BASELINE}" != "true" ]]; then
    export VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK="${VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK:-1}"
  # Use ATB prefix-v2 on 128-aligned cached prefixes and FIA paged prompt on
  # arbitrary dynamic-chunk boundaries. Override with splitfuse to bisect.
    export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN="${VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN:-flash_prefix_v2}"
  fi
  # All custom no-chunk modes must use the correctness-preserving prefix path.
  # PrefillCacheHit is still the scheduler metadata state for a cache hit, but
  # attention_v1 dispatches it to PrefixV2/FIA when this selector is set.
  # Keep this explicit and unconditional across prefill-opt/prefill-fcfs so a
  # stale inherited value or a future branch cannot silently restore qlens.
  if [[ "${NO_CHUNK}" == "true" ]]; then
    export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN="flash_prefix_v2"
    echo "  prefill[$i]: no-chunk attention=PrefixV2 (128-aligned) / FIA fallback (unaligned); legacy qlens disabled (including Ascend baseline)"
    if [[ "${LICHT_FORCE_LEGACY_QLENS:-0}" == "1" ]]; then
      unset VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN
      echo "  prefill[$i]: diagnostic override -> legacy PrefillCacheHit/qlens"
    fi
  fi
  if [[ "${LAPS}" == "true" ]]; then
    export LICHT_LAPS_ENABLE=1
    export LICHT_LAPS_THRESHOLD="${LAPS_THRESHOLD}"
    export LICHT_SCHED_SCHEME=laps
    export LICHT_SCHED_HIT_PRED=1
    unset LICHT_DYN_CHUNK LICHT_DYN_KMAX LICHT_DYN_CHUNK_ALIGN
    unset LICHT_LONGCAP_ORDER LICHT_LONG_THETA LICHT_LONG_C LICHT_LONG_RESV
    unset LICHT_LONGCAP_FCFS_BREAK LICHT_LONGCAP_FOOTPRINT
    export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
    echo "  prefill[$i]: LAPS dual-queue (C_eff threshold=${LAPS_THRESHOLD}; nochunk; PrefixV2)"
  elif [[ "${PREFILL_OPT}" == "true" ]]; then
    if [[ "${LEGACY_RESERVATIONS}" == "true" ]]; then
      export LICHT_RESERVATION_LEGACY=1
    else
      unset LICHT_RESERVATION_LEGACY
    fi
    _brb_dir="${SCRIPT_DIR}/../../../dynamic_chunk/brb_cache"
    # one-time fingerprint-cached beta_r/b calibration on this gpu (cache hit
    # is instant; same-model gpus reuse the same json).
    # pass the SERVED config so the fingerprint + calibration match the engine.
    # LICHT_CAL_TP must match --tensor-parallel-size below (here: 1, one GPU per
    # prefill worker). For TP>1 pass a comma list as the gpu arg + set TP.
    if [[ -n "${BRB_OVERRIDE_FILE}" ]]; then
      if [[ ! -s "${BRB_OVERRIDE_FILE}" ]]; then
        echo "BRB override missing or empty: ${BRB_OVERRIDE_FILE}" >&2
        exit 1
      fi
      _brb_file="${BRB_OVERRIDE_FILE}"
      echo "  prefill[$i]: BRB override -> ${_brb_file}"
    else
      _brb_file="$(LICHT_CAL_MODEL="${MODEL_PATH}" LICHT_CAL_DTYPE="${DTYPE}" \
                 LICHT_CAL_MAXLEN="${MAX_MODEL_LEN}" \
                 LICHT_CAL_MAX_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
                 LICHT_CAL_ROPE_SCALING="${ROPE_SCALING}" \
                 LICHT_CAL_BRB_REFERENCE_FILE="${BRB_REFERENCE_FILE}" \
                 LICHT_CAL_GMU="${PREFILL_GPU_MEMORY_UTILIZATION}" \
                 LICHT_CAL_TP=1 \
                 python "${SCRIPT_DIR}/../../../dynamic_chunk/calibrate_brb.py" \
                  "${gpu_id}" "${_brb_dir}" 2>/dev/null \
                  | grep -oE 'BRB_RESULT_PATH=[^ ]+' | tail -1 | cut -d= -f2)"
    fi
    export LICHT_SCHED_SCHEME=longcap_fcfs
    export LICHT_LONGCAP_ORDER=long
    # Prefix-hit-aware scheduling: predict each waiting request's real cross-tier
    # (HBM+arena) prefix hit BEFORE scoring, so a returning round with a big
    # cached prefix (big prompt, small REAL remaining) is classified short ->
    # short lane -> admitted fast (not starved in the long lane).  Also makes
    # FCFS-break "close the long lane" (continue, shorts backfill) instead of a
    # hard break, and feeds dyn_chunk the real D/C.  Auto-on with longcap.
    export LICHT_SCHED_HIT_PRED=1
    export LICHT_LONG_THETA="${PREFILL_OPT_THETA}"   # presence enables the long throttle
    export LICHT_SHORT_RESERVE="${PREFILL_OPT_SHORT_RESERVE}"  # keep this frac KV free
                                                     # for shorts; longs use the rest
                                                     # (only throttled near-full, not by
                                                     # a fixed footprint cap)
    export LICHT_LONG_C="${PREFILL_OPT_LONGC}"
    export LICHT_LONG_RESV=1
    export LICHT_LONGCAP_FCFS_BREAK=1
    # θ 容量帽松绑: 本步若【所有短请求都进去了】(没有短请求因放不下被挡),
    # θ 帽就没有保护对象 → 对长请求松开 θ, 用 future-free 物理检查把空着的 KV
    # 塞满长请求, 直到某个长请求装不下为止. 短请求一旦有被挡下的, θ 立即恢复.
    # 解决"长请求多、短请求已塞满、但 KV 还空着被 θ 挡住"的浪费. 配合
    # LICHT_LONGCAP_FOOTPRINT=1(footprint 帽)使用.
    # θ-relax full: 没短请求被挡时松开 θ 帽、长请求填满空闲 KV(最大化显存利用)。
    # 零驱逐由 footprint 投影记账 + LICHTV2 timeline 双保。代价是 p50 有 trade-off
    # (混合负载实测会涨), 但走"最大利用+零驱逐"的系统故事时接受。CAP=1.0=全松。
    export LICHT_LONG_THETA_RELAX=1
    if [[ "${TEST_OLD}" == "true" ]]; then
      # --test: 在当前代码上【复现旧方案 390b27a】(F chunk + footprint OFF),
      # 用于对比"旧方案有没有前缀暴跌". 显式覆盖两版之间翻转的默认:
      #   * LICHT_LONGCAP_FOOTPRINT 现代码默认="1"(on) -> 必须显式关成 0 (旧=off)
      #   * DYN_PIN_CAP / RELAX_CAP 旧未设 -> unset 用代码默认(pin_cap=1, relax_cap=0.8)
      # 注意: scheduler.py 在两 commit 间改了 ~199 行, 非 env 门控的逻辑无法还原,
      #       所以这是【近似】旧方案; 要 100% 一致请用 worktree 跑 390b27a.
      export LICHT_LONGCAP_FOOTPRINT=0
      export LICHT_DYN_CHUNK=F
      export LICHT_DYN_SHORT_SET=all
      export LICHT_DYN_CLOW="${PREFILL_OPT_CLOW}"
      export LICHT_DYN_CHIGH="${PREFILL_OPT_CHIGH}"
      unset LICHT_DYN_KMAX LICHT_DYN_PIN_CAP LICHT_LONG_THETA_RELAX_CAP
      [[ -n "${_brb_file}" ]] && export LICHT_DYN_BRB_FILE="${_brb_file}"
      echo "  prefill[$i]: --test 旧方案复现[近似] (dynamic_chunk[F/all] band=${PREFILL_OPT_CLOW}-${PREFILL_OPT_CHIGH}"\
           "+ footprint OFF + pin_cap默认; longcap_fcfs/theta/θ-relax 同 prefill-opt)"
    else
      export LICHT_LONG_THETA_RELAX_CAP=0.9
      export LICHT_DYN_PIN_CAP=0    # chunk cap 不钉死(避免肥尾; kmax 已稳定护尾)
      export LICHT_LONGCAP_FOOTPRINT=1  # 投影 footprint θ帽(零驱逐记账; θ-relax 松它)
      # dynamic chunk = mode C(激进细切, 最低 p50) + per-request k_max 护尾:
      #   chunk = max(S*, ceil(C0/kmax)), C0=准入时总新增 prefill -> 单请求最多切
      #   kmax 段。只卡【巨请求】的重读爆炸(护 tail), 中小请求 S*>C0/kmax 碰不到
      #   地板 -> 照样细切(保 p50)。实测 C+kmax16 双优, p50/tail 压过 F 和 nochunk。
      if [[ "${NO_CHUNK}" == "true" ]]; then
        # --no-chunk 叠加: 关掉 dynamic chunk (回落 _licht_v2_chunk_size), 阈值由
        # PREFILL_EXTRA_ARGS 顶满 max_model_len -> 整 prompt 一次 prefill. 调度不变.
        export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
        echo "  prefill[$i]: PREFILL_OPT on + --no-chunk (dynamic_chunk OFF, 整 prompt 一次 prefill; PrefixV2 aligned/FIA fallback;"\
             "theta=${PREFILL_OPT_THETA} + C=${PREFILL_OPT_LONGC} + reservation + FCFS-break + footprint)"
      else
        export LICHT_DYN_CHUNK=C
        export LICHT_DYN_KMAX=16
        export LICHT_DYN_CHUNK_ALIGN=128
        export LICHT_DYN_DEGEN_NEWCHUNK=1   # S*=0 新长请求也切 C0/kmax 首块(协议默认)
        [[ -n "${_brb_file}" ]] && export LICHT_DYN_BRB_FILE="${_brb_file}"
        echo "  prefill[$i]: PREFILL_OPT on (shorts-first longcap_fcfs + theta=${PREFILL_OPT_THETA}"\
             "+ C=${PREFILL_OPT_LONGC} + reservation + FCFS-break + footprint + dynamic_chunk[C+kmax16]"\
             "+ short_reserve=${PREFILL_OPT_SHORT_RESERVE}; brb=${_brb_file:-default216})"
      fi
    fi
  elif [[ "${PREFILL_FCFS}" == "true" || "${PREFILL_SJFD}" == "true" ]]; then
    # --prefill-fcfs: DIAGNOSTIC baseline. Keep LICHT-V3 (round-kv arena reuse)
    # intact but strip the longcap admission stack:
    #   * priority = FCFS by arrival (LICHT_SCHED_SCHEME=fcfs) INSTEAD of the
    #     round-based licht score -> rounds of one conversation are NOT reordered
    #     apart, so a returning round's prefix is less likely evicted before it runs.
    #     This is FCFS-priority, not an absolute no-backfill guarantee: if the
    #     oldest request cannot be admitted under current constraints, the
    #     scheduler may skip it and try younger requests in the same step.
    #   * NO longcap (no theta / reserve / order / FCFS-break).
    #   * HIT_PRED stays ON: it is a side-effect-free cross-tier prefix-hit
    #     read (HBM local + arena/SSD via connector lookup), so FCFS/no-chunk
    #     reports and classifies by real reusable prefix without enabling
    #     timeline, longcap, or dynamic chunk.
    #   * chunk = 当前默认 dynamic_chunk (mode C + kmax16, 与 prefill-opt 相同),
    #     使 fcfs 基线与 prefill-opt 的唯一差别就是准入调度本身. 叠加 --no-chunk
    #     则关掉 dyn chunk, 阈值由 PREFILL_EXTRA_ARGS 顶满 max_model_len ->
    #     整 prompt 一次 prefill (真 no-chunk, 不是 native 5242 固定 chunk).
    # Purpose: test whether the low prefix-cache hit rate is caused by scheduling
    # reorder (longcap/score separating a conversation's rounds in time) vs the
    # arena itself. If hit rate recovers -> scheduling; if still low -> arena.
    if [[ "${PREFILL_SJFD}" == "true" ]]; then
      export LICHT_SCHED_SCHEME=sjf_deadline
      _sched_tag="PREFILL_SJFD"
    else
      export LICHT_SCHED_SCHEME=fcfs
      _sched_tag="PREFILL_FCFS"
    fi
    export LICHT_SCHED_HIT_PRED=1
    if [[ "${NO_CHUNK}" == "true" ]]; then
      export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
      echo "  prefill[$i]: ${_sched_tag} on + --no-chunk (scheme=${LICHT_SCHED_SCHEME} + 整 prompt 一次 prefill; PrefixV2 aligned/FIA fallback;"\
           "NO longcap, NO dynamic_chunk; HIT_PRED=HBM+arena/SSD)"
    elif [[ -n "${FIXED_CHUNK}" ]]; then
      # s53 固定 chunk 基线: 关 dynamic chunk, long_prefill_token_threshold=N
      # (与 5.2 prefill-only chunkN 同一机制: vllm_bench.py 313 行同参)
      unset LICHT_DYN_CHUNK LICHT_DYN_KMAX LICHT_DYN_CHUNK_ALIGN LICHT_DYN_PIN_CAP LICHT_DYN_BRB_FILE
      export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
      if [[ " ${PREFILL_EXTRA_ARGS[*]-} " != *" --long-prefill-token-threshold "* ]]; then
        PREFILL_EXTRA_ARGS+=(--long-prefill-token-threshold "${FIXED_CHUNK}")
      fi
      echo "  prefill[$i]: ${_sched_tag} + fixed-chunk=${FIXED_CHUNK} (scheme=${LICHT_SCHED_SCHEME}; NO dynamic_chunk; HIT_PRED on)"
    else
      # 同 prefill-opt 的 brb 标定 (fingerprint 缓存命中即秒回, 同卡型复用).
      _brb_dir="${SCRIPT_DIR}/../../../dynamic_chunk/brb_cache"
      _brb_file="$(LICHT_CAL_MODEL="${MODEL_PATH}" LICHT_CAL_DTYPE="${DTYPE}" \
                   LICHT_CAL_MAXLEN="${MAX_MODEL_LEN}" \
                   LICHT_CAL_MAX_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
                   LICHT_CAL_ROPE_SCALING="${ROPE_SCALING}" \
                   LICHT_CAL_BRB_REFERENCE_FILE="${BRB_REFERENCE_FILE}" \
                   LICHT_CAL_GMU="${PREFILL_GPU_MEMORY_UTILIZATION}" \
                   LICHT_CAL_TP=1 \
                   python "${SCRIPT_DIR}/../../../dynamic_chunk/calibrate_brb.py" \
                    "${gpu_id}" "${_brb_dir}" 2>/dev/null \
                    | grep -oE 'BRB_RESULT_PATH=[^ ]+' | tail -1 | cut -d= -f2)"
      export LICHT_DYN_CHUNK=C
      export LICHT_DYN_KMAX=8
      export LICHT_DYN_CHUNK_ALIGN=128
      export LICHT_DYN_DEGEN_NEWCHUNK=1   # S*=0 新长请求也切 C0/kmax 首块(协议默认)
      export LICHT_DYN_PIN_CAP=0    # 同 prefill-opt: cap 不钉死, kmax 护尾
      [[ -n "${_brb_file}" ]] && export LICHT_DYN_BRB_FILE="${_brb_file}"
      echo "  prefill[$i]: ${_sched_tag} on (scheme=${LICHT_SCHED_SCHEME} + dynamic_chunk[C+kmax16];"\
           "NO longcap; HIT_PRED=HBM+arena/SSD; brb=${_brb_file:-default216})"
    fi
  fi

  # Diagnostic only: apply after all prefill branches so the old qlens A/B
  # cannot be overwritten by the FCFS no-chunk PrefixV2 assignment above.
  if [[ "${NO_CHUNK}" == "true" &&
        "${LICHT_FORCE_LEGACY_QLENS:-0}" == "1" ]]; then
    unset VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN
    PREFILL_EXTRA_ARGS+=(
      --additional-config
      '{"ascend_scheduler_config":{"enabled":true,"enable_chunked_prefill":false}}'
    )
    echo "  prefill[$i]: final diagnostic attention override=legacy qlens"
  fi

  # No-chunk still uses Prefix V2's Ascend scheduler path. Keep the admission
  # shape non-chunked by retaining long_prefill_token_threshold=max_model_len;
  # enabling the Ascend flag is required for the correctness-preserving
  # Prefix V2 dispatch. With max-num-batched-tokens >= max-model-len the whole
  # prompt remains one scheduled chunk. The explicit legacy qlens diagnostic
  # switch above remains available for kernel A/B tests.
  if [[ "${NO_CHUNK}" == "true" &&
        "${LICHT_FORCE_LEGACY_QLENS:-0}" != "1" ]]; then
    PREFILL_EXTRA_ARGS+=(
      --additional-config
      '{"ascend_scheduler_config":{"enabled":true,"enable_chunked_prefill":true}}'
    )
    echo "  prefill[$i]: no-chunk PrefixV2 config enable_chunked_prefill=true; threshold=max_model_len"
  fi


  if [[ "${ASCEND_BASELINE}" != "true" ]]; then
    export LICHT_DYN_DEGEN_CAP=32768
  fi
  # vLLM-Ascend disables non-MLA chunked prefill unless the Ascend scheduler
  # flag is explicitly enabled.  The BRB calibration uses this exact config;
  # without it, dynamic LICHT chunks are mislabeled PrefillCacheHit and never
  # reach the flash_prefix_v2/FIA path selected above.
  if [[ "${NO_CHUNK}" != "true" && \
        "${VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN:-}" == "flash_prefix_v2" ]]; then
    PREFILL_EXTRA_ARGS+=(
      --additional-config
      '{"ascend_scheduler_config":{"enabled":true,"enable_chunked_prefill":true}}'
    )
  fi
  if [[ "${ASCEND_BASELINE}" == "true" ]]; then
    PREFILL_EXTRA_ARGS+=(
      --no-enable-chunked-prefill
      --enable-prefix-caching
    )
  fi
  assert_ascend_pd_baseline_env
  if command -v npu-smi >/dev/null 2>&1; then
    DEVICE_VISIBLE_ENV="ASCEND_RT_VISIBLE_DEVICES"
  else
    DEVICE_VISIBLE_ENV="CUDA_VISIBLE_DEVICES"
  fi
  env "${DEVICE_VISIBLE_ENV}=${gpu_id}" ASCEND_LAUNCH_BLOCKING="${PREFILL_ASCEND_LAUNCH_BLOCKING}" VLLM_USE_V1=1 VLLM_TRACE_REPLAY_PATH="${TRACE_REPLAY_PATH}" RUN_OUTPUT_DIR="${prefill_output_dir}" LICHT_ATTENTION_TRACE="${prefill_output_dir}/attention_trace.jsonl" AGENTMEM_INSTANCE_TAG="prefill_${http_port}" setsid ${NUMA_WRAP} "${PYSPY_WRAP[@]}" vllm serve "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${http_port}" \
    --tensor-parallel-size 1 \
    --seed "${SEED}" \
    --dtype "${DTYPE}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --trust-remote-code \
    --gpu-memory-utilization "${PREFILL_GPU_MEMORY_UTILIZATION}" \
    "${PREFILL_EXTRA_ARGS[@]}" \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pConnector\",\"kv_role\":\"kv_producer\",\"kv_port\":\"${kv_port}\",\"kv_connector_extra_config\":{\"proxy_ip\":\"${PROXY_IP_FOR_WORKERS}\",\"proxy_port\":\"${PROXY_DISCOVERY_PORT}\",\"http_port\":\"${http_port}\",\"send_type\":\"${KV_SEND_TYPE}\",\"p2p_num_channels\":\"16\",\"nccl_num_channels\":\"16\",\"request_completion_timeout_s\":\"${REQUEST_COMPLETION_TIMEOUT_S}\",\"get_retry_timeout_s\":\"${GET_RETRY_TIMEOUT_S}\",\"get_retry_interval_s\":\"${GET_RETRY_INTERVAL_S}\",\"round_kv_reuse_path\":\"${ROUND_KV_REUSE_PATH}\"}}" \
    > "prefill_prod_$((i + 1)).log" 2>&1 &
  PIDS+=("$!")
done

# The tokenized-arrival sender belongs only to prefill API processes. Each
# already inherited its per-prefill address above; do not let decode APIs emit
# duplicate arrivals to the last prefill sidecar.
unset LICHT_V3_PREFILL_TOKENIZED_HINT_ADDR

# prefill scheduling env is prefill-only: clear before launching decode workers
# so decode scheduling is untouched.
unset VLLM_ASCEND_NOCHUNK_SWIGLU_MEMPOOL
if [[ "${PREFILL_OPT}" == "true" || "${PREFILL_FCFS}" == "true" ]]; then
  unset LICHT_SCHED_SCHEME LICHT_LONGCAP_ORDER LICHT_LONG_THETA LICHT_SHORT_RESERVE LICHT_LONG_C LICHT_LONG_RESV LICHT_LONGCAP_FCFS_BREAK LICHT_SCHED_HIT_PRED LICHT_LONG_THETA_RELAX LICHT_DYN_CHUNK LICHT_DYN_SHORT_SET LICHT_DYN_CLOW LICHT_DYN_CHIGH LICHT_DYN_BRB_FILE LICHT_RESERVATION_LEGACY
fi

echo "Starting decode workers..."
echo "  decode: ASCEND_LAUNCH_BLOCKING unset (forced off for ACL graph compatibility)"
for i in "${!DECODE_GPU_ARRAY[@]}"; do
  unset LICHT_LAPS_ENABLE LICHT_LAPS_THRESHOLD LICHT_SCHED_SCHEME
  gpu_id="${DECODE_GPU_ARRAY[$i]}"
  http_port=$((DECODE_HTTP_PORT_BASE + i * 2))
  kv_port=$((DECODE_KV_PORT_BASE + i * 2))
  DECODE_PORTS+=("${http_port}")

  echo "  decode[$i]: gpu=${gpu_id}, http_port=${http_port}, kv_port=${kv_port}"
  DECODE_EXTRA_ARGS=()
  # Decode runs eager unless --decode-cuda-graph is passed (prefill is always
  # eager, hardcoded below).
  if [[ "${DECODE_CUDA_GRAPH}" != "true" ]]; then
    DECODE_EXTRA_ARGS+=(--enforce-eager)
  else
    [[ "$i" == "0" ]] && echo "  decode: CUDA graph ENABLED (eager off) — watch startup for 'Capturing CUDA graphs' + check trace_replay match"
  fi
  # The proxy samples /metrics periodically for reactive decode routing.
  # Uvicorn has no per-path access-log filter, so suppress decode HTTP access
  # lines as a whole while retaining EngineCore/scheduler/error logs.
  if [[ "${LICHT_DECODE_LB}" == "1" && "${LICHT_DECODE_LB_SUPPRESS_METRICS_LOG}" == "1" ]]; then
    DECODE_EXTRA_ARGS+=(--disable-uvicorn-access-log)
  fi
  if (( MAX_MODEL_LEN > 0 )); then
    DECODE_EXTRA_ARGS+=(--max-model-len "${MAX_MODEL_LEN}")
  fi
  if [[ -n "${ROPE_SCALING}" ]]; then
    DECODE_EXTRA_ARGS+=(--rope-scaling "${ROPE_SCALING}")
  fi
  if [[ "${ASCEND_BASELINE}" == "true" ]] &&
     (( MAX_NUM_BATCHED_TOKENS > 0 )); then
    DECODE_EXTRA_ARGS+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
  elif (( MAX_NUM_SEQS > 0 )); then
    DECODE_EXTRA_ARGS+=(--max-num-batched-tokens "${MAX_NUM_SEQS}")
  fi
  if [[ "${LICHT}" == "true" ]]; then
    DECODE_EXTRA_ARGS+=(--licht)
  fi
  if [[ "${LICHT_V2}" == "true" ]]; then
    DECODE_EXTRA_ARGS+=(--licht-v2)
  fi
  if [[ "${LICHT_V3}" == "true" ]]; then
    DECODE_EXTRA_ARGS+=(--licht-v3)
  fi
  if [[ "${ASCEND_BASELINE}" == "true" ]]; then
    DECODE_EXTRA_ARGS+=(
      --no-enable-chunked-prefill
      --enable-prefix-caching
    )
  else
    DECODE_EXTRA_ARGS+=(--enable-chunked-prefill)
  fi
  assert_ascend_pd_baseline_env
  # LICHT-V3: decode shadow SUBSCRIBEs to the matching prefill's StepEvent
  # channel (round-robin if there are more decodes than prefills).  Export
  # so the backgrounded `setsid vllm serve` child inherits it.
  if [[ "${LICHT_V3}" == "true" ]]; then
    pf_idx=$(( i % ${#PREFILL_GPU_ARRAY[@]} ))
    export LICHT_V3_STEP_EVENT_SUB_ADDR="tcp://${PROXY_IP_FOR_WORKERS}:$((STEP_EVENT_PORT_BASE + pf_idx * 2))"
    if [[ "${LICHT_V3_SHADOW_SIDECAR}" == "1" ]]; then
      # s53 2P fix: broadcast decode-finish events to ALL prefill
      # sidecars (JSQ may route the next round to any prefill; the old
      # single-target i mod nP wiring starved shadow replay -> prefetch
      # dead). Comma-separated list, one entry per prefill sidecar.
      _push_addrs=""
      for _pf_i in "${!PREFILL_GPU_ARRAY[@]}"; do
        _a="tcp://${PROXY_IP_FOR_WORKERS}:$((SHADOW_TOOL_EVENT_PORT_BASE + _pf_i * 2))"
        _push_addrs="${_push_addrs:+${_push_addrs},}${_a}"
      done
      export LICHT_V3_SHADOW_SIDECAR_PUSH_ADDR="${_push_addrs}"
    else
      unset LICHT_V3_SHADOW_SIDECAR_PUSH_ADDR
    fi
  fi
  # s53 2P fix: preconnect to ALL prefills (comma list). The old
  # single-target (i %% nP) form left half the comm pairs to lazy-init under
  # traffic -> libhccl init race -> prefill SIGABRT/hang (1P was unaffected).
  preconnect_address=""
  for pf_i in "${!PREFILL_GPU_ARRAY[@]}"; do
    addr="${PROXY_IP_FOR_WORKERS}:$((PREFILL_KV_PORT_BASE + pf_i * 2))"
    preconnect_address="${preconnect_address:+${preconnect_address},}${addr}"
  done

  decode_output_dir="${SCRIPT_DIR}/agentmem_exp/decode_${http_port}"
  rm -rf "${decode_output_dir}"
  mkdir -p "${decode_output_dir}"
  EXPECTED_TIMESTAMP_FILES+=(
    "${decode_output_dir}/scheduler_timestamps"
    "${decode_output_dir}/monitoring_timestamps"
  )

  NUMA_WRAP="$(numa_wrap_for_gpu "${gpu_id}")"
  [[ -n "${NUMA_WRAP}" ]] && echo "  decode[$i]: numa-bind gpu ${gpu_id} via '${NUMA_WRAP}'"
  PYSPY_WRAP=()
  if [[ "${PYSPY_GIL}" == "true" ]]; then
    pyspy_output="${PYSPY_OUTPUT_DIR}/decode_$((i + 1))_gil.json"
    PYSPY_WRAP=(py-spy record --subprocesses --threads --gil
      --full-filenames --rate "${PYSPY_RATE}" --format speedscope
      --output "${pyspy_output}" --)
    echo "  decode[$i]: py-spy -> ${pyspy_output}"
  fi
  if command -v npu-smi >/dev/null 2>&1; then
    DEVICE_VISIBLE_ENV="ASCEND_RT_VISIBLE_DEVICES"
  else
    DEVICE_VISIBLE_ENV="CUDA_VISIBLE_DEVICES"
  fi
  env -u ASCEND_LAUNCH_BLOCKING "${DEVICE_VISIBLE_ENV}=${gpu_id}" VLLM_USE_V1=1 VLLM_TRACE_REPLAY_PATH="${TRACE_REPLAY_PATH}" RUN_OUTPUT_DIR="${decode_output_dir}" AGENTMEM_INSTANCE_TAG="decode_${http_port}" setsid ${NUMA_WRAP} "${PYSPY_WRAP[@]}" vllm serve "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${http_port}" \
    --tensor-parallel-size 1 \
    --seed "${SEED}" \
    --dtype "${DTYPE}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --trust-remote-code \
    --gpu-memory-utilization "${DECODE_GPU_MEMORY_UTILIZATION}" \
    "${DECODE_EXTRA_ARGS[@]}" \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pConnector\",\"kv_role\":\"kv_consumer\",\"kv_port\":\"${kv_port}\",\"kv_connector_extra_config\":{\"proxy_ip\":\"${PROXY_IP_FOR_WORKERS}\",\"proxy_port\":\"${PROXY_DISCOVERY_PORT}\",\"http_port\":\"${http_port}\",\"send_type\":\"${KV_SEND_TYPE}\",\"p2p_num_channels\":\"16\",\"nccl_num_channels\":\"16\",\"preconnect_address\":\"${preconnect_address}\",\"request_completion_timeout_s\":\"${REQUEST_COMPLETION_TIMEOUT_S}\",\"get_retry_timeout_s\":\"${GET_RETRY_TIMEOUT_S}\",\"get_retry_interval_s\":\"${GET_RETRY_INTERVAL_S}\",\"round_kv_reuse_path\":\"${ROUND_KV_REUSE_PATH}\"}}" \
    > "decode_prod_$((i + 1)).log" 2>&1 &
  PIDS+=("$!")
done
fi

READY_TIMEOUT_PORTS=()

if [[ "${ASCEND_BASELINE}" == "true" ]]; then
  echo "Waiting standalone workers..."
else
  echo "Waiting prefill workers..."
fi
for port in "${PREFILL_PORTS[@]}"; do
  if ! wait_for_http_ready "${port}" "${WAIT_TIMEOUT_SECONDS}"; then
    READY_TIMEOUT_PORTS+=("prefill:${port}")
  fi
done

if [[ ${#DECODE_PORTS[@]} -gt 0 ]]; then
  echo "Waiting decode workers..."
fi
for port in "${DECODE_PORTS[@]}"; do
  if ! wait_for_http_ready "${port}" "${WAIT_TIMEOUT_SECONDS}"; then
    READY_TIMEOUT_PORTS+=("decode:${port}")
  fi
done

echo ""
if [[ ${#READY_TIMEOUT_PORTS[@]} -gt 0 ]]; then
  echo "Warning: readiness check timed out for the following endpoints:"
  for item in "${READY_TIMEOUT_PORTS[@]}"; do
    echo "  - ${item}"
  done

  if [[ "${FAIL_ON_WAIT_TIMEOUT}" == "true" ]]; then
    echo "Configured with --fail-on-wait-timeout, exiting launcher."
    exit 1
  fi

  echo "Continuing to run existing processes; launcher will wait until Ctrl+C."
else
  echo "All services are ready."
fi
echo "Proxy endpoint: http://127.0.0.1:${PROXY_API_PORT}"
echo "Per-instance timestamps directory: ${SCRIPT_DIR}/agentmem_exp"
echo ""
echo "Example test request:"
echo "curl http://127.0.0.1:${PROXY_API_PORT}/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{\"model\":\"${MODEL_PATH}\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":64,\"stream\":false}'"
echo ""
echo "Press Ctrl+C to stop all services."

wait
