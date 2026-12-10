# Ascend CPU-NPU KV Cache 传输设计

## 1. 文档范围

本文以 `ascend_cpu_npu_kv_transfer_old.md` 为基线，记录两类 Ascend 特有优化：

- LICHT round-KV 在 CPU 共享内存 arena 与 NPU paged KV cache 之间的传输；
- KV prefix 加载完成后，chunked prefill 如何选择 SplitFuse、Prefix-v2 和 FIA。

重点是 Ascend 与 CUDA 不同的内存访问约束、128-token page/layout 适配，以及旧
SplitFuse 路径中 `C * max_model_len` 巨型临时 mask 的消除。

本文不讨论 prefill 到 decode 的在线 HCCL block migration；该路径见
[Ascend HCCL KV 迁移流水线](ascend_hccl_kv_pipeline.md)。

主要实现文件：

```text
vllm/v1/core/sched/licht_v3/round_kv_store.py
vllm/v1/core/sched/licht_v3/arena_lru_store.py
vllm/v1/core/sched/licht_v3/fused_scatter.py
vllm/v1/core/sched/licht_v3/csrc_npu/fused_scatter_npu.cpp
vllm/v1/core/sched/licht_v3/csrc_npu/fused_scatter_npu_kernel.cpp
/root/work/AgentMem/third_party/vllm-ascend/vllm_ascend/attention/attention_mask.py
/root/work/AgentMem/third_party/vllm-ascend/vllm_ascend/attention/attention_v1.py
/root/work/AgentMem/third_party/vllm-ascend/vllm_ascend/worker/model_runner_v1.py
vllm/v1/core/sched/scheduler.py
```

## 2. 当前生产默认值

生产 launcher 当前默认：

```bash
LICHT_ROUND_KV_TRANSFER_MODE=staging_per_layer
LICHT_ROUND_KV_PIPELINE=1
LICHT_ROUND_KV_STAGE_MB=512
LICHT_ROUND_KV_NPU_STORE_CONCURRENCY=1
LICHT_ROUND_KV_WRITERS=4
LICHT_ROUND_KV_FUSED=1
LICHT_ROUND_KV_LRU=1
VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK=1
VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
```

启用 dynamic chunk 的生产模式还设置：

```bash
LICHT_DYN_CHUNK_ALIGN=128
```

NPU round-KV 不注册整个 arena，使用 bounded pinned CPU stage、NPU stage 和
AscendC fused scatter/gather。attention 优化只改变 prefix KV 的消费方式，不复制
整份 KV cache。

## 3. Arena 数据布局

CPU arena 的 slot 是 block-major：

```text
arena[slot, layer, K/V, ...rest]
```

一个 slot 包含一个 block 的全部层和 K/V，因此 slot 内存连续：

```text
slot_bytes = layers * 2 * product(rest) * element_size
```

NPU paged KV 每层一个 tensor，block 轴支持两种布局：

```text
dim == 1: layer[K/V, physical_block, ...rest]  # FlashAttention
dim == 0: layer[physical_block, K/V, ...rest]  # MLA/其他布局
```

load 是 scatter：

```text
CPU arena slot -> NPU staging -> paged KV physical block
```

store 是 gather：

```text
paged KV physical block -> NPU staging -> CPU arena slot
```

## 4. 为什么不使用 AscendC 直读 host arena

CUDA 版本可以 `cudaHostRegister` 后让 CUDA kernel 直接访问 mapped host memory。
Ascend 上曾尝试：

```text
aclrtHostRegister(arena, ACL_HOST_REGISTER_MAPPED)
-> mapped pointer
-> AscendC AIV 将其作为 GM 解引用
```

在 910B3 上，host registration 和 mapped pointer 获取可以成功，但 AIV 解引用会
触发 `507035 vector core exception`。

结论：

- `aclrtHostRegister` 可以服务 ACL DMA；
- 它不保证 AICore/AIV 能直接访问该 host pointer；
- 已删除的 Ascend direct-host kernel 不应恢复；
- AscendC fused kernel 只访问 NPU GM。

## 5. 四种 NPU mode 与回退链

`LICHT_ROUND_KV_TRANSFER_MODE` 是唯一选择器：

| mode | CPU↔NPU | NPU paged KV 变换 | 全 arena 注册 |
|---|---|---|---|
| `dma` | registered arena + ACL DMA | 每个连续 span 直接 memcpy | 是 |
| `staging` | CPU tensor ↔ NPU all-layer stage | fused scatter/gather | 否 |
| `staging_per_layer` | bounded pinned/NPU stage | fused scatter/gather，含流水和 block-major 双缓冲 | 否 |
| `torch` | PyTorch copy | PyTorch indexed operation | 否 |

优化模式初始化或运行失败时，只允许：

```text
configured mode -> torch
```

不允许 `dma -> staging -> staging_per_layer` 级联回退。首次失败后
`effective_mode` 设为 `torch`，同时清空 fused/direct function，后续请求保持明确
一致的行为。日志格式：

```text
round-kv NPU TRANSFER FALLBACK: ... configured=... previous=...
operation=... fallback=torch
```

## 7. 当前核心：block-major 双缓冲

### 7.1 设计变化

旧同步实现按 layer 遍历 arena：

```text
for layer in 32 layers:
  gather scattered slots for this layer
  H2D
  scatter
  synchronize
```

这会对 block-major arena 做 32 次 strided host gather，并产生每层 host/NPU
同步。

当前同步 load 和 Phase2 direct store 改为 block-major chunk：

```text
chunk = N 个完整 slots
shape = [N, all_layers, K/V, ...rest]
```

每个 chunk 同时包含全部层，与 arena 物理布局一致。

### 7.2 有界 ping-pong buffer

load 和 store 各缓存一组双缓冲：

```text
2 x pinned CPU buffer
2 x NPU staging buffer
```

单 buffer 容量：

```text
min(max(STAGE_MB / 2, slot_bytes), 256 MiB)
```

然后向下取整为完整 slot 数。两个方向分别缓存 buffer，避免每个 Phase2/store 或
decode admission 重新分配数百 MiB NPU tensor，降低 allocator 碎片和启动抖动。

slot 复用规则：只有该 slot 的 event 完成，并且必要的 host copy 已完成后，才能
被下一 chunk 覆盖。


## 8. AscendC fused scatter/gather

AscendC kernel 只处理 NPU staging 与 paged KV，不访问 CPU arena。

连续任务单元是一个 `(block, layer, K/V)` span。当前 kernel 按 16 KiB tile 搬运，
使用两个 UB buffer：

```text
UB0: MTE2 read tile 0 -> MTE3 write tile 0 -> read tile 2
UB1:                      read tile 1 -> write tile 1
```

一个 UB 只有在自己的 MTE3-to-MTE2 event 完成后才能复用。常规 KV span 满足
32-byte 对齐；非对齐 `P` 回退标量 copy，避免 DataCopy 向上取整越界。

当前 kernel 保持单 AIV。历史上直接用 `GetBlockIdx()` 做静态多 AIV 分片会产生
数据空洞；在没有可靠 dynamic work queue 前不能恢复该方案。

## 9. ACL DMA 模式的边界

DMA 不要求整个逻辑 KV 连续，但每次 memcpy 的 source/destination span 必须连续。
一个 `(slot, layer, K/V)` span 连续，所以 `dma` 正确；问题在命令数量：

```text
blocks * layers * 2
```

例如 16 blocks、32 layers 需要 1024 次 ACL DMA submission。注册整个 arena 不会
合并这些 runtime 命令。

因此 `dma` 是保留的实验/回退模式，不是当前生产默认。它适合 block 很少、span
较大，或未来 source/destination 都能合法合并的场景。

## 10. 内存与并发边界

### 10.1 Staging 内存

生产 `LICHT_ROUND_KV_STAGE_MB=512` 是双缓冲总预算。实现还将单 buffer 限制为
256 MiB，并至少容纳一个完整 slot。

### 10.2 Store 并发

生产默认：

```bash
LICHT_ROUND_KV_NPU_STORE_CONCURRENCY=1
```

CPU writer 可以并发，但同一进程中占用 NPU gather/DMA 资源的 store 由
`BoundedSemaphore` 限制。这样既允许后台 CPU persistence，又避免多个 D2H store
抢占 prefill/decode forward。

### 10.3 Queue backpressure

store queue 有 high-water mark；持续过载会让 enqueue 等待，而不是丢数据或无界
分配。source KV 只有在对应 store completion 被消费后才允许释放。

## 11. 性能数据与解释

Ascend 910B3、BF16 microbenchmark 的历史机制对比：

| 场景 | 时间 |
|---|---:|
| DMA load，1024 次小 copy | 12.81 ms |
| DMA store，1024 次小 copy | 19.06 ms |
| tiled staged load | 0.91 ms |
| tiled staged store | 0.78 ms |
| scatter kernel，双 UB 后 | 0.263 ms |
| gather kernel，双 UB 后 | 0.264 ms |

这些是机制 microbenchmark，不是完整 serving latency。

2026-07-21 服务日志中的 `STAGED-DIRECT store` 覆盖 1 到 289 blocks：小请求主要
受固定 host copy/调度开销影响；较大请求常见约 2.7-4.0 GiB/s。日志中 host copy
通常占 total 的主要部分，说明当前瓶颈更多在 scattered arena slot 的 host
memmove/内存带宽，而不是约 0.26 ms 的 fused kernel。

因此，优化优先级应是：

1. block-major host gather/copy；
2. NUMA 与 worker 数；
3. buffer reuse 和 NPU/CPU overlap；
4. 最后才是增加 AIV 数量。

## 12. 日志与诊断

启动时确认 configured/effective mode：

```text
round-kv NPU TRANSFER MODE
round-kv FUSED scatter ON
round-kv LRU arena bound
```

首次成功方向：

```text
round-kv NPU TRANSFER ACTIVE
```

运行时关键日志：

```text
round-kv STAGING-BLOCK-MAJOR load
round-kv STAGED-DIRECT store
round-kv STAGING-PER-LAYER pipeline
round-kv STAGING-PER-LAYER store
round-kv NPU TRANSFER FALLBACK
```

若出现 post-load generation mismatch，说明 pin/evict/generation 不变量被破坏，
属于正确性错误，不应仅重试掩盖。

## 13. 正确性测试要求

修改 CPU-NPU KV 路径至少覆盖：

1. `dim == 1` 与 `dim == 0`；
2. scatter 与 gather；
3. 单 block、跨 stage cap、多 chunk；
4. block-major 双缓冲两个 slot 的交替复用；
5. aligned 与 non-aligned `P`；
6. LRU pin、generation validation、unpin；
7. content-address hit、MISS 与 publish-after-write；
8. Phase2 store completion 与 source release 顺序；
9. decode ACL graph 前 full-load fence；
10. prefill per-layer pipeline 的 wait/finish；
11. optimized mode 失败后只回退 torch；
12. 进程重启后 prefill/decode 对同一 arena metadata 的一致性。

NPU focused test：

```bash
cd vllm/v1/core/sched/licht_v3/csrc_npu
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=$PWD:$PYTHONPATH \
  python test_direct_arena_npu.py
```

服务验证必须同时检查数据正确性、arena generation、source release 和 decode graph
稳定性；只看到 copy API 返回成功不构成端到端验证。

## 14. 后续优化停止条件

1. 如果 `device_wait_ms` 已被 host gather 覆盖，不增加 NPU pipeline 复杂度；
2. 如果 `host_gather_ms` 占主导，优先做 NUMA/locality 和连续 slot 合并；
3. 只有 fused kernel 再次成为关键路径，才实现可靠的多 AIV dynamic task queue；
4. 不恢复 AIV direct-host pointer；
5. 不为了“异步”取消 decode graph 前的 full-load fence；
6. 以完整 request latency、正确 source 生命周期和有界 staging footprint 为判据，
   不只比较单个 kernel 时间。
