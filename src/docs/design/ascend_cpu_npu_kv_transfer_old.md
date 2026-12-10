# Ascend CPU-NPU KV Cache 传输设计

## 1. 文档范围

本文描述 LICHT round-KV 在 CPU 共享内存 arena 与 Ascend NPU paged KV
cache 之间的完整传输设计，包括：

- 原始 CUDA 方案的工作方式；
- Ascend 上被否定的 AICore 直读 host memory 方案；
- ACL DMA 与 staging 两类方案的差异；
- 当前推荐的 `staging_per_layer` 流水方案；
- host memory 注册边界、正确性约束与性能数据；
- 后续多 AIV 优化的前提和停止条件。

相关实现文件：

- `vllm/v1/core/sched/licht_v3/round_kv_store.py`
- `vllm/v1/core/sched/licht_v3/fused_scatter.py`
- `vllm/v1/core/sched/licht_v3/csrc_npu/fused_scatter_npu.cpp`
- `vllm/v1/core/sched/licht_v3/csrc_npu/fused_scatter_npu_kernel.cpp`

## 2. 数据布局

CPU arena 是一块共享内存 mmap，逻辑布局为：

```text
arena[slot, layer, kv, ...rest]
```

`kv` 的大小为 2，分别表示 K 和 V。固定一个 `(slot, layer, kv)` 后，
其数据是 `P = product(rest)` 个连续的 fp16/bf16 元素。

NPU paged KV cache 每层一个 tensor，其 block 轴取决于模型布局：

```text
dim == 1: layer[kv, physical_block, ...rest]
dim == 0: layer[physical_block, kv, ...rest]
```

一次包含 `nb` 个 block、`nL` 层的传输量为：

```text
bytes = nb * nL * 2 * P * element_size
```

因此 load 是 scatter，store 是 gather：

```text
load:
  arena[source_slot, layer, kv]
    -> paged_kv[layer, destination_block, kv]

store:
  paged_kv[layer, source_block, kv]
    -> arena[destination_slot, layer, kv]
```

arena 中不同 slot、不同 layer 以及 paged KV 中不同 physical block 在全局上
是离散的，但每个 `(slot, layer, K/V)` span 本身是连续的。这个事实决定了
DMA 和 staging 都可以正确工作。

## 3. 原始 CUDA 方案

最早的实现是 Python/PyTorch 多层循环：

```text
for layer:
  for block:
    for kv in {K, V}:
      memcpy
```

一个请求可能触发几千次小 copy 或 kernel launch，提交开销远大于实际数据搬运
时间。

后来的 CUDA fused direct 方案执行：

1. 使用 `cudaHostRegister` 注册 CPU arena；
2. 获得 GPU 可访问的 mapped host memory；
3. 启动一个 fused CUDA kernel；
4. kernel 直接读取或写入 host arena，并在 GPU paged KV 中完成 scatter/gather。

这个方案同时消除了 Python 循环、大量小 launch 和 GPU staging tensor，依赖的
关键能力是 CUDA 对 mapped host memory 的 kernel 访问支持。

`cudaHostRegister` 的成功不能推广成“所有加速器的计算核都能解引用注册后的
host pointer”。Ascend 必须按其内存模型重新设计。

## 4. 被否定的 Ascend direct-host kernel

最初尝试过与 CUDA 类似的方案：

```text
aclrtHostRegister(arena, ACL_HOST_REGISTER_MAPPED)
  -> mapped pointer
  -> AscendC AIV kernel 直接读写 mapped pointer
```

该方案已被设备实验否定：

- `aclrtHostRegister` 本身成功；
- runtime 也返回了 mapped pointer；
- 但 AscendC kernel 将该地址作为 GM 解引用时，在 Ascend 910B3 上触发
  `507035 vector core exception`。

结论是：ACL host registration 可以作为 ACL DMA 的注册前提，但不能证明
AICore/AIV 能把返回地址当作普通 device GM 使用。

因此，已删除的 AICore direct-arena kernel 不应恢复。Ascend 的 direct 路径
只能使用 runtime 支持的 `aclrtMemcpyAsync`。

## 5. DMA 为什么不要求整个 arena 连续

DMA 要求每一次提交的 source range 和 destination range 连续，不要求整个逻辑
tensor 或所有 page block 构成一个连续区间。

本设计中，一个 `(slot, layer, K/V)` span 在两端都是连续的，长度为：

```text
span_bytes = P * sizeof(fp16_or_bf16)
```

因此 DMA 路径可以正确执行：

```text
for layer in layers:
  for selected_block in selected_blocks:
    for kv in {K, V}:
      aclrtMemcpyAsync(dst_span, src_span, span_bytes, direction)
```

问题不在空间连续性，而在 DMA 提交次数。以 16 blocks、32 layers 为例：

```text
16 * 32 * 2 = 1024 次 DMA
```

注册 arena 不会消除这 1024 次 runtime command submission。

## 6. 四种 NPU 传输模式

由 `LICHT_ROUND_KV_TRANSFER_MODE` 选择唯一模式：

| 模式 | Load | Store | 是否注册整个 arena |
|---|---|---|---|
| `dma` | registered CPU arena -> ACL H2D DMA -> paged KV | paged KV -> ACL D2H DMA -> registered CPU arena | 是 |
| `staging` | CPU arena -> NPU staging -> fused scatter | fused gather -> NPU staging -> CPU arena | 否 |
| `staging_per_layer` | 单层 CPU 数据 -> 单层 NPU staging -> fused scatter | fused gather -> 单层 NPU staging -> 单层 CPU 数据 | 否 |
| `torch` | PyTorch copy 与 indexed operation | PyTorch copy 与 indexed operation | 否 |

模式初始化或运行失败时直接回退到 `torch`。`dma`、`staging` 和
`staging_per_layer` 不会互相隐式回退，保证日志、性能对比和故障行为明确。

## 7. 当前推荐方案：staging_per_layer

当前推荐 Ascend serving 使用 `staging_per_layer`。它具有以下性质：

- NPU staging 内存最多为一层，并受 `LICHT_ROUND_KV_STAGE_MB` 限制；
- 不注册整个共享内存 arena；
- CPU 与 NPU 之间使用批量 tensor copy；
- NPU staging 与 paged KV 之间使用 fused AscendC scatter/gather；
- load 按模型 forward 的 layer 顺序流水，可以与 layer compute 重叠。

### 7.1 Load 完整时序

一次 arena LRU 命中后的 load 流程如下：

1. LRU pin 住 source slots，并解析 destination physical blocks；
2. driver thread 创建单层 NPU staging：

   ```text
   staging[stage_blocks, 1, 2, ...rest]
   ```

3. 当本次 layer wave 不超过 staging cap 时，同时创建一个有界的 CPU pinned
   layer buffer；
4. layer 0 执行：

   ```text
   mmap arena slice
     -> CPU pinned layer buffer
     -> async H2D
     -> NPU staging
     -> fused scatter
     -> paged KV layer 0
   ```

5. copy stream 记录 layer event，并将 event 发布给 forward；
6. forward 在使用 layer 0 前调用 `wait_layer(layer_0)`，compute stream 等待该
   event，然后释放 driver gate；
7. forward 计算 layer i 时，driver 在独立 load stream 上提交 layer i+1 的
   H2D 与 scatter；
8. driver 在复用 pinned/NPU staging buffer 前同步上一层 event；
9. forward 结束后，`finish_pipelined()` 等待最后一个 event，验证 LRU slot
   generation，然后 release pin。

该流水只预取一层。这样可以明确 buffer lifetime，并将额外 NPU/pinned memory
控制在一层以内。

如果 wave 超过 `LICHT_ROUND_KV_STAGE_MB`，实现会分 chunk。为避免同时 pin
所有 chunk，大 wave 保留已有 pageable-source 路径。

### 7.2 同步 staging_per_layer load

未启用 forward pipeline 或异步 request loader 使用同步 per-layer 路径：

```text
for layer:
  arena layer -> bounded CPU pinned stage -> NPU stage -> fused scatter
  wait layer event
```

其内存边界与异步 pipeline 相同，只是不与模型计算重叠。

### 7.3 Store 完整时序

store 与 load 对称：

```text
paged KV layer
  -> fused AscendC gather
  -> NPU staging
  -> async D2H
  -> bounded CPU pinned stage
  -> final pageable CPU tensor / arena writer
```

D2H 完成后才把 pinned stage 拷入最终 CPU tensor，保证 pinned buffer 复用时
不会覆盖尚未完成的传输。

## 8. AscendC fused scatter/gather

AscendC kernel 只访问 NPU GM，不接触 CPU arena。CPU arena 与 NPU staging 的
传输由 PyTorch/ACL runtime 完成。

### 8.1 最初的正确性版本

最初为了修复多 worker 漏数据，kernel 固定为一个 AIV，并逐元素执行：

```text
for element in all spans:
  decode block/layer/KV/offset
  dst[offset] = src[offset]
```

该实现正确，但每个元素都需要除法、取模、地址计算以及一次标量 GM load/store。

### 8.2 当前 tile + 双 UB buffer 版本

当前实现将 `(block, layer, K/V)` 作为连续 span，每个 span 只计算一次起始地址，
然后以 16 KiB tile 搬运：

```text
for each contiguous KV span:
  for each 16 KiB tile:
    MTE2: source GM -> UB tile
    MTE3: UB tile -> destination GM
```

kernel 使用两个 UB buffer：

```text
time --->

UB0: MTE2 read tile 0 | MTE3 write tile 0 | MTE2 read tile 2 | ...
UB1:                  | MTE2 read tile 1  | MTE3 write tile 1 | ...
```

当 MTE3 写回 UB0 时，MTE2 可以读取 UB1。某个 UB buffer 只有在自己的
MTE3-to-MTE2 event 完成后才会复用。

常规 KV shape 满足 32-byte 对齐。若 `P` 不对齐，kernel 回退到标量 copy，
避免 `DataCopy` 向上取整导致越界。

## 9. AIV、AIC 与当前单 AIV 决策

- AIC（AI Cube core）主要执行矩阵乘和 Cube 计算；
- AIV（AI Vector core）主要执行向量运算、UB 操作和 MTE 数据搬运；
- 当前测试设备查询到 20 个 AIC 和 40 个 AIV。

虽然设备有 40 个 AIV，当前 fused kernel 仍使用一个 AIV。原因是 bare kernel
实验中，`GetBlockIdx()` 暴露的 worker id 不能稳定地作为连续逻辑任务编号。
此前使用下面的静态分片会产生数据空洞：

```text
for task = GetBlockIdx(); task < total; task += GetBlockNum()
```

固定一个 AIV 后正确性稳定；tile 与双 UB buffer 优化后，kernel 时间已经低于
host transfer 时间，因此当前不值得用错误风险换取有限的理论收益。

如果未来服务 profiling 证明 kernel 仍处于关键路径，多 AIV 必须通过经过验证的
动态 task allocator 实现，例如 GM atomic work queue 或 runtime 支持的逻辑
task launch API，不能重新使用 raw physical block id 静态切分。

## 10. Host memory 注册边界

必须区分两种不同机制：

| 机制 | 目的 | 大小与生命周期 | 使用模式 |
|---|---|---|---|
| `aclrtHostRegister(arena)` | 允许 ACL DMA 直接访问共享内存 arena | 整个 arena，进程生命周期 | 仅 `dma` |
| `torch.empty(..., pin_memory=True)` | 为异步 H2D/D2H 提供有界中转 buffer | 最多一层或 staging cap，单次 pipeline 生命周期 | `staging_per_layer` |

staging 模式不会对 arena 调用 `aclrtHostRegister`。小型 pinned stage 是有意的
局部优化，不等于注册整个 arena，也不会产生大 arena 在启动阶段的注册成本。

## 11. 性能数据

以下是 Ascend 910B3、BF16 的设备 microbenchmark，用于比较机制，不等同于
完整模型请求延迟。

### 11.1 16 blocks、32 layers、P=1024

| 操作 | 时间 |
|---|---:|
| DMA load，1024 次小 ACL copy | 12.81 ms |
| DMA store，1024 次小 ACL copy | 19.06 ms |
| tiled staged load，包含 CPU-NPU staging | 0.91 ms |
| tiled staged store，包含 CPU-NPU staging | 0.78 ms |
| scatter kernel，双 UB 前 | 0.400 ms |
| scatter kernel，双 UB 后 | 0.263 ms |
| gather kernel，双 UB 前 | 0.403 ms |
| gather kernel，双 UB 后 | 0.264 ms |

### 11.2 小型 pinned layer stage

代表性单层 H2D：

| CPU source | 总时间 |
|---|---:|
| pageable tensor | 约 0.108 ms |
| 显式 bounded pinned stage | 约 0.069 ms |

512 KiB arena 的 `aclrtHostRegister` 实测约 0.41 ms。生产环境的大 arena 必须按
真实容量单独测量，且注册时间应与稳态传输时间分开统计。

## 12. 推荐配置

Ascend serving 推荐：

```bash
LICHT_ROUND_KV_TRANSFER_MODE=staging_per_layer
LICHT_ROUND_KV_PIPELINE=1
```

代码当前配置默认值仍可能是 `dma`；“推荐”是基于本次正确性与性能结果得出的
部署建议，不代表已修改全局默认值。

`dma` 应保留作为实验路径，适用于 block 数极少、单 span 很大的特殊 workload，
或后续能够合并大量连续 source/destination span 的场景。不能因为 DMA 没有 NPU
staging tensor 就默认认为它更快。

## 13. 正确性与测试要求

任何传输修改至少要覆盖：

1. `dim == 1` 与 `dim == 0` 两种 paged KV 布局；
2. 多种 block 数和 layer 数；
3. 对齐与非对齐 `P`；
4. scatter 和 gather 两个方向；
5. 修改 DMA 时运行 direct arena 测试；
6. 启用 layer event 的完整模型 serving 测试；
7. LRU pin、generation validation 与 buffer lifetime。

DMA focused test：

```bash
cd vllm/v1/core/sched/licht_v3/csrc_npu
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=$PWD:$PYTHONPATH \
  python test_direct_arena_npu.py
```

本次 tile/double-buffer 回归已覆盖 `P=128/1024/130/16384`，scatter/gather
均通过精确比较。

## 14. 后续优化与停止条件

1. 首先在真实 serving 中记录每层 H2D、scatter、forward compute 和 wait event
   时间。如果 transfer 已被 forward 覆盖，不再增加 pipeline 复杂度；
2. 如果单层 H2D 暴露在关键路径上，再评估两层 host/NPU ping-pong prefetch；
3. 如果约 0.26 ms 的 fused kernel 仍是主要瓶颈，实现可靠的多 AIV dynamic
   task queue，并重新执行全量精确测试；
4. DMA 只有在 source 和 destination span 同时连续时才能合并。一般的稀疏 paged
   block list 不能无条件合并为一次 DMA；
5. 不以“使用更多 AIV”作为目标，以端到端 request latency 和 pinned memory
   footprint 为最终判据。

