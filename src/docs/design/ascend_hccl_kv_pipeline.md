# Ascend HCCL KV 迁移流水线

## 1. 文档范围

本文描述 Ascend P/D 分离服务中，从 prefill NPU paged KV cache 到 decode NPU
paged KV cache 的在线迁移路径。这里的传输后端是 HCCL：

```text
P2pConnector / P2pNcclConnector  # 历史接口命名
  -> P2pHcclEngine
  -> libhccl.so
  -> HcclSend / HcclRecv
```

因此，代码目录中的 `p2p_nccl` 不代表 Ascend 运行时使用 CUDA NCCL。

本文只讨论在线 NPU→NPU block migration。跨轮 CPU arena 与 NPU 之间的
round-KV load/store 见
[Ascend CPU-NPU KV Cache 传输设计](ascend_cpu_npu_kv_transfer.md)。

主要实现文件：

```text
vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_hccl_engine.py
vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py
vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_fast_release.py
vllm/v1/core/sched/licht_v3/fused_scatter.py
vllm/v1/core/sched/licht_v3/csrc_npu/
```

## 2. 当前生产默认值

生产启动脚本：

```text
examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/
run_disagg_p2p_nccl_xpyd_prod.sh
```

当前关键默认值：

```bash
LICHT_HCCL_ASYNC_RECV=1
LICHT_HCCL_TRANSFER_BARRIER=0
LICHT_HCCL_PIPELINE=1
LICHT_HCCL_PIPELINE_MB=1024
LICHT_HCCL_PIPELINE_MIN_MB=256
LICHT_HCCL_FUSED_STAGING_MB=1024
LICHT_HCCL_BATCH_MAX_MB=4096
LICHT_HCCL_BARRIER_EMPTY_CACHE=0
```

引擎自身还默认启用：

```text
LICHT_HCCL_FUSED_MIGRATION=1
LICHT_HCCL_EVENT_DRIVEN_CONTROL=1
LICHT_HCCL_INIT_STREAMS=1
LICHT_HCCL_INIT_THREADS=1
```

这些默认值的含义是：迁移异步进入 per-peer recv worker，传输使用 fused
gather/scatter 和大消息双缓冲；prefill 不在每个 forward 前强制等待上一波所有
迁移完成。

## 3. 数据布局与 block 转换

vLLM scheduler 使用逻辑 block，Ascend KV tensor 可能暴露不同的物理 block
布局。迁移前必须通过 `_expand_physical_block_ids()` 完成逻辑到物理转换，不能
直接将 scheduler block ID 作为 fused kernel 的索引。

当前 Llama/FlashAttention 生产布局的全层 staging 形状为：

```text
[physical_blocks, layers, K/V, block_tokens, kv_heads, head_dim]
```

本次 8B 配置对应：

```text
[physical_blocks, 32, 2, 64, 8, 128]
```

一个 physical block 的迁移字节数为：

```text
layers * 2 * block_tokens * kv_heads * head_dim * element_size
```

fused 生产路径当前对上述 shape 做了专门化。接入其他模型、MLA、不同 head
数量或 block layout 时，必须先扩展 layout 推导，不能照搬硬编码字节数。

## 4. 完整生命周期

一次正常的 `BLOCK_MIGRATE` 生命周期为：

```text
prefill scheduler 分配 source blocks
  -> model forward 写入 paged KV
  -> after-forward 发布 bridge metadata
  -> BRIDGE_READY_BATCH 通知 decode
  -> decode control worker 执行 BRIDGE_POP/BLOCK_MIGRATE_BATCH
  -> producer per-peer send queue
  -> fused gather 到 staging
  -> HcclSend
  -> consumer per-peer recv queue
  -> HcclRecv
  -> fused scatter 到最终 decode paged KV
  -> 非完整尾 block 清零
  -> recv completion 发布
  -> RELEASE_BATCH 返回 producer
  -> producer fast-release queue
  -> scheduler 允许释放 source blocks
```

source block 的安全释放点不是 HCCL send 完成，而是 decode 已完成最终 scatter
并返回 RELEASE。若请求改走 Phase2 `ARENA_SINK`，安全释放点则是完整 D2H store
完成并发布 arena 数据之后。

## 5. Stream 与 buffer 所有权

HCCL engine 创建四条独立 NPU stream：

```text
gather_stream
send_stream
recv_stream
scatter_stream
```

迁移不能向模型 default stream 注入后台工作。旧实现中后台 HCCL/gather 与 ATB
attention 共享或干扰当前 stream，会扩大算子状态和同步问题的暴露面。当前路径
明确将传输工作隔离到上述 stream。

每个方向使用两个可复用 staging slot。sender slot 的依赖关系是：

```text
上次 send_done[slot]
  -> gather_stream wait
  -> fused gather
  -> ready event
  -> send_stream wait
  -> HcclSend
  -> 新 send_done[slot]
```

receiver slot 对称：

```text
上次 scatter_done[slot]
  -> recv_stream wait
  -> HcclRecv
  -> ready event
  -> scatter_stream wait
  -> fused scatter
  -> 新 scatter_done[slot]
```

只有 slot 对应的完成 event 满足后，buffer 才能复用。不能依赖 Python tensor
生命周期或 allocator 恰好没有复用。

## 6. 小消息与大消息路径

### 6.1 小于 pipeline threshold

当迁移数据小于 `LICHT_HCCL_PIPELINE_MIN_MB` 时：

```text
一次全层 fused gather
-> 一条 HCCL 消息
-> 一次全层 fused scatter
```

staging tensor 会在不超过 `LICHT_HCCL_FUSED_STAGING_MB` 时缓存复用。

### 6.2 大于 pipeline threshold

当迁移数据不小于 threshold 时，按 `LICHT_HCCL_PIPELINE_MB` 换算为 block
chunk，并使用两个 staging slot：

```text
chunk 0: gather(slot 0) -> send(slot 0)
chunk 1: gather(slot 1) -> send(slot 1)
chunk 2: wait slot 0 -> gather(slot 0) -> send(slot 0)
...
```

recv/scatter 同样双缓冲。生产默认 chunk 为 1024 MiB，threshold 为 256 MiB。

## 7. per-peer 串行队列

同一个两 rank communicator 上的 send/recv 有严格顺序契约。旧的“每请求一个
sender thread”会让多个请求并发操作同一 communicator，并与模型 stream 竞态。

当前实现为每个 remote address 创建：

```text
一个 send queue + 一个 send worker
一个 recv queue + 一个 recv worker
```

队列按控制面顺序串行执行 HCCL 操作，同时允许不同 peer 使用各自 worker。
`queue_wait_ms` 与传输时间分开记录，避免把上游排队误判为 HCCS 带宽下降。

## 8. 事件驱动控制面

### 8.1 Bridge 批量通知

prefill forward 后不再逐请求执行同步 ZMQ request/reply，而是将一波 ready bridge
合并为 `BRIDGE_READY_BATCH`。decode control worker 被事件唤醒后执行 pop 和 recv
setup，不依赖 decode model-step 轮询。

### 8.2 批量迁移

同一 peer 的多个请求可以通过 `BLOCK_MIGRATE_BATCH` 合并 metadata 和 physical
block 列表，再由一个 fused HCCL batch 传输。`LICHT_HCCL_BATCH_MAX_MB` 控制单批
上限，防止无界 staging 和单次超大 rendezvous。

### 8.3 批量 RELEASE

recv completion 进入独立 release queue。release worker 在 2 ms 窗口内按
producer address 合并请求，发送一个 `RELEASE_BATCH`：

```text
recv/scatter done for N requests
  -> one ZMQ RELEASE_BATCH
  -> producer 一次更新 N 个 lifecycle ledger
  -> N 个 request 进入 fast-release queue
```

ZMQ socket 由 release worker 私有，符合 ZMQ thread-affinity。RPC 失败时关闭旧
socket、等待 50 ms 后整批重试，不静默丢 RELEASE。

### 8.4 空 step 等待

decode 没有可执行 forward 时，等待 recv-completion event，最大等待 50 ms，避免
Python busy poll 占满 CPU。completion 到达会立即唤醒 scheduler。

## 9. Tail 清理与完成顺序

最后一个逻辑 block 可能只有部分 token 有效。`_zero_invalid_tail()` 必须在专用
scatter stream 上执行，并在发布 recv completion 前完成。

正确顺序：

```text
HcclRecv
-> fused scatter
-> invalid tail zero
-> scatter stream synchronize/event complete
-> request recv complete
-> RELEASE_BATCH
```

旧路径在 model current stream 上写 tail，再同步 current stream，会把无关 decode
forward 一起阻塞；当前实现已将其移出模型 stream。

## 10. Barrier 策略

`LICHT_HCCL_TRANSFER_BARRIER=1` 会在下一次大 prefill 前等待上一波 outbound
bridge、send 和 RELEASE/source-free 状态排空。它适合保守调试，但会把控制面尾延迟
直接串到 prefill 关键路径。

生产默认是：

```bash
LICHT_HCCL_TRANSFER_BARRIER=0
```

原因是 fused staging 已有界并复用，per-peer queue 保证 communicator 顺序，source
block 生命周期由 RELEASE/ARENA_SINK 独立保护。关闭 barrier 允许模型 forward 与
前一波迁移并行，避免每个 step 等待 bridge/control-plane 尾部。

`LICHT_HCCL_BARRIER_EMPTY_CACHE=0` 同样是默认值。每波清 allocator cache 会让下一次
大 MLP/attention 重新分配，产生数秒级抖动。

## 11. Phase2 ARENA_SINK

当 decode KV 压力达到 Phase2 handoff 条件时，请求不一定继续走 HCCL 到 decode
paged cache，而会发送 batched `ARENA_SINK`：

```text
decode scheduler 选择 Phase2
-> ARENA_SINK_BATCH 到 producer
-> producer 从 bridge_queue 取 source blocks
-> RoundKVStore 执行 paged KV -> CPU arena
-> 完整 D2H 完成并发布 manifest/slot generation
-> done-hook 写 arena_sink_done_ts
-> producer fast-release source blocks
-> decode 后续从 arena load prefix
```

done-hook 返回 `True` 表示它已经消费 completion publication，防止同一个 request
同时经普通 `drain_done()` 和 ARENA_SINK fast-release 发布两次。时间戳必须先写入，
再允许 scheduler 看到 completion，建立明确的 happens-before 关系。

## 12. 超时、取消与 watchdog

三类状态必须分开处理：

- bridge 从未被 pop：可以由 bridge watchdog 超时回收；
- bridge 已 pop、迁移进行中：不能用普通 cancel 释放 source；
- send 已完成、等待 RELEASE：使用独立 pending-release deadline。

producer 是取消操作的最终权威。只有未消费或尚未发布的 bridge 才接受 cancel；
已经 pop 的传输必须完成 scatter/RELEASE 或进入明确失败路径。

## 13. 性能观测与已知瓶颈

microbenchmark 的 raw contiguous HCCL 可达到约 18.5 GiB/s，但完整生命周期还包含
paged gather/scatter、ZMQ 控制面、队列等待和 RELEASE/source free。

历史 standalone 4 GiB 生命周期测试中：

| 模式 | 单请求 | 两请求共 8 GiB |
|---|---:|---:|
| 旧 per-layer 同步 | 7.659 GiB/s | 7.997 GiB/s |
| 双缓冲 pipeline | 9.875 GiB/s | 10.452 GiB/s |

这组数据证明双缓冲可以移除约 30% 生命周期时间，但不能直接当作生产 trace 的
吞吐结论。

生产日志曾出现 16.56 GiB 在约 1.2 s HCCL send/recv 内完成，而 barrier 总时间为
10.14 s。差额主要来自 bridge、排队、RELEASE 和 source-free 生命周期，不是 HCCS
线速。因此必须同时观察：

```text
queue_wait_ms
gather_ms / send_ms
recv_ms / scatter_ms
bridge_clear_ms
outbound_clear_ms
RELEASE_BATCH rpc_ms
```

## 14. 诊断开关

高频日志默认关闭。需要定位时使用：

```bash
LICHT_P2P_DIAGNOSTICS=1
LICHT_HCCL_PROFILE=1
```

关键日志：

```text
HCCL-STREAMS
P2P-STATE / P2P-META
HCCL-FUSED-PROFILE
HCCL-PIPELINE
HCCL BRIDGE_READY_BATCH
HCCL RELEASE_BATCH
HCCL transfer barrier
```

诊断时还应确认 producer 与每个 consumer 都出现：

```text
HCCL comm init success
```

只有 prefill ready 而 decode 未 ready，不构成完整 P/D 验证。

## 15. 正确性测试要求

修改 HCCL pipeline 至少覆盖：

1. 小消息单 staging 与大消息双缓冲；
2. 一个 producer 对多个 decode communicator；
3. 同一 peer 多请求 batch 与 queue 顺序；
4. logical-to-physical block 转换；
5. partial tail 清零；
6. `RELEASE` 与 `RELEASE_BATCH`；
7. RPC 失败重试；
8. cancel 与 bridge-pop 竞态；
9. barrier on/off；
10. Phase2 ARENA_SINK 完成后 source 才释放。

生命周期 benchmark：

```text
benchmarks/kv_transfer/benchmark_hccl_kv_lifecycle.py
```

任何性能结论都必须测到最终 destination、RELEASE 和 producer source-free，不能只
统计 `hcclSend` 返回时间。
