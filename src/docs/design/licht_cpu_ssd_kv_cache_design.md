# LICHT CPU / SSD KV Cache 设计报告

本文描述当前 LICHT multi-turn round-kv 复用体系中，CPU arena 与 SSD tier 的完整设计方案和数据流。本文只覆盖设计与数据流，不包含实验复盘、问题定位或性能结论。

## 1. 总体目标

LICHT 的目标是在 PD disaggregated multi-turn serving 中复用历史轮次 KV cache。对于同一个 `job_id`，第 N 轮 decode 结束后产生的完整序列 KV，会成为第 N+1 轮 prompt 的历史前缀。系统将这些历史 KV 持久化到 CPU arena，并在 CPU 容量不足时将冷 KV 降级到 SSD。下一轮 prefill 到来时，scheduler 根据 prompt token 与历史 token 的前缀关系判断可复用区间，worker 将可复用 KV 装回 GPU paged KV buffer，只计算新增 prompt/token。

整体分层如下：

```text
HBM / NPU paged KV
        │
        │ D2H store / H2D load
        ▼
CPU arena / shared mmap slot store
        │
        │ eviction-time demote / demand-time promote
        ▼
SSD tier / content-addressed slot store
```

CPU arena 是在线复用的主存储层；SSD tier 是 CPU arena 的冷数据扩展层。prefill 实际执行前只从 CPU arena 向 GPU 装 KV；如果命中的历史段在 SSD 中，系统会先将 SSD 段 promote 回 CPU，再统一走 CPU→GPU 装载路径。

## 2. 核心对象与职责

### 2.1 RoundKVStore

`RoundKVStore` 是 connector 面向 scheduler / worker 的统一 KV 存储接口，负责连接 GPU paged KV、CPU arena 和 SSD tier。

主要职责：

- 维护每个 `job_id` 的历史 token 与已存储 block 边界。
- 在 decode 结束或 phase2 sink 时，将新增完整 KV block 从 GPU 写入 CPU arena。
- 在 prefill admit/load 阶段，将可复用历史 KV 从 CPU arena 装入 GPU paged KV。
- 在 CPU arena 后接 SSD tier，使 CPU eviction 时可以把冷 block 降级到 SSD。
- 在需要复用 SSD 冷段时，先 promote 到 CPU arena，再交给原有 CPU load 逻辑。

### 2.2 LruArenaStore

`LruArenaStore` 是 CPU arena 的核心账本和 slot 管理器。它不直接理解 GPU tensor，只管理 CPU slot、hash、refcount、generation、LRU、pin 与 manifest。

主要职责：

- 分配和回收 CPU arena slot。
- 维护 `job_id -> block range -> slot/gen/hash` 的逻辑映射。
- 通过内容 hash 做 dedup，使相同 token block 可以共享同一个 CPU slot。
- 用 refcount 表示不同 job 或不同 logical mapping 对同一内容 block 的引用。
- 用 pin/gen 保护 load 与 eviction 并发。
- 在 CPU slot 被驱逐前，调用 demote callback 将可降级 KV 写入 SSD tier。
- 对外提供 lookup、resolve、write_inc、load_batch_pin 等 API。

### 2.3 SSDTier

`SSDTier` 是 CPU arena 的下一级冷存储。它复用与 CPU arena 类似的内容寻址账本，但数据落在 SSD 文件 / slot 中。

主要职责：

- 接收 CPU arena eviction 时传来的 victim records。
- 将 CPU slot 中的 KV block 写入 SSD。
- 对 SSD block 建立 `slot/gen/hash/refcnt` 元数据。
- 在 scheduler 发现 CPU 有洞但 SSD 有对应历史段时，返回 SSD segment 描述。
- 在 admit/load 前将 SSD segment promote 回 CPU arena。
- 通过 inflight 标记保护正在被 promote 的 SSD 数据不被 SSD LRU 淘汰。

## 3. CPU Arena 设计

### 3.1 存储粒度

CPU arena 的基本单位是 logical KV block。每个 block 对应模型一个 KV cache block，覆盖固定数量 token，通常等于 vLLM block size。系统只将可安全复用的 block 写入账本：

- 普通历史复用只以完整 block 为稳定边界。
- 对 partial tail，系统会用 sentinel padding 参与 hash，避免与真实完整 token block 发生 hash 等价。
- 账本中的 block index 是 job 内的绝对 block 序号，例如 `[start_block, end_block)`。

### 3.2 Slot 文件与共享内存

CPU arena 使用 mmap 形式暴露一段可跨进程访问的 slot 数据区。slot 数据本身由 `SlotFile` 管理，元数据由 arena header 和 per-slot state 管理。

每个 slot 逻辑上包含：

- KV block 的 CPU 数据区域。
- 当前 `gen`，用于检测 slot 是否被覆盖复用。
- `refcnt`，用于内容 dedup 下的共享生命周期。
- `pin`，用于保护正在 load 的 slot 不被 evict。
- hash / owner / LRU 状态等账本信息。

CPU arena 的数据文件由 prefill 与 decode 进程共享。decode 写入后，prefill 可以在后续请求中直接读取同一 mmap 区域，无需跨进程复制 KV 数据文件。

### 3.3 内容寻址与 dedup

CPU arena 按 block token 内容计算链式 block hash。写入一个 `job_id` 的增量区间时，对每个 block：

1. 根据 token block 计算 hash。
2. 查询 hash table 中是否已有相同内容 block。
3. 如果存在且 gen/hash 校验通过，则复用已有 slot，只增加 refcount，并建立本 job 的 logical mapping。
4. 如果不存在，则分配新 slot，将 KV 数据写入该 slot，并发布 hash/mapping。

dedup 的语义是内容级共享，不只限于同一个请求或同一个 job。相同内容前缀出现在不同 job 中时可以共享物理 slot；相同 job 的后续轮次不会重复改变同一逻辑 block 的 refcount，只有新增 logical mapping 或新 job 引用才产生新的引用关系。

### 3.4 Manifest 与增量写入

每个 job 维护 manifest，记录：

- 已知 token 序列。
- 已存储的 total blocks。
- 各轮增量 block range。
- 必要的 slot index / bump 信息。

写入采用增量模式。第 N 轮已有 `last_stored`，新一轮完成后只写 `[last_stored, end_block)`。这样避免每轮重复写完整历史前缀。

写入数据流：

```text
decode / prefill worker finished KV
        │
        │ gather paged KV blocks from HBM
        ▼
block-major CPU staging
        │
        │ RoundKVStore.write_inc(job, start, end, token_ids, tensors)
        ▼
LruArenaStore.write_inc
        │
        ├─ hash each logical block
        ├─ dedup hit: refcnt++ and publish mapping
        └─ dedup miss: allocate CPU slot, copy data, publish mapping
        ▼
manifest / slot index updated
```

写入发布是两阶段语义：先准备 slot 数据与元数据，再发布 mapping。读取侧只会看到完整发布后的 block，不会看到半写入 block。

### 3.5 Inflight 保护

当某个 job 的请求仍在进行中，系统会给该 job 标记 inflight。inflight 的作用是保护该 job 仍可能被当前请求读取或补写的历史段，避免被后台 eviction 过早回收。

典型场景：

- decode 端请求结束后，KV 正在异步 sink/store。
- phase2 arena sink 中，prefill 已经把当前轮 KV 下沉到 CPU，但 decode 尚未 admit/load 完。
- SSD promote 中，SSD 段正在被搬回 CPU，需要防止源 SSD 槽或目标 CPU 映射被并发破坏。

inflight 是 job 级保护，不替代 slot pin。slot pin 保护的是单次 load 的物理 slot；inflight 保护的是一个 job 的逻辑生命周期。

### 3.6 Pin / Generation 读保护

CPU load 时不直接相信 manifest，而是执行 resolve + pin：

1. 根据 `job_id` 和 token prefix 找到应复用的 logical blocks。
2. 对每个 logical block 解析到 `slot_id + gen`。
3. 对 slot 执行 `try_pin`。
4. pin 成功后，load 使用该 slot 作为源。
5. load 完成后进行 post-load gen 校验。
6. 释放 pin。

不变量：

- 如果 pin 前 slot 已被 evict，gen/hash 校验失败，返回 miss。
- 如果 pin 成功，evict 必须跳过该 slot。
- 因此正常情况下 post-load gen 必须一致。

### 3.7 CPU Lookup 数据流

prefill 侧收到下一轮请求后，scheduler 调用 round-kv lookup：

```text
request(job_id, prompt_token_ids)
        │
        ▼
RoundKVStore.lookup / lookup_resolve
        │
        ├─ read job manifest/token history
        ├─ compute common prefix with prompt
        ├─ align to reusable block boundary
        ├─ resolve CPU slot/gen for each block
        └─ stop at first CPU hole
        ▼
matched_tokens, matched_blocks, CPU source metadata
```

这里的 CPU matched 是纯 CPU 口径。也就是说，只有当前已经在 CPU arena 中并且可 pin/load 的 block 才计入 CPU matched。SSD 命中不会直接计入 CPU matched，而是作为额外 segment 情报返回给后续 promote 流程。

### 3.8 CPU Load 数据流

当 scheduler admit 一个可复用请求后，worker 在 `start_load_kv` 阶段执行 CPU→GPU 装载：

```text
admitted requests with round_load metadata
        │
        ▼
optional SSD promote first
        │
        ▼
CPU arena load_batch_pin
        │
        ├─ resolve each source slot/gen
        ├─ pin source slots
        └─ return flattened slot_ids / dst_block_ids
        │
        ▼
RoundKVStore data reader
        │
        ├─ read CPU arena mmap slots
        ├─ copy/scatter into GPU paged KV blocks
        └─ validate gen after load
        │
        ▼
release slot pins
        │
        ▼
request leaves WAITING_FOR_REMOTE_KVS and can prefill only new tokens
```

对 worker 来说，SSD 是透明的：load 的统一入口始终是 CPU arena。SSD 只在 load 前把缺失段补回 CPU。

### 3.9 CPU Eviction 数据流

CPU arena 容量不足时，`LruArenaStore` 根据 LRU / 水位策略选择 victim slot。eviction 必须满足：

- slot 未被 pin。
- slot 的 refcount 可以减少或归零。
- slot 不属于被保护的 inflight job 的不可淘汰区间。
- 如果配置了 SSD tier，则在释放 CPU slot 前先尝试 demote。

数据流：

```text
CPU arena ensure_free / background evictor
        │
        ▼
select cold victim records
        │
        ├─ pinned: skip
        ├─ protected/inflight: skip
        └─ evictable: prepare victim record
        │
        ▼
if SSD enabled: demote callback
        │
        ├─ demote success: CPU ref/mapping can be released
        └─ demote required but failed: direct mode blocks/retries or fails closed
        │
        ▼
decrement refcnt / remove mapping / free CPU slot
```

CPU 的释放与 SSD demote 解耦于前台 load，但在 direct capture 语义下，被驱逐的有效 KV 应先进入 SSD 或确认已有 SSD dedup 命中，再释放 CPU 物理 slot。

## 4. SSD Tier 设计

### 4.1 SSD 的角色

SSD tier 不是 prefill 的直接 load 源。它是 CPU arena 的冷数据扩展层：

- CPU 中有完整历史前缀：直接 CPU→GPU。
- CPU 中间有洞，但洞对应 block 在 SSD 中：先 SSD→CPU promote，再 CPU→GPU。
- CPU 和 SSD 都没有：该段视为不可复用，需要重新 prefill 计算。

因此 SSD 的设计目标是保存 CPU eviction 后本来会丢弃的历史 KV，并在后续需要时恢复到 CPU arena。

### 4.2 SSD 元数据与数据

SSD tier 维护独立的 SSD store 元数据，逻辑与 CPU arena 类似：

- `job_id + block range` 到 SSD record 的映射。
- 每个 SSD slot 的 `slot_id`。
- 每个 SSD slot 的 generation。
- 每个 block 的 content hash。
- refcount 与 LRU 信息。
- inflight 状态。

SSD 数据文件保存 block-major 的 KV payload。metadata 中保存的 `slot/gen/hash` 是 promote 时校验的依据。

### 4.3 CPU→SSD Demote 写入

当 CPU arena eviction 选中 victim records 时，SSD tier 接收这些 records。每个 record 至少包含：

- job_id。
- logical block index。
- CPU source slot。
- content hash。
- generation / 校验信息。
- 对应 block 的 KV 数据读取位置。

demote 数据流：

```text
CPU arena victim records
        │
        ▼
SSDTier.capture_direct / capture_inc
        │
        ├─ build SSD write records
        ├─ check SSD content-address dedup
        │   ├─ SSD hash hit: refcnt++ / publish mapping, no new data write
        │   └─ SSD hash miss: allocate SSD slot
        │
        ├─ read KV bytes from CPU arena source slot
        ├─ pwrite / O_DIRECT write into SSD slot file
        ├─ publish SSD metadata: slot/gen/hash/mapping
        └─ return success to CPU eviction path
        │
        ▼
CPU arena releases source slot
```

SSD dedup 是内容级 dedup。它可以去重不同请求、不同 job 或相同 job 不同轮次中内容相同的 block；不是单纯按 request id 去重。

### 4.4 SSD Dedup 语义

SSD 写入时按 block hash 判断是否已有相同 KV 内容：

- 如果 SSD 已有相同 hash 且校验通过，则不重复写 payload，只增加引用并建立新的 logical mapping。
- 如果没有相同内容，则写入新 SSD slot。
- 如果 hash 映射存在但 generation 或 slot 状态不匹配，则视为 miss 或失效路径，不使用旧记录。

这使 SSD 写入量小于 CPU eviction 逻辑量是正常现象，因为大量被 CPU 驱逐的 block 可能已经在 SSD 中存在。

### 4.5 SSD Inflight 保护

SSD promote 需要防止读取过程中 SSD slot 被 SSD LRU 淘汰。系统采用 job 级 inflight 标记：

```text
scheduler finds SSD segment
        │
        ▼
ssd_probe_fresh(..., mark_inflight=True)
        │
        ├─ resolve SSD slot/gen/hash
        ├─ mark SSD job inflight
        └─ return segment records
```

inflight 标记表示该 job 的 SSD 段正在被使用或即将被 promote。promote 完成、请求结束或兜底 cleanup 时清除 inflight。

### 4.6 SSD Probe 数据流

当 CPU lookup 发现历史前缀存在 CPU hole 时，系统会用 SSD probe 检查这些洞是否存在于 SSD。

```text
CPU lookup result: matched CPU prefix + first hole
        │
        ▼
compute SSD tail hashes for requested history segment
        │
        ▼
ssd_probe_fresh(job_id, start_block, hashes)
        │
        ├─ resolve SSD records by job/block/hash
        ├─ verify slot/gen/hash
        ├─ optionally mark SSD inflight
        └─ return SSD segment: start, slots, gens, hashes
```

SSD probe 的结果只在当前调度步使用。CPU/SSD 的 slot/gen/LRU 状态会变化，因此不跨步长期缓存 SSD 物理位置。

### 4.7 SSD→CPU Promote 数据流

worker 在真正 load KV 前处理 metadata 中的 SSD segment。如果某个 request 有 SSD 段，则先 promote：

```text
round_load contains ssd_start + ssd_slots/gens/hashes
        │
        ▼
RoundKVStore._promote_ssd_segments
        │
        ▼
SSDTier.promote_from_ssd(job_id, start, records)
        │
        ├─ validate SSD record slot/gen/hash
        ├─ prepare CPU write_inc records
        ├─ CPU arena write_inc
        │   ├─ CPU dedup hit: no SSD read for that block
        │   └─ CPU miss: data_writer performs pread from SSD into CPU slot
        ├─ publish CPU mapping
        ├─ re-resolve CPU slot/gen for promoted range
        └─ return CPU source metadata
        │
        ▼
clear SSD metadata from round_load
        │
        ▼
normal CPU arena load path
```

promote 之后，下游 H2D / scatter 不感知 SSD。它只看到 CPU arena 中已经补齐的 source slots。

### 4.8 Promote 失败语义

SSD promote 是 fail-closed：

- 如果 SSD slot/gen/hash 校验失败，说明 SSD record 已陈旧或被淘汰，不读取。
- 如果 CPU arena 无法为 promote 分配空间，则等待或失败。
- 如果 promote 失败，该 request 的 SSD 段不会被当作有效复用源。
- 下游会退回已有 CPU prefix 或重新计算缺失段，不能使用不确定的 SSD 数据。

这样保证不会因为 SSD 元数据陈旧而把错误 KV 装入 GPU。

### 4.9 SSD LRU 与容量管理

SSD tier 自身也有容量上限和 LRU：

- SSD slot 可以被冷数据替换。
- 被 inflight 保护的 job 或 record 不应被淘汰。
- refcount 为 0 或无有效 mapping 的 slot 可以回收。
- SSD 空间不足时，按 SSD LRU 选择 victim。
- SSD 被淘汰后，后续 probe 会出现 miss，该段不再可复用。

当 SSD 足够大时，设计上所有 CPU eviction 后且成功 demote 的历史 KV 都应留在 SSD；只有未成功 demote、被显式删除、job 完成清理、SSD LRU 淘汰或元数据校验失败时才不可复用。

## 5. Phase2 Arena Sink 数据流

Phase2 是 decode admission gate 场景下的 CPU arena handoff。它用于避免 prefill 侧 GPU block 长时间占用：prefill 将刚算出的 KV 下沉到 CPU arena，decode 后续从 CPU arena 拉取。

数据流：

```text
decode scheduler decides request should route through arena
        │
        ▼
decode connector sends ARENA_SINK RPC to prefill
        │
        ▼
prefill _handle_arena_sink_rpc
        │
        ├─ locate request GPU block ids
        ├─ mark arena sink pending
        ├─ keep source request protected while sinking
        └─ enqueue/store KV into CPU arena
        │
        ▼
RoundKVStore store done hook
        │
        ├─ mark arena sink done
        ├─ notify decode side fast release / completion
        └─ source GPU blocks can be released
        │
        ▼
decode scheduler sees arena data ready
        │
        ▼
decode worker loads CPU arena KV into its GPU paged KV
```

Phase2 数据在语义上应保持 CPU pinned/available 直到 decode admit 拉走。它不是 SSD baseline 的主要 promote 路径；如果 Phase2 的 CPU prefix 尚未完整，decode 应等待 CPU sink 完成，而不是把这段解释为 SSD 冷数据。

## 6. Prefill 历史复用完整数据流

下面是一次多轮请求从历史 KV 复用到 prefill 的完整路径：

```text
new prefill request(job_id, prompt)
        │
        ▼
scheduler get_num_new_matched_tokens
        │
        ├─ local GPU prefix cache lookup
        ├─ round-kv CPU lookup
        └─ optional SSD fresh probe for CPU holes
        │
        ▼
metadata.round_load
        │
        ├─ CPU source slot/gen for CPU prefix
        └─ optional SSD segment records
        │
        ▼
worker start_load_kv
        │
        ├─ promote SSD segment to CPU if present
        ├─ CPU arena load_batch into GPU paged KV
        └─ report load completion
        │
        ▼
scheduler admits request with historical KV already installed
        │
        ▼
prefill computes only non-reused suffix
```

## 7. Decode Store 完整数据流

decode 端完成请求后，把新产生的 KV 写回 CPU/SSD 体系：

```text
decode request finished
        │
        ▼
connector save_kv_layer / finished callback
        │
        ▼
RoundKVStore.enqueue store task
        │
        ├─ capture block ids and token_ids snapshot
        ├─ record event for GPU stream ordering
        └─ background writer picks task
        │
        ▼
background writer
        │
        ├─ wait source GPU KV ready
        ├─ gather paged KV blocks to CPU staging
        ├─ write_inc into CPU arena
        ├─ update manifest / last_stored
        └─ mark request store done
        │
        ▼
decode GPU blocks can be released
        │
        ▼
later CPU eviction may demote cold blocks to SSD
```

CPU write 是复用体系的第一落点；SSD 不是 decode store 的直接必要路径，而是在 CPU arena 容量压力下由 eviction/demote 触发。

## 8. 数据一致性规则

### 8.1 Block 边界规则

- 历史复用按 block 对齐。
- 普通完整历史只复用完整 block。
- partial block 只有通过 padding/hash 和有效 token 边界处理后才能进入账本。
- load 时目标 block 数可能小于完整历史 source block 数，此时合法 source 是完整 source 的连续前缀。

### 8.2 Slot/Gen 规则

- slot id 只表示物理位置。
- gen 表示该物理位置当前内容版本。
- 任何跨步骤保存的 slot id 都必须带 gen 校验。
- gen 不匹配时不能读取该 slot。

### 8.3 Hash 规则

- hash 是内容身份。
- CPU 和 SSD dedup 都基于 hash。
- hash 命中仍需结合 slot/gen/refcnt 状态校验。
- partial tail 使用 sentinel padding 避免 hash alias。

### 8.4 Refcount 规则

- refcount 代表有多少 logical mapping 引用该内容 block。
- 不同 job 共享相同内容 block 时，refcount 增加。
- 同一 job 的同一 logical block 不应重复增加 refcount。
- logical mapping 删除或 job 清理时，refcount 减少。
- refcount 归零后 slot 可以释放或复用。

### 8.5 Pin 规则

- load 前必须 pin。
- pin 成功的 slot 不可被 eviction。
- load 后必须 release pin。
- post-load gen mismatch 是严重一致性异常，正常设计下不应发生。

### 8.6 Inflight 规则

- inflight 用于保护 job 级生命周期。
- CPU inflight 保护正在写入、等待 admit 或 phase2 sink 的 job。
- SSD inflight 保护正在 probe/promote 的 SSD job segment。
- inflight 不是永久引用，请求完成、失败或超时后必须清理。

## 9. CPU 与 SSD 的边界

CPU arena 与 SSD tier 的边界可以概括为：

```text
CPU arena:
  - 在线复用主路径
  - scheduler matched 的直接来源
  - worker load 的唯一直接来源
  - 支持 pin/gen 的强一致读
  - 支持内容 dedup 与 LRU eviction

SSD tier:
  - CPU eviction 后的冷数据保存层
  - 不直接向 GPU load
  - 只通过 promote 回 CPU 参与复用
  - 支持内容 dedup、slot/gen/hash 校验与 LRU
  - 容量不足时可淘汰最冷历史 KV
```

因此，prefill 的可执行路径始终是：

```text
GPU compute suffix
  ↑
GPU paged KV
  ↑
CPU arena load
  ↑
optional SSD promote
  ↑
SSD cold store
```

## 10. 端到端状态流

一个 job 的 KV 生命周期如下：

```text
Round N decode produces KV
        │
        ▼
write incremental KV into CPU arena
        │
        ▼
CPU arena stores hot history
        │
        ├─ next round arrives soon:
        │       CPU lookup hit → CPU load → prefill reuse
        │
        └─ CPU capacity pressure:
                CPU LRU selects cold blocks
                │
                ▼
                demote cold blocks to SSD
                │
                ▼
                free CPU slots
                │
                ▼
                later round arrives:
                    CPU lookup finds prefix hole
                    │
                    ▼
                    SSD probe finds cold segment
                    │
                    ▼
                    promote SSD segment back to CPU
                    │
                    ▼
                    CPU load into GPU
                    │
                    ▼
                    prefill reuses historical KV
```

## 11. 设计开关语义

当前设计中常见开关的语义如下：

- `LICHT_ROUND_KV`：启用 round-kv CPU/SSD 历史复用。
- `LICHT_ROUND_KV_ASYNC`：控制 round-kv load 是否异步；baseline 可用同步路径确保完整前缀先搬入再计算。
- `LICHT_ROUND_KV_WRITERS`：CPU store 后台 writer 数量。
- `LICHT_ROUND_KV_HIGH_WATER`：store 队列高水位。
- `LICHT_ROUND_KV_RAW`：使用 raw contiguous 存储路径。
- `LICHT_ROUND_KV_BATCHED`：CPU→GPU load 时采用 batched scatter。
- `LICHT_SSD_WRITERS`：SSD 后台/并发写入能力相关配置。
- `LICHT_SSD_CAPTURE_MODE`：CPU eviction 时 SSD capture 模式；direct 模式要求 eviction 前完成 SSD capture。
- `LICHT_SSD_PROMOTE_MAX_MB`：SSD promote 单次上限；为 0 表示不限制单次 promote 大小。
- `LICHT_P2P_DIAGNOSTICS` / `LICHT_PROBE`：诊断日志与探针，不改变主数据语义。

## 12. 数据流总图

```text
                    ┌──────────────────────────────┐
                    │        Scheduler              │
                    │  prefix / round-kv lookup     │
                    └──────────────┬───────────────┘
                                   │
                     matched CPU + optional SSD seg
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────┐
│                         Worker / Connector                     │
│                                                                │
│  start_load_kv                                                 │
│      │                                                         │
│      ├─ if SSD seg exists                                      │
│      │      SSDTier.promote_from_ssd                           │
│      │          SSD slot/gen/hash validate                     │
│      │          SSD pread → CPU arena write_inc                │
│      │                                                         │
│      └─ CPU arena load_batch_pin                               │
│             CPU mmap slot → GPU paged KV                       │
│                                                                │
└───────────────────────────┬────────────────────────────────────┘
                            │
                            ▼
                  Prefill / Decode forward
                            │
                            ▼
                Finished KV / Phase2 sink KV
                            │
                            ▼
┌────────────────────────────────────────────────────────────────┐
│                         RoundKVStore                           │
│                                                                │
│  gather HBM paged KV                                           │
│      │                                                         │
│      ▼                                                         │
│  LruArenaStore.write_inc                                       │
│      │                                                         │
│      ├─ CPU dedup hit: publish mapping/refcnt                  │
│      └─ CPU miss: allocate slot + copy KV + publish            │
│                                                                │
│  CPU pressure                                                  │
│      │                                                         │
│      ▼                                                         │
│  LruArenaStore eviction                                        │
│      │                                                         │
│      ▼                                                         │
│  SSDTier.capture/demote                                        │
│      │                                                         │
│      ├─ SSD dedup hit: publish mapping/refcnt                  │
│      └─ SSD miss: pwrite/O_DIRECT payload + publish            │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

