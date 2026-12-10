# Ascend Chunked Prefill 性能优化方案

## 1. 背景与目标

本文记录在 Ascend 910B3 上对以下工作负载进行的完整优化：

```text
prefix KV cache reuse + dynamic chunked prefill
```

目标不是增大或固定 chunk size，而是在保留动态 chunk 调度语义的前提下：

1. 消除 chunked prefill 的超大 dense attention mask；
2. 使用 Ascend 已提供的专用 prefix attention kernel；
3. 支持任意动态 chunk 边界；
4. 让调度器尽量保持 128-token 上下文对齐，从而持续走最快算子；
5. 保留可回退、可标定、可独立复现的路径。

本文中的符号：

- `C`：本 step 新计算的 query/chunk token 数；
- `D`：本 step 开始前已经存在于 KV cache 的 context token 数；
- `D + C`：本 step attention 的总 KV 长度。

两条实现路径计算相同的数学结果：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(head_size) + causal_mask) V
```

旧 prefix 的 K/V 不会被重新计算，但每个新 query 仍需读取并关注旧 K/V，因此理论计算量仍约为：

```text
O(C * D + C * C)
```

本次优化降低的是 mask、分页寻址、标量控制、无效 tile 和内存搬运开销，而不是改变 attention 语义。

## 2. Prefix-v2 是否为 Ascend 原生算子

是。`_npu_flash_attention_prefix_v2` 由当前环境的 `torch_npu.atb` 注册，实现在 Ascend ATB op plugin 中，不是本项目新编写的 kernel：

```text
torch_npu.atb._npu_flash_attention_prefix_v2
libop_plugin_atb.so
```

安装环境中的 API 文档将其描述为 `PREFIX_ENCODER` 类型的 FlashAttention，支持 paged KV cache 和压缩 mask，并规定：

```text
KV block_size = 128
PrefixCacheLen % 128 = 0
MASK_TYPE_NORM_COMPRESS mask shape = [128, 128]
head_size <= 128
```

本次工作没有修改该 kernel，而是完成 vLLM-Ascend 到该 kernel 的数据布局和调度适配。

## 3. 为什么原版没有直接使用 Prefix-v2

仓库历史中没有直接解释该设计选择，因此不能断言上游开发者的主观原因。根据当前代码和接口约束，可以确认以下工程障碍。

### 3.1 版本和集成时序

当前 vLLM-Ascend attention 路径使用的是：

```python
torch_npu._npu_paged_attention_splitfuse(...)
```

而当前安装环境另外提供了较新的 ATB prefix-v2 API。已有 vLLM-Ascend 路径没有对该 API 做 block table、mask 和 fallback 集成。

### 3.2 KV block 布局不兼容

开启 prefix caching 时，vLLM 使用 128-token 物理页；但原 Ascend attention backend 将每个物理页展开成两个 64-token kernel block：

```text
physical page 1 -> logical block 2, 3
physical page 2 -> logical block 4, 5
```

splitfuse 消费 64-token 逻辑 block table，而 prefix-v2 要求 128-token 物理页和物理 block ID。直接把 backend block size 从 64 改成 128 会让 scheduler block table、slot mapping 和 kernel cache view 的语义不一致。实验中这种直接替换虽然没有立即报错，但生成 token 错误。

### 3.3 动态 chunk 的 D 不一定始终对齐

prefix-v2 要求：

```text
D % 128 == 0
```

正常的本地 prefix-cache 部分命中只返回完整 block，因此首个 `D` 在 Ascend 上通常对齐 128；但后续：

```text
D_next = D + C
```

若动态算法产生任意 `C`，第二步开始就可能不再对齐。此外，external KV/full-hit 保留最后一个 token 的特殊分支也可能产生非对齐的首个 `D`。

因此 prefix-v2 不能在没有 fallback 和调度适配的情况下直接替代通用 splitfuse。

### 3.4 Splitfuse 更通用

原 splitfuse 接受完整 dense mask，天然支持任意 `C`、`D` 和复杂 batch。它的通用性更强，但代价是更高的 mask、寻址和 kernel 控制开销。

### 3.5 上游默认规避该性能问题

当前 vLLM-Ascend 对非 MLA 模型默认禁用 chunked prefill，并明确记录原因是相关算子性能较差。也就是说，原实现优先保留兼容路径，并通过默认禁用规避性能风险，而不是完整优化该场景。

## 4. 原版 Chunked Prefill 路径

原始数据流如下：

```text
Scheduler
  -> query_lens = C
  -> seq_lens = D + C
  -> positions / logical block table

AttentionMaskBuilder
  -> CPU triangular cache [max_model_len, max_model_len]
  -> index_select C rows -> [C, max_model_len]
  -> slice -> [C, D+C]
  -> copy dense mask to NPU

Model layer
  -> Q/K/V projection + RoPE
  -> _npu_reshape_and_cache (64-token logical blocks)
  -> _npu_paged_attention_splitfuse
  -> PagedAttentionMaskNdKernel
```

## 5. 原版存在的问题

### 5.1 CPU 侧构造超大临时 mask

旧实现虽然最终只需要 `[C, D+C]`，但会先从最大长度 mask cache 中选择出 `[C, max_model_len]`：

```text
cache[position, :] -> [C, max_model_len]
slice               -> [C, D+C]
```

长上下文下该临时张量接近 GB 级，并带来 CPU 分配、填充、切片和 H2D 拷贝开销。

### 5.2 每层读取 dense mask

例如 FP16 下：

```text
C=1024, D=16384:
mask = 1024 * 17408 * 2 bytes = 35.7 MB/layer

C=4096, D=49152:
mask = 4096 * 53248 * 2 bytes = 436 MB/layer
```

Llama-3.1-8B 有 32 层，第二种形状仅 mask 理论读取量就接近 14 GB。

### 5.3 Splitfuse kernel 的有效矩阵计算比例低

`PagedAttentionMaskNdKernel` profiling 指标：

```text
Cube occupancy:   about 98%
actual MAC ratio: about 21.4%
Scalar ratio:     about 69%
Vector ratio:     about 85%
MTE2 ratio:       about 31%-33%
```

核心虽被调度，但大量周期消耗在 mask、Softmax、分页地址计算和 KV 搬运，而不是有效 QK/PV 矩阵乘。

### 5.4 成本曲线被算子开销污染

原路径中，只要 `D > 0` 就进入带 paged KV 和 dense mask 的 splitfuse 算子。NPU 上该路径的每 token 成本明显高于 no-cache FlashAttention，导致 BRB 标定中的小信号被固定开销淹没。该现象是算子路径和成本模型共同造成的，不是单纯的最小二乘实现错误。

## 6. 完整优化方案

### 6.1 阶段一：Direct Active-Shape Mask

首先保留 splitfuse kernel，只修复 mask 构造：

```python
columns = torch.arange(D + C)
mask_flag = columns[None, :] > positions[:, None]
```

直接生成最终 `[C, D+C]`，不再创建 `[C, max_model_len]` 临时张量。

该路径仍作为旧 splitfuse 的回退和性能对照。

### 6.2 阶段二：恢复 128-token 物理 KV 视图

不修改 scheduler 的 128-token 物理页，也不修改已有 64-token cache 写入。调用 prefix 算子前，只重新解释连续存储：

```python
key_cache_128 = key_cache_64.view(
    -1, 128, num_kv_heads, head_size)
value_cache_128 = value_cache_64.view(
    -1, 128, num_kv_heads, head_size)

physical_block_table = logical_block_table[:, ::2] // 2
```

这是 view 和 block table 映射，不复制完整 KV cache。

物理 block table 在共享 attention metadata 中每 step 计算一次，避免 32 层重复执行 FloorDiv。

### 6.3 阶段三：128 对齐时使用 Prefix-v2

当所有请求满足：

```text
D % 128 == 0
```

调用：

```python
torch_npu.atb._npu_flash_attention_prefix_v2(...)
```

该算子知道 `D = context_len - query_len`，可将 attention 逻辑上分为：

```text
Q x K_prefix: [C, D], prefix 全可见，无需逐元素 causal mask
Q x K_chunk:  [C, C], 使用固定压缩 causal mask
```

mask 从 `[C, D+C]` 降为固定 `[128, 128]`。

### 6.4 阶段四：非对齐时使用 FIA Paged Prompt

对于任意动态边界，使用 Ascend 通用融合推理 attention：

```python
torch_npu.npu_fused_infer_attention_score(
    sparse_mode=3,
    block_size=128,
    actual_seq_lengths=query_lens,
    actual_seq_lengths_kv=context_lens,
    atten_mask=compressed_2048_bool_mask,
)
```

FIA 仍按 128-token 物理页读取 KV，但通过 `actual_seq_lengths_kv` 知道最后一页的真实有效长度，所以不要求 `D` 对齐。

固定 `[2048, 2048]` bool causal mask 在进程内按 device 缓存，不再构造 `[C, D+C]`。

对于 variable-length batch，vLLM 的 packed Q 被临时右 padding 成 `[B, max_C, N, H]`，FIA 完成后再 pack 回原顺序。

### 6.5 阶段五：让动态 Chunk 主动保持 128 对齐

为了让后续 step 尽量持续走更快的 prefix-v2，调度器加入：

```text
LICHT_DYN_CHUNK_ALIGN=128
```

非最后一步不只要求 `C % 128 == 0`，而是要求：

```text
(D + C) % 128 == 0
```

处理顺序：

1. 动态算法计算原始 chunk；
2. 应用 `Kmax=16` 的 chunk 下界；
3. 向上调整到使 `D+C` 对齐的最小值；
4. 若已进入最后一步，直接执行全部 remaining；
5. 若被全局 token budget 截断，向下调整到 budget 内最大的合法边界；不足一个合法片段则本 step 不调度该请求。

选择向上对齐而不是简单向下取整，是为了不破坏 `Kmax=16`。例如：

```text
C0=10000, Kmax=16
chunk lower bound=625

floor to 512 -> 20 chunks, violates Kmax
ceil to 640  -> 16 chunks, preserves Kmax
```

最后一步的 `C` 可以不是 128 的倍数，因为 prefix-v2 只要求本 step 开始时的 `D` 对齐；请求结束后不再有下一步。

### 6.6 阶段六：标定和启动配置一致

启动脚本默认设置：

```text
VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK=1
VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
LICHT_DYN_CHUNK_ALIGN=128
```

`chunk_attention_mode` 被加入 BRB calibration fingerprint，防止新算子错误复用旧 splitfuse 的标定缓存。

## 7. 最终算子选择

```text
PrefillNoCache
  -> original no-cache FlashAttention

ChunkedPrefill and D % 128 == 0
  -> _npu_flash_attention_prefix_v2

ChunkedPrefill and D % 128 != 0
  -> npu_fused_infer_attention_score (paged prompt)

Explicit rollback
  -> _npu_paged_attention_splitfuse
```

## 8. 性能结果

### 8.1 Direct mask 收益

| C | D | 原始路径 | Direct mask | 提升 |
|---:|---:|---:|---:|---:|
| 1024 | 16384 | about 1400 ms | 288-341 ms | 4.1-4.9x |
| 4096 | 49152 | about 7510 ms | 2655-2704 ms | about 2.8x |

旧超大 mask 约占原端到端时间的 65%-78%。

### 8.2 Prefix-v2 kernel 收益

| C | D | Splitfuse attention kernel | Prefix-v2 kernel | 提升 |
|---:|---:|---:|---:|---:|
| 1024 | 16384 | 173.8 ms | 84.8 ms | 2.05x |
| 4096 | 49152 | 2107.5 ms | 1090.1 ms | 1.93x |

### 8.3 模型 step 收益

| C | D | Direct splitfuse | Prefix-v2 | 提升 |
|---:|---:|---:|---:|---:|
| 1024 | 16384 | 340.8 ms | 194.0 ms | 1.76x |
| 4096 | 49152 | 2676-2704 ms | 1386-1409 ms | about 1.92x |

从最初 legacy mask + splitfuse 到最终 prefix-v2：

```text
C=1024, D=16384: about 1400 ms -> 194 ms, about 7.2x
C=4096, D=49152: about 7510 ms -> 1386 ms, about 5.4x
```

### 8.4 非对齐 FIA 收益

强制两段动态 chunk：

```text
step 1: C=2049, D=256
step 2: C=2049, D=2305
```

| 项目 | Direct splitfuse | Prefix-v2/FIA 混合路径 | 提升 |
|---|---:|---:|---:|
| 非对齐第二步 | 277.0 ms | 208.7 ms | 1.33x |
| 完整两段请求 | 527.7 ms | 398.9 ms | 1.32x |

### 8.5 128 对齐调度实测

输入：

```text
initial D=256
new tokens=4098
Kmax=16
alignment=128
```

实际 chunk 序列：

```text
D=256   C=1024
D=1280  C=896
D=2176  C=768
D=2944  C=640
D=3584  C=512
D=4096  C=258   # final chunk
```

所有非最后一步结束后的 `D+C` 都对齐 128；共 6 段，小于 Kmax=16。生成 token 与 no-chunk ground truth 一致。

## 9. 正确性验证

完成的验证包括：

1. prefix-v2 单层 FP16 对 FP32 reference；
2. prefix-v2 单层 BF16 对 FP32 reference；
3. FIA 任意 `D=257` 对 FP32 reference；
4. FIA variable-length 多 batch 对 FP32 reference；
5. `C=128,D=256` 端到端与 no-chunk token 对照；
6. `C=1024,D=16384` 端到端 token 对照；
7. `C=4096,D=49152` 长上下文 token 对照；
8. prefix reuse + 两段动态 chunk token 对照；
9. dynamic alignment 真实 NPU chunk 序列和 Kmax 检查。

单层误差量级：

```text
FP16 mean absolute error: about 2e-5
BF16 mean absolute error: about 1.5e-4
```

## 10. 失败尝试及结论

### 10.1 `_npu_flash_attention_qlens`

不能直接替代 partial-prefix splitfuse。相同 prompt 产生不同 token，且 trace 未出现预期 attention execute/kernel。

### 10.2 `npu_self_attention_prefix_encoder`

初次直接传入 64-token cache 布局时 ATB setup 失败。它同样要求 prefix 128 对齐，不能解决任意动态边界。

### 10.3 直接把 backend block size 改成 128

该做法破坏 scheduler 逻辑 block table 与 kernel cache layout 的对应关系，产生错误 token。正确方案是保留已有 64-token kernel view，在算子入口恢复 128-token 物理 view 和物理 block ID。

## 11. 代码位置

### vLLM-Ascend

```text
/root/work/AgentMem/third_party/vllm-ascend/vllm_ascend/attention/attention_v1.py
  - 64 -> 128 KV view
  - physical block table
  - prefix-v2 fast path
  - FIA arbitrary-boundary path

/root/work/AgentMem/third_party/vllm-ascend/vllm_ascend/worker/model_runner_v1.py
  - chunked-prefill compressed mask selection

/root/work/AgentMem/third_party/vllm-ascend/vllm_ascend/attention/attention_mask.py
  - direct active-shape splitfuse mask fallback
```

### AgentMem

```text
/root/work/AgentMem/vllm/v1/core/sched/scheduler.py
  - context-aware 128 alignment
  - Kmax-preserving upward alignment
  - token-budget truncation alignment

/root/work/AgentMem/dynamic_chunk/calibrate_brb.py
  - operator-aware calibration fingerprint

/root/work/AgentMem/dynamic_chunk/profile_npu_prefill.py
  - controlled C/D profiler and no-chunk reference

/root/work/AgentMem/examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/run_disagg_p2p_nccl_xpyd_prod.sh
  - production environment defaults
```

## 12. 配置与回退

启用：

```bash
export VLLM_ASCEND_EXPERIMENTAL_DIRECT_SPLITFUSE_MASK=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_DYN_CHUNK_ALIGN=128
```

回退到原 splitfuse：

```bash
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=splitfuse
```

关闭 dynamic alignment：

```bash
export LICHT_DYN_CHUNK_ALIGN=1
```

## 13. 当前限制与后续工作

1. prefix-v2 受当前 ATB 版本约束：block size 128、prefix 128 对齐、head size 不大于 128；
2. head size 192/MLA/310P 仍保留各自原路径；
3. FIA variable-length batch 需要 padding/pack，batch 内 C 差异很大时存在额外浪费；
4. production mode C + Kmax16 已加入对齐，但仍应在完整线上混合 batch 上观察 token budget 截断频率；
5. 当前容器缺少 pytest 和 ruff，已完成 py_compile、shell syntax、diff check 和真实 NPU 数值/性能验证，但后续应补充正式单元测试；
6. 升级 torch_npu/CANN/ATB 后需重新验证 API 约束、数值和 calibration fingerprint。

## 14. 总结

原问题不是 NPU 无法支持高效 chunked prefill，而是 vLLM-Ascend 原路径没有接入已存在的专用 prefix kernel，并且存在三层接口错配：

```text
dense mask vs compressed mask
64-token logical blocks vs 128-token physical pages
arbitrary dynamic D vs prefix-v2 128 alignment
```

最终方案通过：

```text
direct mask cleanup
+ 64/128 KV layout adaptation
+ prefix-v2 aligned fast path
+ FIA arbitrary-boundary fallback
+ context-aware dynamic chunk alignment
```

在不取消 prefix reuse、不固定 chunk size、保留动态调度的前提下，将主要 chunked-prefill attention kernel 提升约 1.9-2.0x，并将最初长上下文端到端 step 缩短约 5.4-7.2x。
