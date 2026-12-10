# Ascend HCCL + FlashAttention 动态长度故障与修复

## 适用范围

本文记录 Ascend 单机 P/D 分离服务中的 prefill attention 动态长度故障、
定位过程和当前修复。该拓扑的实际数据面与计算栈是：

```text
KV 传输: HCCL (P2pHcclEngine, libhccl.so)
旧 prefill attention: torch_npu._npu_flash_attention
                     -> ATB SelfAttentionOperation
新 prefill attention: torch_npu.npu_fusion_attention
                     -> aclnnFlashAttentionVarLenScore
```

目录和 Connector 类名中的 `p2p_nccl`/`P2pNcclConnector` 是历史和接口命名。
Ascend 运行时实际使用 HCCL，不应将本文故障描述为 CUDA/NCCL 故障。

测试模型为 Llama 3.1 8B，Q/KV heads 为 32/8，head dim 为 128，dtype 为
BF16。生产启动脚本为：

```text
examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/
run_disagg_p2p_nccl_xpyd_prod.sh
```

## 故障现象

完整 P/D 服务中，旧 attention 路径稳定出现以下模式：

```text
进程启动
-> 第一个在线 prefill 长度 N 成功
-> 第一个长度大于 N 的后续 prefill 在第 0 层失败
-> SelfAttentionOperation setup failed
-> EngineCore 退出
```

已复现的长度转换包括：

| 请求序列 | 结果 |
|---|---|
| `1024 -> 1088` | 第二个请求失败 |
| `1024 -> 5000` | 第二个请求失败 |
| `8192 -> 8256` | 第二个请求失败 |
| `5000 -> 5001` | 第二个请求失败 |

单独发送较长请求可以成功。例如冷启动后的第一个 5000-token 请求合法；问题
不是固定的 5K 长度限制，而是在线请求首次建立 attention 状态后向更大 shape
扩展失败。

Python 层检查到的 Q/K/V、序列长度和 block table 均合法。典型失败输入为：

```text
query=(5000, 32, 128)
key=(5000, 8, 128)
value=(5000, 8, 128)
seq_lens=[5000]
```

由于 NPU 算子异步执行，Python traceback 经常落在后续 MLP/GEMM 上；真正的
首个错误仍是 `SelfAttentionOperation setup failed`。

## 定位结论

### 已确认

1. 同一 PD EngineCore 中，在两个 HCCL communicator 建立后、在线请求到达前，
   直接调用 raw `_npu_flash_attention` 执行 `1024 -> 5000` 可以成功。
2. 使用不加载 HCCL、不创建 stream/thread、不注册 KV cache 的
   `DummyConnector`，只保留 `kv_transfer_config` 和全局 V1 connector 状态，完整
   vLLM 模型路径仍会在 `1024 -> 5000` 失败。
3. 强制 Q/K/V/mask/seq/output 使用全新、连续 storage 后仍失败。
4. prefill-only 服务可以执行增长的请求；故障由 PD connector 启用后的完整
   vLLM/custom-op 路径稳定触发。
5. 将 eager prefill 的旧 ATB attention 替换为
   `npu_fusion_attention` 后，增长请求稳定成功。

### 已排除

- KV cache 容量不足；
- MLP 32768-token chunk；生产配置保持 `LICHT_NPU_MLP_CHUNK_TOKENS=0`；
- proxy 转发；
- HCCL gather/send 和上一轮传输未完成；
- reshape-and-cache；
- HCCL communicator 数量、stream 初始化或 communicator 建立时机；
- fork 继承，EngineCore 使用 `spawn`；
- decode ACL graph，prefill eager 下关闭 decode graph 仍可复现旧故障；
- Connector wait/save hook、KV cache 注册和 forward metadata；
- Python tensor view、storage、stride 和 output capacity。

### 根因边界

现有证据将问题收敛到：

```text
KV connector enabled
-> 完整 vLLM/custom-op attention 路径变化
-> ATB _npu_flash_attention 的 SelfAttentionOperation 状态被首次在线 shape 专门化
-> 后续更大 shape 的 OperationSetup 失败
```

这说明 P2P/HCCL 是稳定触发条件，不是发生错误的算子。raw ATB 在相同进程和
communicator 状态下能够动态扩展 shape。尚未取得 ATB 内部缓存 key，因此
“缓存 key 遗漏 seq_len/workspace capacity”是与现象一致的高概率解释，不作为
已经证明的底层实现事实。

## 修复实现

eager prefill no-cache 路径现在支持：

```python
torch_npu.npu_fusion_attention(
    query,
    key,
    value,
    head_num=num_heads,
    input_layout="TND",
    atten_mask=causal_mask,
    scale=scale,
    keep_prob=1.0,
    actual_seq_qlen=cumulative_seq_lens,
    actual_seq_kvlen=cumulative_seq_lens,
    sparse_mode=2,
)
```

实现约束：

- `TND` 支持当前 32/8 GQA；
- `actual_seq_qlen` 和 `actual_seq_kvlen` 必须是每个请求长度的累加和；
- varlen `sparse_mode=2` 必须使用 `[2048, 2048]` 的 bool/uint8 压缩因果 mask；
- fusion 算子返回新 tensor，结果显式复制回 vLLM 调用方持有的预分配 output，
  保持原有 in-place buffer 语义。

对应实现位于：

```text
/root/work/AgentMem/third_party/vllm-ascend/vllm_ascend/attention/attention_v1.py
AscendAttentionBackendImpl._forward_prefill_no_cache
```

生产启动脚本默认启用新路径：

```bash
export LICHT_NPU_PREFILL_FUSION_ATTN="${LICHT_NPU_PREFILL_FUSION_ATTN:-1}"
```

紧急回退到旧 ATB 路径：

```bash
LICHT_NPU_PREFILL_FUSION_ATTN=0 \
  ./run_disagg_p2p_nccl_xpyd_prod.sh ...
```

## 保持不变的 profiling 配置

该修复不依赖启动时执行真实 attention，也不恢复 MLP chunk：

```text
MAX_NUM_BATCHED_TOKENS=167168
LICHT_NPU_MLP_CHUNK_TOKENS=0
profile skip_attn=True
```

启动 profiling 继续使用 167168-token 的多请求 dummy batch 测量 embedding、
QKV/MLP、norm 和 sampler 的激活峰值。FlashAttention 不物化完整的 O(S^2)
score/mask，因此 profiling 跳过 attention 不等价于漏算一块完整 mask 激活。

## 2026-07-22 验证结果

完整 1P2D 拓扑：

```text
prefill: eager, fusion attention 默认开启
decode-1/decode-2: ACL graph 开启
HCCL: 两个 producer/consumer communicator 均建立成功
chunking: --no-chunk
token budget: 167168
MLP chunk: 0
```

使用每次独立生成的随机 token ID，直接请求 prefill `/v1/completions`：

| 轮次 | 1024 | 2048 | 5000 |
|---|---:|---:|---:|
| 1 | HTTP 200, 0.284 s | HTTP 200, 0.208 s | HTTP 200, 0.416 s |
| 2 | HTTP 200, 0.095 s | HTTP 200, 0.164 s | HTTP 200, 0.417 s |

此前还验证了 `1024 -> 5000 -> 5001`，三个请求均返回 HTTP 200。上述运行中均
未出现 `SelfAttentionOperation setup failed`。

## 相关社区问题

- [vllm-ascend #2779](https://github.com/vllm-project/vllm-ascend/issues/2779)：
  同属 `SelfAttentionOperation` 失败家族，但上层触发是 TorchAir/ACL graph
  shape 校验，eager 是其规避方式；与本文 eager prefill 触发器不同。
- [vllm-ascend #2239](https://github.com/vllm-project/vllm-ascend/issues/2239)：
  原始场景为长 prefill attention kernel OOM/失败；讨论中同样报告
  `npu_fusion_attention` 可以规避。它支持替换方案，但不能证明两个场景具有
  完全相同的上层根因。

## 启停排障注意事项

launcher 启动期间发送 `Ctrl+C` 会向各 `setsid` 服务组发送 `SIGINT`。如果三个
服务同时在 model registry inspection 阶段出现：

```text
vllm.model_executor.models.registry died with <Signals.SIGINT: 2>
```

这是 launcher 中断造成的共同退出，不是 attention、HCCL 或 ACL graph 错误。
重新实验前必须确认旧 prefill、两个 decode、proxy 和 EngineCore 进程组全部退出。
