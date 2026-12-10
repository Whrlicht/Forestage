# 测试与验证材料

本目录是 AgentMem 的统一测试入口。仓库由 vLLM 扩展而来，因此 `tests/` 中同时保留了上游兼容性测试；与本项目关键功能和性能结论直接相关的入口集中在 `tests/agentmem/`。

实验实现只保留一份：在线实验客户端与分析工具位于 `src/agentmem_exp/`，Prefill-only 实验工具位于 `src/dynamic_chunk/`。`tests/agentmem/` 中的脚本负责检查环境、组织参数并调用这些正式实现，避免复制代码后产生版本偏差。

## 验证入口

| 验证内容 | 入口 | 主要材料 | 环境要求 |
|---|---|---|---|
| 仓库结构、脚本语法与负载数据 | `bash tests/agentmem/check_repository.sh` | 服务端/客户端入口、5120 请求负载 | 无 NPU |
| 调度、预取与分层缓存核心单元测试 | `bash tests/agentmem/run_core_tests.sh` | `tests/v1/core/` 中的项目测试 | Python 测试环境 |
| Prefill-only 调度消融 | `bash tests/agentmem/run_prefill_only.sh all` | `src/dynamic_chunk/vllm_bench.py`、`workloads.json` | 单张 Ascend NPU |
| 整系统及统一 1P3D 实验客户端 | `bash tests/agentmem/run_online_client.sh [参数]` | 固定轨迹客户端 | 已启动 AgentMem 服务 |
| 时间戳汇总与绘图 | `bash tests/agentmem/analyze_results.sh RUN_TAG` | 服务端时间戳、客户端结果及日志 | 已完成并归档的实验 |

完整的服务启动方式、三组实验配置、原始结果归档方法和指标说明见根目录 `README.md` 的“测试方法”与“实验结果”两节。性能实验需要模型权重和匹配的昇腾软硬件环境，不能在普通 CPU 环境中直接复现。

## 材料位置

- 固定轨迹及数据加载：`src/trace_data/`、`src/agentmem_exp/multiturn_trace_client.py`
- Prefill-only 负载：`src/dynamic_chunk/workloads.json`
- 原始时间戳默认位置：`src/examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/agentmem_exp/`
- 归档结果默认位置：`src/output/<RUN_TAG>/`
- 结果整理与绘图：`src/agentmem_exp/analyze.py`、`src/agentmem_exp/visualize_results.py`
- 已核验结果和图表：根目录 `README.md`、`docs/assets/`、`docs/项目说明书.pdf`

大型模型权重、临时运行日志和历史实验中间文件不随仓库提交。每轮在线实验结束后，应先停止服务并等待时间戳完成落盘，再按根 README 的归档步骤保存原始材料。
