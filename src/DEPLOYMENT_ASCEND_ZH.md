# AgentMem Ascend 单机部署指南

## 1. 文档范围

本文描述 AgentMem 在 Ascend NPU 上的单机 P/D 分离部署方式。主运行时与配套的
vLLM Ascend 插件以单仓库形式交付：

```text
AgentMem/                         主服务、调度、P2P KV、proxy 和实验工具
AgentMem/third_party/vllm-ascend  配套 Ascend 插件源码
```

Vendored `vllm-ascend` 不是仅用于编译的依赖。服务运行期间，vLLM 会通过 plugin
entry point 加载 `vllm_ascend`，因此主运行时与插件必须作为一个版本单元交付、安装、
升级和回滚。

本文对应的生产入口为：

```text
服务端：examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/
        run_disagg_p2p_nccl_xpyd_prod.sh
客户端：agentmem_exp/multiturn_trace_client.py
```

## 2. 已验证的环境基线

当前机器上的已验证组合如下。新机器建议先完全对齐，再进行升级验证：

| 项目 | 已验证值 |
| --- | --- |
| 架构 | Linux aarch64 |
| OS | openEuler 22.03 LTS-SP4 |
| NPU | Ascend 910B3，单卡 64 GiB HBM |
| Python | 3.10.16 |
| CANN | 8.2 RC1 或与现有镜像等价的兼容环境 |
| PyTorch | 2.7.1 |
| torch-npu | 2.7.1.dev20250724 |
| torchvision | 0.22.1 |
| vllm-ascend 包版本 | 0.10.2rc1，本地修改源码 |

注意：AgentMem 继承的通用 vLLM build/CUDA requirements 中包含 `torch==2.8.0`，
但这不是本文 Ascend 部署使用的依赖组合；vendored `vllm-ascend` 声明
`torch>=2.7.1`，当前生产环境实际使用的是上表中的 `torch 2.7.1`。不要直接安装
CUDA/build requirements，也不要让 pip 的 build isolation 或依赖解析升级 torch，
否则会破坏 torch-npu/CANN 的版本配套。

## 3. 发布物与版本冻结

部署包至少需要包含完整的 AgentMem 仓库与模型权重：

```text
AgentMem/
huggingface/models--meta-llama--Llama-3.1-8B-Instruct/
```

其中主仓库内以下内容也是运行必需项，不能只复制 Python package：

```text
trace_data/mixed/                         服务端 trace store 和客户端默认数据
dynamic_chunk/calibrate_brb.py            --prefill-opt 启动校准
dynamic_chunk/brb_cache/                  校准缓存，可在目标机重建
examples/online_serving/.../              launcher 和 proxy
```

不要在部署机上重新 clone 不匹配的上游插件。发布前记录单仓库版本：

```bash
cd /root/work/AgentMem
git rev-parse HEAD
git status --short

```

### 3.1 推荐部署目录结构

为了直接使用 launcher 中的默认绝对路径，建议目标机保持以下布局。标记为“运行生成”
的目录不需要包含在源码发布包中：

```text
/root/work/
|-- AgentMem/                                # 提交仓库根目录
|   |-- README.md
|   |-- demo/
|   |   |-- start_server.sh                  # 稳定服务端入口
|   |   `-- run_client.sh                    # 稳定客户端入口
|   |-- tests/                               # 项目测试
|   |-- docs/                                # 项目文档
|   `-- src/                                 # 完整源码根目录
|       |-- DEPLOYMENT_ASCEND_ZH.md          # 本部署指南
|       |-- pyproject.toml
|       |-- requirements/common.txt
|       |-- vllm/                            # AgentMem 主运行时
|       |   `-- v1/core/sched/licht_v3/      # 调度、分层缓存和自定义扩展
|       |-- examples/online_serving/         # 底层服务实现
|       |-- agentmem_exp/                    # 多轮客户端与分析工具
|       |-- trace_data/                      # 默认轨迹数据
|       |-- dynamic_chunk/                   # Dynamic Chunk 校准工具
|       |-- output/                          # 客户端结果/PID，运行生成
|       `-- third_party/vllm-ascend/         # 配套 Ascend 插件源码
|
`-- huggingface/
    `-- models--meta-llama--Llama-3.1-8B-Instruct/
        |-- config.json
        |-- tokenizer.json
        |-- tokenizer_config.json
        `-- model-*.safetensors               # 模型权重
```

仓库外的环境和运行时数据建议保持如下布局：

```text
/opt/licht/
`-- venv/                                    # 项目独立 Python 3.10 环境

/usr/local/Ascend/
|-- ascend-toolkit/latest/                   # CANN 8.2.RC1
`-- nnal/atb/                                # ATB/NNAL

/dev/shm/
|-- licht_round_kv/                          # 64 GiB round-KV arena，运行生成
`-- licht_ssd_meta/                          # SSD tier 元数据，运行生成

/remote-home/
`-- licht_ssd/
    `-- arena.data                           # 1536 GiB cold-tier 数据，运行生成
```

如果部署根目录不是 `/root/work`，需要至少通过 launcher 参数修改模型和 SSD 路径；
主仓库内部的 trace、predictor、proxy 和输出路径由 launcher 根据自身位置计算，因此应
保持 AgentMem 仓库内部的相对目录结构不变。

## 4. 主机资源要求

生产脚本当前默认使用 4 张 NPU：

```text
prefill: NPU 7
decode:  NPU 4,5,6
```

每个 worker 的 tensor parallel size 为 1。换机器时可以通过 `--prefill-gpus` 和
`--decode-gpus` 改卡号，但同一张卡不能同时分给两个 worker，启动前也应确认卡上没有
其他占用大量 HBM 的进程：

```bash
npu-smi info
```

默认内存和存储配置不是轻量配置：

| 用途 | 默认值 | 部署要求 |
| --- | ---: | --- |
| Round-KV CPU arena | 64 GiB | `/dev/shm/licht_round_kv` 所在 tmpfs 必须有足够空间 |
| SSD cold tier data | 1536 GiB | `--ssd-path` 所在的本地 NVMe/SSD 需有约 1.5 TiB 可用空间 |
| SSD capture stage | 每引擎 1024 MiB | 1P+3D 最多再占约 4 GiB `/dev/shm` |
| 模型 | 当前约 31 GiB | 默认路径见下文 |
| worker HBM 利用率 | prefill/decode 均为 0.90 | 需给 graph capture 和运行时保留余量 |

建议 `/dev/shm` 至少分配 80 GiB；当前生产机分配约 1 TiB。SSD 必须是服务进程可写的
高性能本地盘。不要把 1536 GiB cold tier 放在只剩少量空间的根分区上。检查命令：

```bash
df -h /dev/shm /remote-home
test -w /dev/shm
test -w /remote-home/licht_ssd
```

`arena.data` 和 `_arena.bin` 是大文件，已有文件可能是上一次运行留下的持久状态。
不要在服务运行时删除或清空它们。需要全新实验状态时，应先正常停止整组服务，再按
实验的数据保留策略统一清理 round-KV、SSD data 和 SSD metadata，不能只清理其中一项。

## 5. 端口要求

默认端口均为 TCP，单机防火墙至少要允许本机进程之间访问：

| 用途 | 默认端口 |
| --- | --- |
| 对外 OpenAI API proxy | 10234 |
| worker discovery (ZMQ) | 30001 |
| prefill HTTP | 20003（多 prefill 时每个加 2） |
| decode HTTP | 20005、20007、20009 |
| prefill KV | 21001（每个加 2） |
| decode KV | 22001、22003、22005 |
| LICHT StepEvent | 25001（每个 prefill 加 2） |
| shadow sidecar event | 25002（每个 prefill 加 2） |
| shadow tiering intent | 26001（每个 prefill 加 1） |
| HCCL host socket range | 60010-60110 |
| HCCL NPU socket range | 16667-16767 |

启动前检查冲突：

```bash
ss -lntp | grep -E ':(10234|30001|20003|20005|20007|20009|21001|22001|22003|22005|25001|25002|26001)\b' || true
```

如果 worker 不在 proxy 同一网络命名空间，`--proxy-ip-for-workers` 不能使用默认的
`127.0.0.1`，必须改成所有 worker 都能访问的 proxy 地址。当前 launcher 是单机设计，
不建议在没有额外网络验证的情况下直接扩成多机部署。

## 6. 安装 Ascend 基础环境

先安装与硬件匹配的 Ascend driver、firmware、CANN toolkit/kernels 和 ATB/NNAL。
每次进入运行 shell 后加载环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

安装系统构建工具。openEuler 可使用：

```bash
dnf install -y gcc gcc-c++ cmake ninja-build numactl numactl-devel git curl jq
```

要求 gcc/g++ 支持 C++17，CMake 不低于 3.26。然后创建独立 Python 3.10 环境；不要
与机器上的其他 vLLM 服务共用可变环境：

```bash
python3.10 -m venv /opt/licht/venv
source /opt/licht/venv/bin/activate
python -m pip install --upgrade 'pip<27' 'setuptools>=77,<80' wheel cmake ninja pybind11
```

安装和当前 CANN 镜像匹配的 `torch==2.7.1`、`torch-npu==2.7.1.dev20250724` 和
`torchvision==0.22.1`。torch-npu dev wheel 的获取地址依部署环境而定，不能用普通
PyPI 上不匹配的版本替代。安装后先验证：

```bash
python - <<'PY'
import torch
import torch_npu
print('torch:', torch.__version__)
print('torch_npu:', torch_npu.__version__)
print('NPU available:', torch.npu.is_available())
print('NPU count:', torch.npu.device_count())
PY
```

## 7. 安装主运行时与 Vendored Ascend 插件

以下命令假定完整发布物位于 `/root/work`。先准备 vLLM 的 Python 运行依赖；最稳妥的
方式是以当前已验证的 `pip freeze` 或内部基础镜像为准。没有现成基础镜像时，可从
主仓库的 common requirements 安装纯 Python 依赖，再补充 Ascend plugin、proxy 和
client 所需包：

```bash
cd /root/work/AgentMem/src
python -m pip install -r requirements/common.txt
python -m pip install 'numpy<2.0.0' decorator quart msgpack numba
```

`requirements/common.txt` 已包含 `aiohttp` 和 `pyzmq`。执行后再次确认 torch 仍为
2.7.1、torch-npu 仍为 2.7.1.dev20250724；如果 pip 报告依赖冲突，不要用 `-U` 强行
覆盖，应该回到匹配的基础镜像或 lock 文件解决版本组合。

然后在同一个虚拟环境中执行单仓库安装脚本。脚本会以 editable 模式安装主运行时、
vendored `vllm-ascend`，并编译 AgentMem 的 CPU Arena 原子扩展和 AscendC fused
scatter/gather 扩展。这里明确禁用 build isolation 和依赖重解算，以保留已经对齐的
torch/torch-npu：

```bash
source /opt/licht/venv/bin/activate
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

cd /root/work/AgentMem/src
SOC_VERSION=Ascend910B3 bash tools/install_agentmem_ascend.sh
```

`tools/install_agentmem_ascend.sh` 内部使用 `--no-deps`，前提是基础镜像或
requirements lock 已经安装了 vLLM 的全部运行依赖。不要在一个空 venv 中只执行该脚本。
正式发布建议从已验证环境生成并维护自己的 lock 文件，而不是让部署时临时解析 vLLM
main 分支依赖。

脚本执行完成后，以下编译产物应由目标机生成：

```text
third_party/vllm-ascend/vllm_ascend/vllm_ascend_C*.so
third_party/vllm-ascend/vllm_ascend/libvllm_ascend_kernels.so
vllm/v1/core/sched/licht_v3/csrc_arena/licht_arena_atomic*.so
licht_fused_scatter_npu.cpython-310-aarch64-linux-gnu.so
liblicht_npu_kernels.so
```

## 8. 安装后核验

必须确认实际导入的是单仓库内的本地源码与自定义扩展，而不是 site-packages 中残留的
官方版本：

```bash
cd /root/work/AgentMem/src
python - <<'PY'
import importlib

import torch
import vllm
import vllm_ascend
from vllm_ascend.utils import enable_custom_op

print('vllm:', vllm.__file__)
print('vllm_ascend:', vllm_ascend.__file__)
assert vllm.__file__.startswith('/root/work/AgentMem/src/')
assert vllm_ascend.__file__.startswith(
    '/root/work/AgentMem/src/third_party/vllm-ascend/')

ascend_ext = importlib.import_module('vllm_ascend.vllm_ascend_C')
assert enable_custom_op()
assert hasattr(torch.ops._C_ascend, 'weak_ref_tensor')
arena = importlib.import_module('licht_arena_atomic')
scatter = importlib.import_module('licht_fused_scatter_npu')
print('vllm_ascend_C:', ascend_ext.__file__)
print('arena extension:', arena.__file__)
print('NPU extension:', scatter.__file__)
PY

command -v vllm
vllm --help >/dev/null
```

只要上述路径指向其他 vLLM/vllm-ascend 安装，或缺少 `weak_ref_tensor`、
`licht_arena_atomic`、`licht_fused_scatter_npu`，就不要继续启动服务。

## 9. 启动前配置

launcher 当前固化的主要默认值为：

```text
模型：/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct
prefill NPU：7
decode NPU：4,5,6
SSD：/remote-home/licht_ssd，1536 GiB
trace：/root/work/AgentMem/src/trace_data/mixed
API：http://127.0.0.1:10234/v1
```

确认模型目录至少包含 `config.json`、tokenizer 文件和权重文件：

```bash
test -f /root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct/config.json
ls -lh /root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct | head
```

生产三项功能开关固定为：

```text
--licht-v3
--prefill-opt
--shadow-tiering-experiment
```

其中 `--shadow-tiering-experiment` 依赖 `--licht-v3`，不能单独启动。其余功能沿用脚本
当前默认值，包括 round-KV arena/LRU、SSD tier、`staging_per_layer`、prefill eager、
decode graph 和 NUMA binding。

## 10. 启动服务端

在一个长期保留的 shell、tmux session 或由进程管理器托管的前台终端中运行：

```bash
source /opt/licht/venv/bin/activate
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

cd /root/work/AgentMem
bash demo/start_server.sh \
  --licht-v3 \
  --prefill-opt \
  --shadow-tiering-experiment
```

不要在命令末尾加 `&` 后直接退出 shell。launcher 负责 proxy、shadow sidecar、prefill
和 decode worker 的生命周期，退出时还会执行分阶段信号和监控数据落盘。

换模型、卡号或 SSD 目录时，在三项固定开关之外显式传参，例如：

```bash
bash demo/start_server.sh \
  --licht-v3 \
  --prefill-opt \
  --shadow-tiering-experiment \
  --model-path /data/models/Llama-3.1-8B-Instruct \
  --prefill-gpus 7 \
  --decode-gpus 4,5,6 \
  --ssd-path /data/licht_ssd \
  --ssd-gb 1536
```

第一次启动会编译或加载算子、执行 BRB calibration、创建/注册大容量 arena，并进行
decode graph capture，可能需要数分钟。脚本 readiness 默认最多等待 1200 秒。直到终端
打印 `All services are ready.` 才算启动完成。

## 11. 服务验收

先检查 proxy 和 worker：

```bash
curl --noproxy '*' -fsS http://127.0.0.1:10234/health | tee /dev/stderr | \
  jq -e '.prefill_active >= 1 and .decode_active >= 3'

curl --noproxy '*' -fsS http://127.0.0.1:10234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/root/work/huggingface/models--meta-llama--Llama-3.1-8B-Instruct",
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": 16,
    "stream": false
  }' | jq .
```

`/health` 本身始终返回 JSON；上面的 `jq -e` 才是在验证默认 1P+3D worker 已全部注册。
如果当前 shell 设置了 `HTTP_PROXY`/`HTTPS_PROXY`，本地 curl 必须保留 `--noproxy '*'`，
否则请求可能被转发到本机或外部代理端口，导致误判为 AgentMem proxy 返回 502。

再确认进程实际走 Ascend plugin 和 LICHT NPU 扩展。日志中不应出现插件导入失败，且应
能看到类似 `round-kv NPU ... using licht_fused_scatter_npu` 的加载信息。主要日志位于
启动命令的当前目录：

```text
proxy_prod.log
prefill_prod_1.log
decode_prod_1.log
decode_prod_2.log
decode_prod_3.log
shadow_sidecar_*.log
```

快速检查：

```bash
grep -nE 'Traceback|ERROR|ImportError|FALLBACK|NPU fused scatter' \
  proxy_prod.log prefill_prod_*.log decode_prod_*.log shadow_sidecar_*.log
npu-smi info
```

出现 `FALLBACK: ... fallback=torch` 时服务可能仍能响应，但已没有使用预期的 Ascend
fused 路径，不应视为生产验收通过。

## 12. 启动默认客户端

服务端 ready 后，在另一个已激活同一环境的终端执行：

```bash
source /opt/licht/venv/bin/activate
cd /root/work/AgentMem
bash demo/run_client.sh
```

不传参数时客户端采用以下默认值：

| 参数 | 默认值 |
| --- | --- |
| base URL | `http://localhost:10234/v1` |
| model name | 与服务端默认模型绝对路径相同 |
| trace path | `trace_data/mixed` |
| dispatch mode | Poisson |
| JPS | 5.0 |
| 最大 in-flight request | 128 |
| 最大 active trajectory/session | 256 |
| temperature / top_p | 0.0 / 1.0 |
| trace replay | 开启 |
| trajectory / round 数量 | 全部 |

客户端结果写到：

```text
/root/work/AgentMem/src/output/multiturn_trace_client.json
```

客户端还会写 `output/.multiturn_trace_client.pid`。正常停止 launcher 时，它会识别并先
停止该客户端，以便保存部分结果。因此客户端和 launcher 必须使用同一个默认 PID 文件，
除非两边同时显式改成相同的 `--client-pid-file`/`--pid-file`。

先做小流量 smoke test 时可以临时限制轨迹数；正式运行仍使用上面的无参数命令：

```bash
bash demo/run_client.sh --max-trajectories 2
jq '.run_status, .summary, .timing_enrichment_summary' \
  output/multiturn_trace_client.json
```

## 13. 正常停机

在运行 launcher 的终端按一次 `Ctrl+C`，等待脚本自行完成：

1. 停止 PID 文件中登记的 trace client；
2. 向 proxy、sidecar 和所有 worker process group 发送 SIGINT；
3. 等待 scheduler/monitoring timestamps 落盘；
4. 必要时再升级到 SIGTERM，最后才使用 SIGKILL。

不要一开始就 `kill -9` worker，也不要只杀某个 prefill/decode 进程。正常落盘目录为：

```text
src/examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/agentmem_exp/
```

## 14. 常见问题

### 14.1 导入了错误的 vLLM

症状包括 `--licht-v3` 参数不存在、找不到 P2pConnector、新 scheduler 字段不存在，或
栈路径进入普通 site-packages。重新执行第 8 节核验；确保启动 shell 激活了正确 venv，
且主仓库和 vendored Ascend 插件均来自 `/root/work/AgentMem/src` 的 editable 安装。

### 14.2 vllm-ascend 修改没有生效

检查：

```bash
python -c 'import vllm_ascend; print(vllm_ascend.__file__)'
python -m pip show vllm_ascend
```

必须指向 `/root/work/AgentMem/src/third_party/vllm-ascend`。不要再安装官方 `vllm-ascend` wheel 覆盖它。

### 14.3 NPU fused 扩展回退到 torch

确认 `csrc_npu` 中两个 `.so` 均为当前机器的 aarch64/Python 3.10 产物，并用当前
CANN 环境在 `src/` 目录重新执行 `SOC_VERSION=Ascend910B3 bash tools/install_agentmem_ascend.sh`。
升级 Python、CANN 或更换 SoC 后不能复用旧二进制。

### 14.4 启动时磁盘空间不足

默认 `--ssd-gb 1536` 会创建约 1.5 TiB 的 `arena.data`。给 SSD 挂载点扩容，或者明确
传入与实际容量相符的 `--ssd-path` 和 `--ssd-gb`。容量变更属于实验配置变更，应在
结果中记录，不能把缩容后的结果与默认生产配置直接对比。

### 14.5 `/dev/shm` 不足

容器默认的 64 MiB `/dev/shm` 完全不够。容器启动时需要显式配置足够大的 shm；裸机
则检查 tmpfs mount size。按默认 64 GiB arena 和约 4 GiB capture stages，建议至少
80 GiB，并给其他运行时共享内存留余量。

### 14.6 worker readiness 超时

依次检查 `npu-smi info`、worker 日志、模型路径、端口占用、CANN/ATB 环境变量、SSD
空间和 `/dev/shm`。生产环境建议额外传 `--fail-on-wait-timeout`，避免某个 worker 启动
失败后 launcher 仍保持其余残缺进程运行。

## 15. 生产化建议

当前脚本可以完成单机实验服务的进程编排，但正式迁移到另一台机器前还应完成：

1. 为 AgentMem 单仓库和 Python/CANN 依赖生成不可变 release manifest；
2. 保存 `pip freeze`、driver/firmware/CANN/ATB 版本和自定义扩展校验和；
3. 把模型、SSD、NPU 列表和对外 bind 地址从机器绝对路径中参数化；
4. 用 systemd、容器编排或 tmux 保持 launcher 前台进程，并采集全部 worker 日志；
5. 在目标机先跑 2 条 trajectory smoke test，再运行默认全量客户端；
6. 每次升级 vLLM 基础代码或 vendored vllm-ascend 都重新编译扩展并做端到端
   trace replay 正确性验证，两部分禁止独立滚动升级。
