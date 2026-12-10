# s53 e2e runbook（2P6D，10rps；由 rerun_plan_s53.md v4 导出）

统一前缀：`cd .../disaggregated_serving_p2p_nccl_xpyd`，所有 run：
**传输模式用默认 staging_per_layer（用户拍板 2026-11-27：dma 奇慢不可用；
11-27 首次 M5 run 的 prefill[0] staging 装载 segfault 按偶发处理——prefill[1] 同路径
数千请求未崩。防护：监控加引擎数看门狗，再次复发则升级为系统性问题另议）。
**必须 `export DECODE_HTTP_PORT_BASE=20021`**（2P 下 prefill[1] HTTP=20005 与 decode 默认 base 冲突，
1P3D 时代遗留 bug，2026-11-26 冒烟实锤：P/D 同端口双注册 + 卡7 aicpu 507018 连锁崩）。
`--prefill-gpus 6,7 --decode-gpus 0,1,2,3,4,5`（SSD 路径用默认 /remote-home/licht_ssd，103 为本地 NVMe 实测 2.8GB/s）
路由：除 M4 外全部 `export DISAGG_PREFILL_ROUTE_POLICY=jsq`（M4 用 split）。
客户端（另一终端，服务 ready 后）：
`cd /root/work/forestage/src && python3 agentmem_exp/multiturn_trace_client.py --jps 10 --dataset-jps "longbench=2,lmsys=2,wildchat=2,mtrag=2,swe=2" --output-dir agentmem_exp/output/<TAG>
#（--dataset-jps 各源之和必须 = --jps，否则客户端启动即拒；降 9 时用 "...=1.8" 五源）`
收尾：客户端完成后 **`kill -INT -<PGID>`（负号=进程组！单发 launcher PID 无效，它在 wait 里收不到）**，
PGID 取法：`ps -eo pid,pgid,args | awk "/bash [r]un_disagg_p2p/ {print \$2; exit}"`。
等 "Launcher cleanup triggered" 后勿再发信号（连按/升级 SIGTERM 会留 monitoring_timestamps.tmp.* 丢尾巴）。
交互终端里直接 Ctrl-C 等效（终端天然发给整组）。

## 主实验
| TAG | server 命令 | 路由 |
|---|---|---|
| M1_fcfs_c1024 | `--licht-v3 --prefill-fcfs --fixed-chunk 1024 --prefetch-timing lookup` + **env `LICHT_V2_PREFILL_SCHED_DISABLE=1 LICHT_V1_CARRIER_DISABLE=1`**（纯原生调度+原生 admission+v3 分层后端；5.2"native"血统） | jsq |
| M2_sjfd_c1024 | `--licht-v3 --prefill-sjfd --fixed-chunk 1024 --prefetch-timing lookup` + **env `LICHT_V2_PREFILL_SCHED_DISABLE=1`**（sjf_deadline 打分载体+原生 admission+v3 分层后端；5.2"v1"血统） | jsq |
| M3_laps_t8192 | `--licht-v3 --laps --prefetch-timing lookup` | jsq |
| M4_laps_sp8192 | `--licht-v3 --laps --prefetch-timing lookup` | **split**（`DISAGG_PREFILL_ROUTE_POLICY=split`，阈值默认 8192） |
| M5_forestage | `--licht-v3 --prefill-opt --prefetch-timing shadow` | jsq |

## 消融（增量归因，均无 prefetch）
| TAG | server 命令 |
|---|---|
| A1_fcfs_nochunk | `--licht-v3 --prefill-fcfs --no-chunk --prefetch-timing off` |
| A2_fs_nochunk | `--licht-v3 --prefill-opt --no-chunk --prefetch-timing off` |
| A3_fs_dynchunk | `--licht-v3 --prefill-opt --prefetch-timing off` |

## 消融（触发，FS 栈不变）
| TAG | server 命令 |
|---|---|
| A4_trig_eager | `--licht-v3 --prefill-opt --prefetch-timing eager` |
| A5_trig_lookup | `--licht-v3 --prefill-opt --prefetch-timing lookup` |
| A6_trig_early_eager | `--licht-v3 --prefill-opt --prefetch-timing early_eager` |

## 自检要点（每 run 发车前/后）
1. server 日志有 `prefill[0]/[1]` 两行且 scheme/chunk 回显与表一致；M1/M2 须见 `fixed-chunk=1024`；
   M1 须见 "scoring carrier DISABLED"+无 backfill 行；M2 须见 "V2 prefill timeline DISABLED"+无 backfill 行；
   **血统关键：--licht（v1 flag）在 e2e 下拿不到 round-kv/arena 分层后端（绑死 v3），
   基线必须 v3 + 两个 DISABLE env 的组合，这是 2026-11-27 定的 e2e 三档对应法**
2. proxy 日志首行 `PREFILL-ROUTE policy=...` 与表一致
3. 结果以客户端 JSON 为主；服务端 monitoring_timestamps 为辅（收尾失败不补跑，缺啥记录啥）
3b. **M5 正式 run 中段检查**（跑到 ~40 分钟时）：grep sidecar jsonl 确认 ssd_promote_intent>0
   （SSD 有驻留内容后 admission-guided 预取应活跃；若仍为 0 → 触发链路有问题，暂停 A4–A6）；
   A6 正式 run 同点检查 intent 的 intent_offset 应恒为 1（naive deadline 分支生效标志）
4. run 间 `ps+awk` 清进程（8 引擎 + proxy + sidecar 全数）、npu-smi 验 8 卡 HBM 归零
5. 盘监控：`df -h /remote-home`；traces 归档 `results_s53/`
