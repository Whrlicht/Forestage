#!/bin/bash
# No-timeline chunk sweep: same grid as run_chunk_sweep.sh but with the
# LICHTV2/V3 timeline admission OFF (engine mode v1 = score-based ordering
# + native vLLM admission).  These are the true tuned-fixed-chunk baselines;
# the earlier swp_* runs (timeline ON) are kept as the
# "fixed chunk + future-feasible admission" ablation.
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
export LICHT_ROUTE_POLICY=jsq
export LICHT_BENCH_ENGINE_MODE=v1
JPS=5,9,10,15

run_chain () {
  local gpus=$1; shift
  for spec in "$@"; do
    local cfg=${spec%%:*}
    local sch=${spec##*:}
    echo "[chain ${gpus}] START ${sch}/${cfg} $(date +%H:%M:%S)"
    # timeout guards against zombie routers when a worker OOM-crashes
    # mid-run (observed with sjf+chunk16384 at overload): kill the whole
    # process group after 2.5h so the chain moves on; completed jps points
    # are already on disk (incremental writes).
    timeout -k 30 9000 setsid env LICHT_OUT_TAG="swpnt_${sch}_${cfg}" \
      python3 router_bench.py "$cfg" 5120 "$sch" "$gpus" "$JPS" \
      > "swpnt_${sch}_${cfg}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      # Targeted cleanup: only THIS chain's workers (by exact cmdline) and
      # whatever still sits on THIS chain's NPUs (per npu-smi) — never
      # touch other chains' processes.
      for g in ${gpus//,/ }; do
        pkill -9 -f "vllm_bench.py ${cfg} 5120 ${sch} ${g}\$" 2>/dev/null
        npu-smi info 2>/dev/null | awk -v n="$g" \
          '$2==n && $5 ~ /^[0-9]+$/ {print $5}' | xargs -r kill -9 2>/dev/null
      done
      sleep 10
    fi
    echo "[chain ${gpus}] DONE  ${sch}/${cfg} rc=${rc} $(date +%H:%M:%S)"
  done
}

# 16384 dropped: effectively nochunk for ~98% of requests (the NoChunk
# baseline covers the chunk->inf limit), and sjf+16384 OOMs at overload.
run_chain 0,1 chunk512:fcfs  chunk1024:fcfs chunk2048:fcfs &
run_chain 2,3 chunk4096:fcfs chunk8192:fcfs &
run_chain 4,5 chunk512:sjf   chunk1024:sjf  chunk2048:sjf  &
run_chain 6,7 chunk4096:sjf  chunk8192:sjf  &
wait
echo "SWEEP_NT_ALL_DONE $(date +%H:%M:%S)"
