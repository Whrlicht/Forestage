#!/bin/bash
# Chunk sweep for the two tuned-fixed-chunk baselines (FCFS / SJF), 2-worker
# router, 6 chunk sizes x 6 load points, 4 GPU-pair slots in parallel.
# Each run's LICHT_OUT_TAG is unique (per scheme+chunk) so router run dirs
# and unix sockets never collide.
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
export LICHT_ROUTE_POLICY=jsq
JPS=5,7.5,9,10,15,20

run_chain () {
  local gpus=$1; shift
  for spec in "$@"; do
    local cfg=${spec%%:*}
    local sch=${spec##*:}
    echo "[chain ${gpus}] START ${sch}/${cfg} $(date +%H:%M:%S)"
    LICHT_OUT_TAG="swp_${sch}_${cfg}" python3 router_bench.py \
      "$cfg" 5120 "$sch" "$gpus" "$JPS" \
      > "swp_${sch}_${cfg}.log" 2>&1
    echo "[chain ${gpus}] DONE  ${sch}/${cfg} $(date +%H:%M:%S)"
  done
}

run_chain 0,1 chunk512:fcfs  chunk1024:fcfs chunk2048:fcfs  &
run_chain 2,3 chunk4096:fcfs chunk8192:fcfs chunk16384:fcfs &
run_chain 4,5 chunk512:sjf   chunk1024:sjf  chunk2048:sjf   &
run_chain 6,7 chunk4096:sjf  chunk8192:sjf  chunk16384:sjf  &
wait
echo "SWEEP_ALL_DONE $(date +%H:%M:%S)"
