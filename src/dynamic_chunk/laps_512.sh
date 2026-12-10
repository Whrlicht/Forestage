#!/bin/bash
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
JPS=5,9,10,15
AWD="LICHT_LAPS_AWD_ADAPTIVE=1"
OUTD=results_s521/laps_fcfs_sweep

run_one () {
  local gpus=$1 cfg=$2 sch=$3 tag=$4; shift 4
  echo "[${gpus}] START ${tag} $(date +%H:%M:%S)" >> "$OUTD/progress.log"
  env "$@" LICHT_OUT_TAG="$tag" LICHT_BENCH_RESULT_DIR="$OUTD/$tag" \
    timeout -k 30 9000 setsid \
    python3 router_bench.py "$cfg" 5120 "$sch" "$gpus" "$JPS" \
    > "$OUTD/${tag}.log" 2>&1
  echo "[${gpus}] DONE  ${tag} rc=$? $(date +%H:%M:%S)" >> "$OUTD/progress.log"
}

run_one 4,5 laps_nochunk laps lfT512  $AWD LICHT_LAPS_THRESHOLD=512 &
run_one 6,7 laps_nochunk laps lfSP512 $AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=512 &
wait
echo "LAPS_512_DONE $(date +%H:%M:%S)" >> "$OUTD/progress.log"
