#!/bin/bash
# LAPS re-sweep with laps=FCFS fix (scheduler.py .bak_lapsfcfs).
# T: sweep LICHT_LAPS_THRESHOLD; SP: sweep LICHT_ROUTE_SPLIT_THR. Grid
# {1024,2048,4096,8192,16384}, loads 5,9,10,15. 4 GPU-pairs in parallel.
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
JPS=5,9,10,15
AWD="LICHT_LAPS_AWD_ADAPTIVE=1"
OUTD=results_s521/laps_fcfs_sweep
mkdir -p "$OUTD"

run_one () {
  local gpus=$1 cfg=$2 sch=$3 tag=$4; shift 4
  echo "[${gpus}] START ${tag} $(date +%H:%M:%S)" >> "$OUTD/progress.log"
  env "$@" LICHT_OUT_TAG="$tag" LICHT_BENCH_RESULT_DIR="$OUTD/$tag" \
    timeout -k 30 9000 setsid \
    python3 router_bench.py "$cfg" 5120 "$sch" "$gpus" "$JPS" \
    > "$OUTD/${tag}.log" 2>&1
  local rc=$?
  echo "[${gpus}] DONE  ${tag} rc=${rc} $(date +%H:%M:%S)" >> "$OUTD/progress.log"
}

pair_01 () {
  run_one 0,1 laps_nochunk laps lfT8192  $AWD LICHT_LAPS_THRESHOLD=8192
  run_one 0,1 laps_nochunk laps lfT1024  $AWD LICHT_LAPS_THRESHOLD=1024
  run_one 0,1 laps_nochunk laps lfSP8192 $AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=8192
}
pair_23 () {
  run_one 2,3 laps_nochunk laps lfT2048  $AWD LICHT_LAPS_THRESHOLD=2048
  run_one 2,3 laps_nochunk laps lfSP1024 $AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=1024
  run_one 2,3 laps_nochunk laps lfSP16384 $AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=16384
}
pair_45 () {
  run_one 4,5 laps_nochunk laps lfT4096  $AWD LICHT_LAPS_THRESHOLD=4096
  run_one 4,5 laps_nochunk laps lfSP2048 $AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=2048
}
pair_67 () {
  run_one 6,7 laps_nochunk laps lfT16384 $AWD LICHT_LAPS_THRESHOLD=16384
  run_one 6,7 laps_nochunk laps lfSP4096 $AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=4096
}
pair_01 & pair_23 & pair_45 & pair_67 &
wait
echo "LAPS_FCFS_SWEEP_ALL_DONE $(date +%H:%M:%S)" >> "$OUTD/progress.log"
