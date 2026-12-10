#!/bin/bash
# Resume the timeline-ON chunk sweep after the 15:0x external kill.
# Completed jps points are safe (incremental per-jps writes); each resumed
# run uses tag <orig>r and only the MISSING jps list, so existing result
# files are not overwritten (merge at analysis time).
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
export LICHT_ROUTE_POLICY=jsq

run_one () {
  local gpus=$1 cfg=$2 sch=$3 tag=$4 jps=$5
  echo "[resume ${gpus}] START ${sch}/${cfg} jps=${jps} $(date +%H:%M:%S)"
  LICHT_OUT_TAG="$tag" python3 router_bench.py \
    "$cfg" 5120 "$sch" "$gpus" "$jps" > "${tag}.log" 2>&1
  echo "[resume ${gpus}] DONE  ${sch}/${cfg} $(date +%H:%M:%S)"
}

( run_one 0,1 chunk1024 fcfs swp_fcfs_chunk1024r 15,20
  run_one 0,1 chunk2048 fcfs swp_fcfs_chunk2048 5,7.5,9,10,15,20 ) &
( run_one 2,3 chunk16384 fcfs swp_fcfs_chunk16384 5,7.5,9,10,15,20 ) &
( run_one 4,5 chunk2048 sjf swp_sjf_chunk2048r 7.5,9,10,15,20 ) &
( run_one 6,7 chunk16384 sjf swp_sjf_chunk16384r 7.5,9,10,15,20 ) &
wait
echo "SWEEP_ALL_DONE $(date +%H:%M:%S)"
echo "SWEEP_ALL_DONE resume" >> chunk_sweep_driver.log
