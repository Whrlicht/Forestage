#!/bin/bash
# 5.2.3 clean fixed-chunk arm: chunk policy is the ONLY variable vs
# ForeStage (same longcap_fcfs ordering, same timeline admission, v3).
# Waits for phase2 sentinel.  Loads {5,9,10,15}, 2-worker JSQ, seed 0.
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
JPS=5,9,10,15

until grep -q S521_PHASE2_ALL_DONE s521_phase2_driver.log; do sleep 60; done
echo "S523 start $(date +%H:%M:%S)"

run_one () {
  local gpus=$1 cfg=$2 tag=$3
  echo "[s523 ${gpus}] START ${tag} $(date +%H:%M:%S)"
  env LICHT_OUT_TAG="$tag" timeout -k 30 9000 setsid \
    python3 router_bench.py "$cfg" 5120 longcap_fcfs "$gpus" "$JPS" \
    > "${tag}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    for g in ${gpus//,/ }; do
      pkill -9 -f "vllm_bench.py ${cfg} 5120 longcap_fcfs ${g}\$" 2>/dev/null
      npu-smi info 2>/dev/null | awk -v n="$g" \
        '$2==n && $5 ~ /^[0-9]+$/ {print $5}' | xargs -r kill -9 2>/dev/null
    done
    sleep 10
  fi
  echo "[s523 ${gpus}] DONE  ${tag} rc=${rc} $(date +%H:%M:%S)"
}

run_one 0,1 chunk512  s523f512  &
run_one 2,3 chunk1024 s523f1024 &
run_one 4,5 chunk2048 s523f2048 &
run_one 6,7 chunk4096 s523f4096 &
wait
run_one 0,1 chunk8192 s523f8192 &
wait

echo "S523_ALL_DONE $(date +%H:%M:%S)"
