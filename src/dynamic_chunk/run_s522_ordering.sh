#!/bin/bash
# 5.2.2 (appendix-bound) ordering-policy ablation: ForeStage machinery
# constant (dynamic_chunk + timeline admission, engine mode v3 via config
# default), ordering scheme swapped.  LongCap point = mainForeStage run
# (phase2), not repeated here.  Loads {10,15} only (1.0x primary, 1.5x
# robustness companion).  Waits for the s523 sentinel.
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
export LICHT_BENCH_DYN_KMAX=16
JPS=10,15

until grep -q S523_ALL_DONE s523_driver.log; do sleep 60; done
echo "S522 start $(date +%H:%M:%S)"

run_one () {
  local gpus=$1 sch=$2 tag=$3
  echo "[s522 ${gpus}] START ${tag} $(date +%H:%M:%S)"
  env LICHT_OUT_TAG="$tag" timeout -k 30 7200 setsid \
    python3 router_bench.py dynamic_chunk 5120 "$sch" "$gpus" "$JPS" \
    > "${tag}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    for g in ${gpus//,/ }; do
      pkill -9 -f "vllm_bench.py dynamic_chunk 5120 ${sch} ${g}\$" 2>/dev/null
      npu-smi info 2>/dev/null | awk -v n="$g" \
        '$2==n && $5 ~ /^[0-9]+$/ {print $5}' | xargs -r kill -9 2>/dev/null
    done
    sleep 10
  fi
  echo "[s522 ${gpus}] DONE  ${tag} rc=${rc} $(date +%H:%M:%S)"
}

run_one 0,1 fcfs            s522fcfs &
run_one 2,3 sjf             s522sjf  &
run_one 4,5 fsp             s522fsp  &
run_one 6,7 wsjf            s522hrrn &
wait
run_one 0,1 sjf_deadline    s522sjfd &
run_one 2,3 sjf_reservation s522sjfr &
wait

echo "S522_ALL_DONE $(date +%H:%M:%S)"
