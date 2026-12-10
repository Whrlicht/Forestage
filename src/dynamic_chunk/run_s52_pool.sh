#!/bin/bash
# Unified job-pool runner for the remaining 5.2 experiments.  Four GPU-pair
# workers pull jobs from a shared queue (flock-protected index); pairs 2,3
# and 6,7 start immediately, pairs 0,1 and 4,5 join when their nt-sweep
# chains finish.  Job order = priority (main-figure-critical first).
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1

J4=5,9,10,15
J2=10,15
AWD="LICHT_LAPS_AWD_ADAPTIVE=1"

# cfg|scheme|tag|jps|extra envs (space-separated)
JOBS=(
  "laps_nochunk|laps|lapsT8192|$J4|$AWD LICHT_LAPS_THRESHOLD=8192"
  "dynamic_chunk|longcap_fcfs|mainForeStage|$J4|LICHT_BENCH_DYN_KMAX=16"
  "nochunk|fcfs|mainFCFSnochunk|$J4|"
  "longcap_nochunk|longcap_fcfs|mainLCnochunk|$J4|"
  "laps_nochunk|laps|lapsSP256|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=256"
  "laps_nochunk|laps|lapsSP512|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=512"
  "laps_nochunk|laps|lapsSP1024|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=1024"
  "laps_nochunk|laps|lapsSP2048|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=2048"
  "laps_nochunk|laps|lapsSP4096|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=4096"
  "laps_nochunk|laps|lapsSP8192|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=8192"
  "laps_nochunk|laps|lapsSP16384|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=16384"
  "chunk512|longcap_fcfs|s523f512|$J4|"
  "chunk1024|longcap_fcfs|s523f1024|$J4|"
  "chunk2048|longcap_fcfs|s523f2048|$J4|"
  "chunk4096|longcap_fcfs|s523f4096|$J4|"
  "chunk8192|longcap_fcfs|s523f8192|$J4|"
  "dynamic_chunk|fcfs|s522fcfs|$J2|LICHT_BENCH_DYN_KMAX=16"
  "dynamic_chunk|sjf|s522sjf|$J2|LICHT_BENCH_DYN_KMAX=16"
  "dynamic_chunk|fsp|s522fsp|$J2|LICHT_BENCH_DYN_KMAX=16"
  "dynamic_chunk|wsjf|s522hrrn|$J2|LICHT_BENCH_DYN_KMAX=16"
  "dynamic_chunk|sjf_deadline|s522sjfd|$J2|LICHT_BENCH_DYN_KMAX=16"
  "dynamic_chunk|sjf_reservation|s522sjfr|$J2|LICHT_BENCH_DYN_KMAX=16"
)

echo 0 > .pool_idx

next_idx () {
  (
    flock 9
    local i
    i=$(cat .pool_idx)
    echo $((i + 1)) > .pool_idx
    echo "$i"
  ) 9>>.pool_lock
}

run_job () {
  local gpus=$1 cfg=$2 sch=$3 tag=$4 jps=$5; shift 5
  echo "[pool ${gpus}] START ${tag} $(date +%H:%M:%S)"
  env "$@" LICHT_OUT_TAG="$tag" timeout -k 30 9000 setsid \
    python3 router_bench.py "$cfg" 5120 "$sch" "$gpus" "$jps" \
    > "${tag}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    for g in ${gpus//,/ }; do
      pkill -9 -f "vllm_bench.py ${cfg} 5120 ${sch} ${g}\$" 2>/dev/null
      npu-smi info 2>/dev/null | awk -v n="$g" \
        '$2==n && $5 ~ /^[0-9]+$/ {print $5}' | xargs -r kill -9 2>/dev/null
    done
    sleep 10
  fi
  echo "[pool ${gpus}] DONE  ${tag} rc=${rc} $(date +%H:%M:%S)"
}

worker () {
  local pair=$1 waitpat=$2
  if [ -n "$waitpat" ]; then
    until grep -q "$waitpat" chunk_sweep_nt_driver.log; do sleep 30; done
    sleep 15
  fi
  echo "[pool ${pair}] WORKER UP $(date +%H:%M:%S)"
  while :; do
    local i spec
    i=$(next_idx)
    [ "$i" -ge "${#JOBS[@]}" ] && break
    spec="${JOBS[$i]}"
    local cfg sch tag jps envs
    IFS="|" read -r cfg sch tag jps envs <<< "$spec"
    # shellcheck disable=SC2086
    run_job "$pair" "$cfg" "$sch" "$tag" "$jps" $envs
  done
  echo "[pool ${pair}] WORKER DONE $(date +%H:%M:%S)"
}

worker 2,3 "" &
worker 6,7 "" &
worker 0,1 "DONE  fcfs/chunk2048" &
worker 4,5 "DONE  sjf/chunk2048" &
wait

echo "S52_POOL_ALL_DONE $(date +%H:%M:%S)"
