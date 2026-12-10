#!/bin/bash
# Pool v2: remaining 5.2 jobs after the LAPS activation-OOM fix.
# All laps_nochunk jobs get LICHT_BENCH_MAX_BATCHED_TOKENS=49152 — unchunked
# AWD/long batches otherwise pack steps to the 167K budget and blow the
# activation memory (observed: lapsT8192 @jps9, lapsSP256 long card).
# Workers gate on their NPU pair being process-free (so 4,5 waits for the
# in-flight mainLCnochunk to finish).
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1

J4=5,9,10,15
J2=10,15
AWD="LICHT_LAPS_AWD_ADAPTIVE=1 LICHT_BENCH_MAX_BATCHED_TOKENS=49152"

JOBS=(
  "laps_nochunk|laps|lapsT8192|$J4|$AWD LICHT_LAPS_THRESHOLD=8192"
  "laps_nochunk|laps|lapsSP8192|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=8192"
  "laps_nochunk|laps|lapsSP4096|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=4096"
  "laps_nochunk|laps|lapsSP16384|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=16384"
  "laps_nochunk|laps|lapsSP2048|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=2048"
  "laps_nochunk|laps|lapsSP1024|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=1024"
  "laps_nochunk|laps|lapsSP512|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=512"
  "laps_nochunk|laps|lapsSP256|$J4|$AWD LICHT_ROUTE_POLICY=split LICHT_ROUTE_SPLIT_THR=256"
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

echo 0 > .pool2_idx

next_idx () {
  (
    flock 9
    local i
    i=$(cat .pool2_idx)
    echo $((i + 1)) > .pool2_idx
    echo "$i"
  ) 9>>.pool2_lock
}

run_job () {
  local gpus=$1 cfg=$2 sch=$3 tag=$4 jps=$5; shift 5
  echo "[pool2 ${gpus}] START ${tag} $(date +%H:%M:%S)"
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
  echo "[pool2 ${gpus}] DONE  ${tag} rc=${rc} $(date +%H:%M:%S)"
}

pair_free () {
  local g1=${1%%,*} g2=${1##*,}
  local out
  out=$(npu-smi info 2>/dev/null)
  echo "$out" | grep -q "No running processes found in NPU ${g1}" \
    && echo "$out" | grep -q "No running processes found in NPU ${g2}"
}

worker () {
  local pair=$1
  until pair_free "$pair"; do sleep 30; done
  echo "[pool2 ${pair}] WORKER UP $(date +%H:%M:%S)"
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
  echo "[pool2 ${pair}] WORKER DONE $(date +%H:%M:%S)"
}

worker 0,1 &
worker 2,3 &
worker 4,5 &
worker 6,7 &
wait

echo "S52_POOL2_ALL_DONE $(date +%H:%M:%S)"
