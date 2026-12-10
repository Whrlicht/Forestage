#!/bin/bash
# 5.2.1 phase 2 (final, user-planned): LAPS at its two Table-S4-certified
# operating points (8192 = mean-opt, 16384 = P99-opt; threshold NOT re-swept
# — adopted from the original paper's appendix sweep), spatial split sweep
# {5120,8192,12288} (work-balance anchored), then the three remaining lines.
# All LAPS runs use deadline-adaptive AWD (PLA-Serve Alg.1, no W parameter).
# Waits for the no-timeline chunk sweep sentinel.  Protocol: 2-worker router,
# loads {5,9,10,15}, synthetic prefix, arrival_seed=0.
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
export LICHT_BENCH_SYNTHETIC_PREFIX=1
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
export LICHT_SCHED_HIT_PRED=1
JPS=5,9,10,15
AWD="LICHT_LAPS_AWD_ADAPTIVE=1"

until grep -q SWEEP_NT_ALL_DONE chunk_sweep_nt_driver.log; do sleep 60; done
echo "PHASE2 start $(date +%H:%M:%S)"

run_one () {
  local gpus=$1 cfg=$2 sch=$3 tag=$4; shift 4
  echo "[p2 ${gpus}] START ${tag} $(date +%H:%M:%S)"
  env "$@" LICHT_OUT_TAG="$tag" timeout -k 30 9000 setsid \
    python3 router_bench.py "$cfg" 5120 "$sch" "$gpus" "$JPS" \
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
  echo "[p2 ${gpus}] DONE  ${tag} rc=${rc} $(date +%H:%M:%S)"
}

# Spatial split threshold swept over the SAME grid as the original paper's
# temporal sweep (Table S4: 256..16384) for methodological consistency; the
# low end quantifies imbalance + idle-takeover compensation.
# ---- batch 1: LAPS temporal (threshold=8192, adopted from Table S4; not
# re-swept) + spatial low half ----
run_one 0,1 laps_nochunk laps lapsT8192  $AWD LICHT_LAPS_THRESHOLD=8192 &
run_one 2,3 laps_nochunk laps lapsSP256  $AWD LICHT_ROUTE_POLICY=split \
  LICHT_ROUTE_SPLIT_THR=256 &
run_one 4,5 laps_nochunk laps lapsSP512  $AWD LICHT_ROUTE_POLICY=split \
  LICHT_ROUTE_SPLIT_THR=512 &
run_one 6,7 laps_nochunk laps lapsSP1024 $AWD LICHT_ROUTE_POLICY=split \
  LICHT_ROUTE_SPLIT_THR=1024 &
wait

# ---- batch 2: spatial high half ----
run_one 0,1 laps_nochunk laps lapsSP2048  $AWD LICHT_ROUTE_POLICY=split \
  LICHT_ROUTE_SPLIT_THR=2048 &
run_one 2,3 laps_nochunk laps lapsSP4096  $AWD LICHT_ROUTE_POLICY=split \
  LICHT_ROUTE_SPLIT_THR=4096 &
run_one 4,5 laps_nochunk laps lapsSP8192  $AWD LICHT_ROUTE_POLICY=split \
  LICHT_ROUTE_SPLIT_THR=8192 &
run_one 6,7 laps_nochunk laps lapsSP16384 $AWD LICHT_ROUTE_POLICY=split \
  LICHT_ROUTE_SPLIT_THR=16384 &
wait

# ---- batch 3: three remaining lines ----
run_one 0,1 nochunk fcfs mainFCFSnochunk &
run_one 2,3 longcap_nochunk longcap_fcfs mainLCnochunk &
run_one 4,5 dynamic_chunk longcap_fcfs mainForeStage LICHT_BENCH_DYN_KMAX=16 &
wait

echo "S521_PHASE2_ALL_DONE $(date +%H:%M:%S)"
