#!/bin/bash
# wait_launch_j15.sh <gpus> <c1> <c2> "<j10namelist space-sep>" "<j15 jobs ...>"
cd /root/work/forestage/src/dynamic_chunk
GPUS=$1; C1=$2; C2=$3; NAMES=$4; shift 4
# 1) wait for this pair's j10 list to all have results
while true; do
  ok=1
  for n in $NAMES; do
    ls results_s521/phase3_ordering/$n/result_*.json >/dev/null 2>&1 || { ok=0; break; }
  done
  [ "$ok" = "1" ] && break
  sleep 30
done
# 2) wait for router gone + cards clear
until ! ps -eo args --no-headers | grep -E "[r]outer_bench.py .* $GPUS " >/dev/null; do sleep 15; done
sleep 10
for i in 1 2 3 4 5 6; do
  H=$(npu-smi info | grep -E "0000:($C1|$C2):00.0" | awk '{if ($9+0 > 10000) n++} END {print n+0}')
  [ "$H" = "0" ] && break; sleep 15
done
[ "$H" != "0" ] && exit 1
./phasex_pair.sh $GPUS phase3_ordering 15 "$@"
