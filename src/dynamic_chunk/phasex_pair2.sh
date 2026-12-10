#!/bin/bash
# phasex_pair2.sh <gpus> <outroot> <jps> jobs...   (v2: waits pair HBM clear before EACH run)
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
declare -A BUS=( [0]=C1 [1]=C2 [2]=81 [3]=82 [4]=01 [5]=02 [6]=41 [7]=42 )
GPUS=$1; OUTROOT=$2; JPS=$3; shift 3
G1=${GPUS%,*}; G2=${GPUS#*,}
wait_clear() {
  for i in $(seq 1 20); do
    H=$(npu-smi info | grep -E "0000:(${BUS[$G1]}|${BUS[$G2]}):00.0" | awk '{if ($9+0 > 10000) n++} END {print n+0}')
    [ "$H" = "0" ] && return 0
    sleep 15
  done
  return 1
}
for JOB in "$@"; do
  IFS='|' read -r NAME CONFIG SCHEME ENVS <<< "$JOB"
  OUT=$PWD/results_s521/$OUTROOT/$NAME
  mkdir -p $OUT/traces
  wait_clear || { echo "[$(date +%F_%T)] SKIP $NAME: pair not clear" >> $OUT/progress.log; continue; }
  TAG=px$NAME
  echo "[$(date +%F_%T)] START $NAME ($CONFIG/$SCHEME) gpus=$GPUS jps=$JPS" >> $OUT/progress.log
  env $(echo "$ENVS" | tr "," " ") LICHT_OUT_TAG=$TAG LICHT_BENCH_RESULT_DIR=$OUT \
    python3 router_bench.py "$CONFIG" 5120 "$SCHEME" "$GPUS" "$JPS" > $OUT/run.log 2>&1
  echo "[$(date +%F_%T)] END $NAME rc=$?" >> $OUT/progress.log
  mv runs/${TAG}_router runs/${TAG}_gpu* $OUT/traces/ 2>/dev/null
done
touch results_s521/$OUTROOT/.pair_$(echo $GPUS | tr "," "_").done
