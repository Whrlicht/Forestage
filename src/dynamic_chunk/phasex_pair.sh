#!/bin/bash
# phasex_pair.sh <gpus> <outroot> <jps> "<name|config|scheme|envs>" ...
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
GPUS=$1; OUTROOT=$2; JPS=$3; shift 3
for JOB in "$@"; do
  IFS='|' read -r NAME CONFIG SCHEME ENVS <<< "$JOB"
  OUT=$PWD/results_s521/$OUTROOT/$NAME
  mkdir -p $OUT/traces
  TAG=px$NAME
  echo "[$(date +%F_%T)] START $NAME ($CONFIG/$SCHEME) gpus=$GPUS jps=$JPS" >> $OUT/progress.log
  env $(echo "$ENVS" | tr "," " ") LICHT_OUT_TAG=$TAG LICHT_BENCH_RESULT_DIR=$OUT \
    python3 router_bench.py "$CONFIG" 5120 "$SCHEME" "$GPUS" "$JPS" > $OUT/run.log 2>&1
  echo "[$(date +%F_%T)] END $NAME rc=$?" >> $OUT/progress.log
  mv runs/${TAG}_router runs/${TAG}_gpu* $OUT/traces/ 2>/dev/null
done
touch results_s521/$OUTROOT/.pair_$(echo $GPUS | tr "," "_").done
