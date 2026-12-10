#!/bin/bash
# phase2_pair.sh <gpus> "<name|config|scheme|env1=v1,env2=v2>" ...
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
GPUS=$1; shift
for JOB in "$@"; do
  IFS='|' read -r NAME CONFIG SCHEME ENVS <<< "$JOB"
  OUT=$PWD/results_s521/phase2_mainlines/$NAME
  mkdir -p $OUT/traces
  TAG=p2$NAME
  echo "[$(date +%F_%T)] START $NAME ($CONFIG/$SCHEME) gpus=$GPUS" >> $OUT/progress.log
  env $(echo "$ENVS" | tr "," " ") LICHT_OUT_TAG=$TAG LICHT_BENCH_RESULT_DIR=$OUT \
    python3 router_bench.py "$CONFIG" 5120 "$SCHEME" "$GPUS" 5,9,10,15 > $OUT/run.log 2>&1
  echo "[$(date +%F_%T)] END $NAME rc=$?" >> $OUT/progress.log
  mv runs/${TAG}_router runs/${TAG}_gpu* $OUT/traces/ 2>/dev/null
done
touch results_s521/phase2_mainlines/.pair_$(echo $GPUS | tr "," "_").done
