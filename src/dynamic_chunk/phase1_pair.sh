#!/bin/bash
# phase1_pair.sh <scheme:fcfs|sjf> <mode:v1|v3> <gpus e.g. 0,1>
source /root/forestage_env.sh
cd /root/work/forestage/src/dynamic_chunk
SCHEME=$1; MODE=$2; GPUS=$3
export VLLM_ASCEND_EXPERIMENTAL_CHUNK_ATTN=flash_prefix_v2
OUT=$PWD/results_s521/phase1_chunk_sweep/${SCHEME}_${MODE}
mkdir -p $OUT/traces
for C in 512 1024 2048 4096 8192; do
  TAG=p1${SCHEME}${MODE}c${C}
  echo "[$(date +%F_%T)] START chunk$C gpus=$GPUS" >> $OUT/progress.log
  LICHT_OUT_TAG=$TAG LICHT_BENCH_ENGINE_MODE=$MODE LICHT_BENCH_RESULT_DIR=$OUT \
    python3 router_bench.py chunk$C 5120 $SCHEME $GPUS 5,9,10,15 > $OUT/run_chunk$C.log 2>&1
  echo "[$(date +%F_%T)] END chunk$C rc=$?" >> $OUT/progress.log
  mv runs/${TAG}_router runs/${TAG}_gpu* $OUT/traces/ 2>/dev/null
done
echo "[$(date +%F_%T)] PAIR-QUEUE DONE" >> $OUT/progress.log
