#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

CONFIG="${1:-all}"
RPS_VALUES="${RPS_VALUES:-2.5,5,10}"
NPU_ID="${NPU_ID:-7}"
RESULT_ROOT="${RESULT_ROOT:-${REPO_ROOT}/src/output/prefill_only}"

usage() {
  cat <<'EOF'
Usage: bash tests/agentmem/run_prefill_only.sh [all|fcfs_nochunk|agentmem_nochunk|agentmem_dynchunk]

Optional environment variables:
  RPS_VALUES   Comma-separated per-round arrival rates (default: 2.5,5,10)
  NPU_ID       NPU device id (default: 7)
  RESULT_ROOT  Result directory (default: src/output/prefill_only)
EOF
}

run_one() {
  local name="$1"
  local mode="$2"
  local policy="$3"
  local result_dir="${RESULT_ROOT}/${name}"
  mkdir -p "${result_dir}"
  (
    cd "${REPO_ROOT}/src"
    LICHT_OUT_TAG="${name}" \
    LICHT_BENCH_RESULT_DIR="${result_dir}" \
      python3 dynamic_chunk/vllm_bench.py \
        "${mode}" 5120 "${policy}" "${NPU_ID}" "${RPS_VALUES}"
  )
}

case "${CONFIG}" in
  all)
    run_one fcfs_nochunk nochunk fcfs
    run_one agentmem_nochunk longcap_nochunk longcap_fcfs
    run_one agentmem_dynchunk dynamic_chunk longcap_fcfs
    ;;
  fcfs_nochunk)
    run_one fcfs_nochunk nochunk fcfs
    ;;
  agentmem_nochunk)
    run_one agentmem_nochunk longcap_nochunk longcap_fcfs
    ;;
  agentmem_dynchunk)
    run_one agentmem_dynchunk dynamic_chunk longcap_fcfs
    ;;
  -h|--help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
