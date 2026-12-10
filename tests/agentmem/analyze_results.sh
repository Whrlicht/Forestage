#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  cat <<'EOF'
Usage: bash tests/agentmem/analyze_results.sh RUN_TAG [CLIENT_OUTPUT]

Expected archive layout:
  src/output/RUN_TAG/raw/agentmem_exp/
  src/output/RUN_TAG/raw/logs/

CLIENT_OUTPUT defaults to src/output/RUN_TAG/multiturn_trace_client.json.
Stop the service and archive timestamps as described in the root README before
running this script.
EOF
  exit 0
fi

RUN_TAG="$1"
RESULT_DIR="${REPO_ROOT}/src/output/${RUN_TAG}"
CLIENT_OUTPUT="${2:-${RESULT_DIR}/multiturn_trace_client.json}"
RAW_INPUT="${RESULT_DIR}/raw/agentmem_exp"
LOG_INPUT="${RESULT_DIR}/raw/logs"

if [[ ! -d "${RAW_INPUT}" ]]; then
  echo "missing archived timestamps: ${RAW_INPUT}" >&2
  exit 1
fi

python3 "${REPO_ROOT}/src/agentmem_exp/analyze.py" \
  --input-dir "${RAW_INPUT}" \
  --all-instances \
  --client-output "${CLIENT_OUTPUT}" \
  --service-log-dir "${LOG_INPUT}" \
  --output-dir "${RESULT_DIR}/analysis"

python3 "${REPO_ROOT}/src/agentmem_exp/visualize_results.py" \
  --input-dir "${RESULT_DIR}/analysis" \
  --all-instances \
  --output-dir "${RESULT_DIR}/figures"
