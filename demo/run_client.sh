#!/usr/bin/env bash
set -Eeuo pipefail

# Stable competition entry point. Running from src preserves the original
# trace_data/ and output/ defaults, while all client options pass through.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${ROOT_DIR}/src/agentmem_exp/multiturn_trace_client.py"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -f "${TARGET}" ]]; then
  echo "AgentMem client not found: ${TARGET}" >&2
  exit 1
fi

cd "${ROOT_DIR}/src"
exec "${PYTHON_BIN}" "${TARGET}" "$@"
