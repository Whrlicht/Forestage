#!/usr/bin/env bash
set -Eeuo pipefail

# Stable competition entry point. The production launcher remains the single
# source of truth; every command-line option and environment variable is
# forwarded unchanged.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${ROOT_DIR}/src/examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/run_disagg_p2p_nccl_xpyd_prod.sh"

if [[ ! -f "${TARGET}" ]]; then
  echo "AgentMem server launcher not found: ${TARGET}" >&2
  exit 1
fi

cd "${ROOT_DIR}/src"
exec bash "${TARGET}" "$@"
