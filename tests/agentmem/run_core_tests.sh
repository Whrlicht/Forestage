#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

exec python3 -m pytest -q \
  tests/v1/core/test_licht_v3_shadow.py \
  tests/v1/core/test_licht_v3_promote_control.py \
  tests/v1/core/test_long_reservation.py \
  "$@"
