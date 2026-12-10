#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ascend_root="${repo_root}/third_party/vllm-ascend"
arena_ext_root="${repo_root}/vllm/v1/core/sched/licht_v3/csrc_arena"
npu_ext_root="${repo_root}/vllm/v1/core/sched/licht_v3/csrc_npu"

if [[ ! -f "${repo_root}/pyproject.toml" ||
      ! -f "${ascend_root}/pyproject.toml" ]]; then
  echo "AgentMem or vendored vllm-ascend source is incomplete." >&2
  exit 1
fi

cd "${repo_root}"

VLLM_TARGET_DEVICE="${VLLM_TARGET_DEVICE:-empty}" \
  python -m pip install --no-build-isolation --no-deps -e "${repo_root}"

SOC_VERSION="${SOC_VERSION:-Ascend910B3}" \
COMPILE_CUSTOM_KERNELS=1 \
MAX_JOBS="${MAX_JOBS:-8}" \
  python -m pip install --no-build-isolation --no-deps -e "${ascend_root}"

(
  cd "${arena_ext_root}"
  MAX_JOBS="${MAX_JOBS:-8}" \
    python -m pip install --no-build-isolation --no-deps -e .
)

(
  cd "${npu_ext_root}"
  SOC_VERSION="${SOC_VERSION:-Ascend910B3}" \
  LICHT_NPU_SOC_VERSION="${LICHT_NPU_SOC_VERSION:-${SOC_VERSION:-Ascend910B3}}" \
  MAX_JOBS="${MAX_JOBS:-8}" \
    python -m pip install --no-build-isolation --no-deps -e .
)

python - <<'PY'
from pathlib import Path
import importlib

import torch
import vllm
import vllm_ascend
from vllm_ascend.utils import enable_custom_op

repo = Path.cwd().resolve()
vllm_path = Path(vllm.__file__).resolve()
ascend_path = Path(vllm_ascend.__file__).resolve()
print(f"vllm: {vllm_path}")
print(f"vllm_ascend: {ascend_path}")
if repo not in vllm_path.parents:
    raise SystemExit("vllm was not imported from the AgentMem checkout")
if repo / "third_party" / "vllm-ascend" not in ascend_path.parents:
    raise SystemExit("vllm_ascend was not imported from the vendored checkout")

# The Ascend extension is lazy-loaded by design. Import it explicitly and
# enable its torch library before checking the operators used by ACL Graph.
ascend_extension = importlib.import_module("vllm_ascend.vllm_ascend_C")
enable_custom_op()
if not hasattr(torch.ops._C_ascend, "weak_ref_tensor"):
    raise SystemExit(
        "vendored vllm-ascend loaded without _C_ascend.weak_ref_tensor")

arena = importlib.import_module("licht_arena_atomic")
scatter = importlib.import_module("licht_fused_scatter_npu")
print(f"vllm_ascend_C: {ascend_extension}")
print(f"licht_arena_atomic: {Path(arena.__file__).resolve()}")
print(f"licht_fused_scatter_npu: {Path(scatter.__file__).resolve()}")
PY
