#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

bash -n demo/start_server.sh demo/run_client.sh

python3 - <<'PY'
import ast
import json
from pathlib import Path

required = [
    Path("src/pyproject.toml"),
    Path("src/third_party/vllm-ascend/pyproject.toml"),
    Path("src/examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/run_disagg_p2p_nccl_xpyd_prod.sh"),
    Path("src/agentmem_exp/multiturn_trace_client.py"),
    Path("src/agentmem_exp/analyze.py"),
    Path("src/agentmem_exp/visualize_results.py"),
    Path("src/dynamic_chunk/vllm_bench.py"),
    Path("src/dynamic_chunk/workloads.json"),
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit("missing required files:\n  " + "\n  ".join(missing))

python_files = [path for path in required if path.suffix == ".py"]
for path in python_files:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

workloads = json.loads(Path("src/dynamic_chunk/workloads.json").read_text(encoding="utf-8"))
if not isinstance(workloads, dict) or "5120" not in workloads:
    raise SystemExit("workloads.json does not contain the required 5120-request workload")

print("repository layout: OK")
print(f"Python entry points: {len(python_files)} parsed")
print("Prefill-only workload: 5120 present")
PY
