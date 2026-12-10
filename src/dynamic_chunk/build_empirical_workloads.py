#!/usr/bin/env python3
"""Build deterministic C/L workload samples from scheduler timestamps."""

import json
import random
from pathlib import Path

SOURCE = Path(
    "/root/work/AgentMem/src/examples/online_serving/"
    "disaggregated_serving_p2p_nccl_xpyd/agentmem_exp/prefill_20003/"
    "scheduler_timestamps")
DESTINATION = Path(__file__).with_name("workloads_empirical_cl.json")
SIZES = (1024, 5120)
SEED = 20260819


def main() -> None:
    timestamp_data = json.loads(SOURCE.read_text())
    pairs: list[tuple[int, int]] = []
    for events in timestamp_data.values():
        for event in events:
            if "prompt_length" not in event:
                continue
            prompt_length = event["prompt_length"]
            hit_length = event["hit_length"]
            pairs.append((prompt_length - hit_length, hit_length))

    rng = random.Random(SEED)
    workloads = {}
    for size in SIZES:
        sample = rng.sample(pairs, size)
        workloads[str(size)] = {
            "C": [c for c, _ in sample],
            "L": [l for _, l in sample],
        }

    DESTINATION.write_text(json.dumps(workloads, indent=2) + "\n")


if __name__ == "__main__":
    main()
