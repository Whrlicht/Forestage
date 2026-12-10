# SPDX-License-Identifier: Apache-2.0
"""Process-local fast-release channel shared by P2P backends.

The scheduler and the worker live in the same EngineCore process for the
uniprocess executor.  An eager, backend-neutral queue is important here:
creating it only from the CUDA/NCCL engine leaves the Ascend/HCCL scheduler's
background consumer spinning on a missing queue and monopolising the GIL.
"""

import queue
from typing import Any

_FAST_RELEASE_QUEUE: queue.SimpleQueue = queue.SimpleQueue()
_FAST_RELEASE_WAKEUP = object()
_PHASE2_OUTCOME_QUEUE: queue.SimpleQueue = queue.SimpleQueue()


def get_fast_release_queue() -> queue.SimpleQueue:
    return _FAST_RELEASE_QUEUE


def put_fast_release(request_id: str, timestamps: dict[str, float]) -> None:
    _FAST_RELEASE_QUEUE.put_nowait((request_id, timestamps))


def wake_fast_release_waiter() -> None:
    """Wake the scheduler-side waiter after a request state transition.

    RELEASE may arrive before ``Request.is_finished()`` becomes true.  The
    background free thread retains such a RELEASE locally and blocks again.
    The scheduler calls this hook when it moves the request into delay-free
    state, allowing the retained RELEASE to be retried without timeout
    polling.
    """
    _FAST_RELEASE_QUEUE.put_nowait(_FAST_RELEASE_WAKEUP)


def is_fast_release_wakeup(item: Any) -> bool:
    return item is _FAST_RELEASE_WAKEUP


def put_phase2_sink_outcome(request_id: str, accepted: bool) -> None:
    """Publish a worker-side ARENA_SINK RPC result to its scheduler.

    Scheduler and worker connectors are distinct objects in the same
    EngineCore process. Without this channel, an RPC decline is only logged
    by the worker while the scheduler leaves the request permanently marked
    as arena-routed.
    """
    _PHASE2_OUTCOME_QUEUE.put_nowait((request_id, bool(accepted)))


def drain_phase2_sink_outcomes() -> list[tuple[str, bool]]:
    outcomes: list[tuple[str, bool]] = []
    while True:
        try:
            request_id, accepted = _PHASE2_OUTCOME_QUEUE.get_nowait()
            outcomes.append((str(request_id), bool(accepted)))
        except queue.Empty:
            return outcomes
