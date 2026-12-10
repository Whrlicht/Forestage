# SPDX-License-Identifier: Apache-2.0

import threading
import time

from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_fast_release import (
    get_fast_release_queue, put_fast_release, wake_fast_release_waiter)
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_connector import (
    P2pNcclConnector)


def _drain_queue() -> None:
    queue = get_fast_release_queue()
    while not queue.empty():
        queue.get_nowait()


def test_fast_release_queue_is_eager_and_blocks_when_idle() -> None:
    _drain_queue()
    queue = get_fast_release_queue()

    started = time.perf_counter()
    try:
        queue.get(timeout=0.02)
    except Exception:
        pass

    assert time.perf_counter() - started >= 0.015


def test_fast_release_queue_transports_release_metadata() -> None:
    _drain_queue()
    put_fast_release("request-1", {"release_received_ts": 1.25})

    assert get_fast_release_queue().get_nowait() == (
        "request-1", {"release_received_ts": 1.25})


def test_fast_release_wait_is_fully_event_driven() -> None:
    _drain_queue()
    returned = threading.Event()
    result = []

    def wait_for_event() -> None:
        result.extend(P2pNcclConnector.poll_fast_releases(timeout=None))
        returned.set()

    thread = threading.Thread(target=wait_for_event, daemon=True)
    thread.start()
    assert not returned.wait(0.05)

    wake_fast_release_waiter()
    assert returned.wait(1.0)
    assert result == []
    thread.join(timeout=1.0)
