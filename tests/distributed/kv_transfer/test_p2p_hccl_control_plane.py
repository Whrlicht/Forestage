# SPDX-License-Identifier: Apache-2.0

import queue
import threading

from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_hccl_engine import (
    P2pHcclEngine)
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_fast_release import (
    get_fast_release_queue)


def _bare_engine() -> P2pHcclEngine:
    engine = P2pHcclEngine.__new__(P2pHcclEngine)
    engine._release_callback_queue = queue.Queue()
    engine._release_thread = object()
    engine.state_lock = threading.Lock()
    engine.completed_release_req_ids = set()
    engine.completed_recving_req_ids = set()
    engine._recv_completion_event = threading.Event()
    engine._cancelled_bridge_ids = set()
    engine._popped_bridge_ids = set()
    engine._pending_release_deadlines = {}
    engine._outbound_pending_req_ids = set()
    engine._delay_free_ts = {}
    engine._migration_setup = {}
    engine.request_completion_timeout_s = 120.0
    return engine


def test_recv_completion_enqueues_release_for_dedicated_worker() -> None:
    engine = _bare_engine()
    timestamps = {"migration_complete_ts": 1.25}

    engine._queue_release_callback("req-1", "127.0.0.1:21001", timestamps)

    assert engine._release_callback_queue.get_nowait() == (
        "req-1", "127.0.0.1:21001", timestamps)


def test_get_finished_does_not_steal_release_worker_queue() -> None:
    engine = _bare_engine()
    item = ("req-1", "127.0.0.1:21001", {})
    engine._release_callback_queue.put(item)
    engine.completed_recving_req_ids.add("req-1")

    sending, recving = engine.get_finished(set(), None)

    assert sending is None
    assert recving == {"req-1"}
    assert engine._release_callback_queue.get_nowait() == item


def test_bridge_publication_actively_notifies_decode() -> None:
    engine = _bare_engine()
    engine.bridge_queue = {}
    engine._outbound_pending_req_ids = set()
    engine._delay_free_ts = {}
    engine._bridge_deadlines = {}
    engine.request_completion_timeout_s = 120.0
    engine._bridge_notify_thread = object()
    engine._bridge_notify_queue = queue.Queue()

    engine.stage_bridge_request(
        "req-1", [10, 11], "127.0.0.1:22001")

    assert engine.bridge_queue["req-1"] == [10, 11]
    assert engine._bridge_notify_queue.get_nowait() == (
        "req-1", "127.0.0.1:22001")


def test_event_control_submission_is_deduplicated() -> None:
    engine = _bare_engine()
    engine._control_lock = threading.Lock()
    engine._control_event = threading.Event()
    engine._control_pending = {}
    engine._bridge_ready_ids = set()
    engine._recv_inflight = set()
    connected = []
    engine.create_connect = lambda peer: connected.append(peer)

    migration = ("req-1", [20, 21], "127.0.0.1:21001", 129, 128)
    assert engine.submit_block_migrations_event_driven([migration]) == {
        "req-1": True
    }
    assert engine.submit_block_migrations_event_driven([migration]) == {}

    assert engine._control_pending == {
        "req-1": (None, [20, 21], "127.0.0.1:21001", 129, 128)
    }
    assert engine._bridge_ready_ids == {"req-1"}
    assert engine._control_event.is_set()
    assert connected == ["127.0.0.1:21001"]


def test_timeout_expires_only_unconsumed_bridges() -> None:
    engine = _bare_engine()
    engine.bridge_queue = {"orphan": [1], "popped": [2]}
    engine._bridge_deadlines = {"orphan": 5.0, "popped": 5.0}
    engine._outbound_pending_req_ids = {"orphan", "popped"}
    # Simulate migration setup committing this bridge before the watchdog.
    engine._commit_bridge_requests(["popped"])

    assert engine._expire_orphan_bridges(6.0) == ["orphan"]
    assert engine.bridge_queue == {}
    assert engine._bridge_deadlines == {}
    # Popped transfers stay pending until their actual RELEASE arrives.
    assert engine._outbound_pending_req_ids == {"popped"}


def test_bridge_is_retained_until_migration_setup_commit() -> None:
    engine = _bare_engine()
    engine.bridge_queue = {"req-1": [10, 11]}
    engine._bridge_deadlines = {"req-1": 10.0}
    engine._outbound_pending_req_ids = {"req-1"}
    engine._popped_bridge_ids = set()

    # A retry-safe BRIDGE_POP is a read; only setup acceptance consumes it.
    assert engine.bridge_queue.get("req-1") == [10, 11]
    assert engine.bridge_queue.get("req-1") == [10, 11]
    engine._commit_bridge_requests(["req-1"])

    assert engine.bridge_queue == {}
    assert engine._bridge_deadlines == {}
    assert engine._popped_bridge_ids == {"req-1"}


def test_bridge_commit_rejects_stale_source_block_ids() -> None:
    engine = _bare_engine()
    engine.bridge_queue = {"req-1": [10, 11]}
    engine._bridge_deadlines = {"req-1": 10.0}
    engine._popped_bridge_ids = set()

    assert not engine._commit_bridge_requests(
        ["req-1"], {"req-1": [20, 21]})
    assert engine.bridge_queue == {"req-1": [10, 11]}
    assert engine._popped_bridge_ids == set()


def test_bridge_commit_accepts_requested_source_prefix() -> None:
    engine = _bare_engine()
    engine.bridge_queue = {"req-1": [10, 11, 12]}
    engine._bridge_deadlines = {"req-1": 10.0}
    engine._popped_bridge_ids = set()

    assert engine._commit_bridge_requests(
        ["req-1"], {"req-1": [10, 11]})
    assert engine.bridge_queue == {}
    assert engine._popped_bridge_ids == {"req-1"}


def test_arena_sink_control_is_batched_per_peer() -> None:
    engine = _bare_engine()
    engine.zmq_address = "127.0.0.1:22001"
    calls = []

    def rpc(peer, payload):
        calls.append((peer, payload))
        return {"ret": 0, "accepted": ["req-1", "req-2"]}

    engine._rpc = rpc
    accepted = engine.send_arena_sink_requests([
        ("req-1", "job-1", [1, 2]),
        ("req-2", "job-2", [3, 4]),
    ], "127.0.0.1:21001")

    assert accepted == {"req-1", "req-2"}
    assert len(calls) == 1
    assert calls[0][1]["cmd"] == "ARENA_SINK_BATCH"
    assert len(calls[0][1]["requests"]) == 2


def test_empty_step_wait_wakes_on_recv_completion() -> None:
    engine = _bare_engine()
    returned = threading.Event()

    thread = threading.Thread(
        target=lambda: (
            engine.wait_for_background_kv_event(1.0), returned.set()),
        daemon=True)
    thread.start()
    assert not returned.wait(0.03)

    with engine.state_lock:
        engine.completed_recving_req_ids.add("req-1")
        engine._recv_completion_event.set()
    assert returned.wait(0.2)


def test_cancel_removes_only_unconsumed_control_requests() -> None:
    engine = _bare_engine()
    engine._control_lock = threading.Lock()
    engine._control_pending = {
        "unconsumed": (None, [10], "127.0.0.1:21001", 1, 128),
        "popped": ([20], [11], "127.0.0.1:21001", 1, 128),
    }
    engine._bridge_ready_ids = {"unconsumed", "popped"}
    engine._rpc = lambda peer, payload: {
        "ret": 0,
        "cancelled": payload["request_ids"],
    }

    assert engine.cancel_unstarted_migrations(
        {"unconsumed", "popped"}) == {"unconsumed"}
    assert set(engine._control_pending) == {"popped"}
    assert engine._bridge_ready_ids == {"popped"}


def test_cancel_before_bridge_publication_fast_releases_on_stage() -> None:
    release_queue = get_fast_release_queue()
    while not release_queue.empty():
        release_queue.get_nowait()
    engine = _bare_engine()
    engine._cancelled_bridge_ids = {"req-1"}
    engine.bridge_queue = {}
    engine._outbound_pending_req_ids = set()
    engine._bridge_deadlines = {}
    engine._delay_free_ts = {}
    engine._bridge_notify_thread = object()
    engine._bridge_notify_queue = queue.Queue()
    engine.request_completion_timeout_s = 120.0

    engine.stage_bridge_request(
        "req-1", [10, 11], "127.0.0.1:22001")

    assert engine.bridge_queue == {}
    assert engine._bridge_notify_queue.empty()
    request_id, timestamps = release_queue.get_nowait()
    assert request_id == "req-1"
    assert "bridge_cancelled_ts" in timestamps


def test_producer_rejects_cancel_after_bridge_pop() -> None:
    release_queue = get_fast_release_queue()
    while not release_queue.empty():
        release_queue.get_nowait()
    engine = _bare_engine()
    engine.bridge_queue = {"queued": [1]}
    engine._bridge_deadlines = {"queued": 10.0}
    engine._outbound_pending_req_ids = {"queued", "popped"}
    engine._popped_bridge_ids = {"popped"}
    engine._cancelled_bridge_ids = set()
    engine._delay_free_ts = {}

    accepted = engine._cancel_bridge_requests(
        {"queued", "popped", "not-published"})

    assert set(accepted) == {"queued", "not-published"}
    assert "popped" in engine._outbound_pending_req_ids
    assert engine._cancelled_bridge_ids == {"not-published"}
    request_id, _ = release_queue.get_nowait()
    assert request_id == "queued"
    assert release_queue.empty()


def test_send_completion_has_bounded_release_wait() -> None:
    engine = _bare_engine()
    engine._outbound_pending_req_ids = {"req-1"}
    engine._popped_bridge_ids = {"req-1"}

    engine._mark_send_complete(["req-1"])

    deadline = engine._pending_release_deadlines["req-1"]
    assert engine._expire_release_waits(deadline - 0.01) == []
    assert engine._expire_release_waits(deadline + 0.01) == ["req-1"]
    assert engine._outbound_pending_req_ids == set()
    assert engine._popped_bridge_ids == set()


def test_send_failure_does_not_kill_source_lifecycle() -> None:
    release_queue = get_fast_release_queue()
    while not release_queue.empty():
        release_queue.get_nowait()
    engine = _bare_engine()
    engine._outbound_pending_req_ids = {"req-1"}
    engine._popped_bridge_ids = {"req-1"}
    engine._pending_release_deadlines = {"req-1": 10.0}

    engine._mark_send_failed(["req-1"], "injected")

    assert engine._outbound_pending_req_ids == set()
    assert engine._popped_bridge_ids == set()
    request_id, timestamps = release_queue.get_nowait()
    assert request_id == "req-1"
    assert timestamps["migration_send_error"] == "injected"
