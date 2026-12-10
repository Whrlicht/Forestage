# SPDX-License-Identifier: Apache-2.0

import threading
from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_connector import (
    P2pNcclConnector,
)
from vllm.v1.core.sched.licht_v3.round_kv_store import RoundKVStore
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_fast_release import (
    drain_phase2_sink_outcomes, get_fast_release_queue,
    put_phase2_sink_outcome)


class _FakeRoundStore:

    def __init__(self):
        self.lookup_valid_tokens = None
        self.lookup_calls = 0
        self.cleared = []

    def lookup_resolve(self, job_id, token_ids, valid_tokens=None):
        self.lookup_calls += 1
        self.lookup_valid_tokens = valid_tokens
        if valid_tokens is None:
            return 128, 1, [(101, 11)]
        return 134, 2, [(101, 11), (102, 12)]

    def lookup_resolve_cached_tokens(self, job_id, token_ids,
                                     token_bytes, n_full):
        return self.lookup_resolve(job_id, token_ids)

    def ssd_tail_hashes(self, token_ids, matched_blocks):
        return None

    def ssd_tail_hashes_cached(self, hashes, matched_blocks):
        return self.ssd_tail_hashes(hashes, matched_blocks)

    def clear_inflight(self, job_id):
        self.cleared.append(job_id)


class _FakeBlocks:

    def get_block_ids(self):
        return ([501, 502], )


def _make_connector(store):
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector._block_size = 128
    connector.is_producer = False
    connector._phase2_admission_gate = True
    connector._round_kv_enabled = True
    connector._round_store_obj = store
    connector._arena_sinked = {"req"}
    connector._arena_sink_ts = {"req": 1.0}
    connector._arena_sink_failed = set()
    connector._arena_sink_jobs = {"req": "job"}
    connector._rk_step_no = 1
    connector._rk_ph2_res = {}
    connector._rk_ph2_tail = {}
    connector._rk_ssd_seg = {}
    connector._ssd_marked = {}
    connector._arena_probe_log_ts = {}
    connector._round_load_reqs = {}
    connector._ph2_promote_pending = {}
    return connector


def _make_producer_connector(store):
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector._block_size = 128
    connector.is_producer = True
    connector._round_kv_enabled = True
    connector._round_kv_async = False
    connector._round_async = False
    connector._round_store_obj = store
    connector._rk_lk_seen = set()
    connector._rk_lk_cache = {}
    connector._rk_prompt_hash_cache = {}
    connector._rk_ssd_seg = {}
    connector._rk_step_no = 1
    connector._ssd_marked = {}
    return connector


def _make_preempt_connector(store):
    connector = _make_connector(store)
    connector._arena_sinked = set()
    connector._arena_sink_ts = {}
    connector._phase1_save_on_preempt = True
    connector._preempt_saved = {"req": "job"}
    connector._preempt_valid_tokens = {"req": 134}
    connector._requests_need_load = {}
    connector.direct_block_mode = True
    return connector


def test_prefill_reuse_drops_partial_arena_tail():
    store = _FakeRoundStore()
    connector = _make_producer_connector(store)
    request = SimpleNamespace(request_id="req",
                              job_id="job",
                              prompt_token_ids=list(range(135)))

    external_tokens, load_async = connector.get_num_new_matched_tokens(
        request, num_computed_tokens=0)

    # Producer lookup has no exact-valid override, so it accepts only the
    # complete 128-token prefix and leaves seven tokens for chunked prefill.
    assert store.lookup_valid_tokens is None
    assert external_tokens == 128
    assert 135 - external_tokens == 7
    assert load_async is False


def test_round_lookup_cache_is_step_local_and_caches_misses():
    store = _FakeRoundStore()
    connector = _make_producer_connector(store)
    request = SimpleNamespace(request_id="req",
                              job_id="job",
                              prompt_token_ids=list(range(135)))

    first = connector._rk_lookup_cached(request)
    second = connector._rk_lookup_cached(request)

    assert first == second
    assert store.lookup_calls == 1

    connector._rk_step_no += 1
    connector._rk_lookup_cached(request)
    assert store.lookup_calls == 2

    missing = SimpleNamespace(request_id="missing",
                              job_id=None,
                              prompt_token_ids=[])
    assert connector._rk_lookup_cached(missing) is None
    assert connector._rk_lookup_cached(missing) is None
    assert connector._rk_lk_cache["missing"] == (connector._rk_step_no, None)


def test_shadow_experiment_does_not_change_ssd_prefix_hit():
    store = _FakeRoundStore()
    store.lookup_resolve = lambda _job, _tokens: None
    store.ssd_tail_hashes = lambda _tokens, _matched: [101, 102]
    store.ssd_probe_fresh = lambda *_args, **_kwargs: (
        0, [(1, 1, 101), (2, 1, 102)])
    connector = _make_producer_connector(store)
    connector._shadow_tiering_experiment = True
    connector._rk_prompt_hash_cache["req"] = (
        "job", 256, [101, 102], b"packed")
    request = SimpleNamespace(request_id="req", job_id="job",
                              prompt_token_ids=list(range(256)))

    external, load_async = connector.get_num_new_matched_tokens(request, 0)
    assert external == 256
    assert load_async is False


def test_phase2_arena_partial_tail_leaves_one_decode_token():
    store = _FakeRoundStore()
    connector = _make_connector(store)
    request = SimpleNamespace(request_id="req",
                              job_id="job",
                              prompt_token_ids=list(range(135)))

    external_tokens, load_async = connector.get_num_new_matched_tokens(
        request, num_computed_tokens=0)

    assert store.lookup_valid_tokens == 134
    assert external_tokens == 134
    assert load_async is False

    connector.update_state_after_alloc(request, _FakeBlocks(),
                                       external_tokens)
    load = connector._round_load_reqs["req"]
    assert load[1] == [501, 502]
    assert load[5] == 134
    assert 135 - external_tokens == 1


def test_preempt_resume_partial_tail_leaves_one_decode_token():
    store = _FakeRoundStore()
    connector = _make_preempt_connector(store)
    request = SimpleNamespace(request_id="req",
                              job_id="job",
                              prompt_token_ids=list(range(135)),
                              output_token_ids=[])

    external_tokens, load_async = connector.get_num_new_matched_tokens(
        request, num_computed_tokens=0)

    assert store.lookup_valid_tokens == 134
    assert external_tokens == 134
    assert load_async is False

    connector.update_state_after_alloc(request, _FakeBlocks(),
                                       external_tokens)
    load = connector._round_load_reqs["req"]
    assert load[1] == [501, 502]
    assert load[5] == 134
    assert "req" not in connector._preempt_saved
    assert "req" not in connector._preempt_valid_tokens
    assert 135 - external_tokens == 1


def test_phase2_sink_stores_ceil_blocks_with_exact_boundary(tmp_path):
    store = RoundKVStore(str(tmp_path / "round-kv"), block_size=128)
    captured = {}

    class _FakeLru:
        content_addr = True

        def truncate_partial_tail(self, job_id):
            return True

        def set_valid_tokens(self, job_id, valid_tokens):
            captured["committed_valid"] = valid_tokens

    store._lru_store = _FakeLru()
    store._store_direct_available = lambda: True
    store._read_total_blocks = lambda job_id: 0
    store.is_inflight = lambda job_id: True
    store._mark_done = lambda request_id: captured.setdefault("done", request_id)
    store._sink_verify_short = lambda job_id, token_ids, valid_tokens=None: (
        captured.setdefault("verified_valid", valid_tokens) and None)

    def _store_direct(job_id, start, end, block_ids, token_ids, ev, stream):
        captured.update(start=start, end=end, block_ids=list(block_ids),
                        token_ids=list(token_ids))
        return True

    store._store_direct_arena_lru = _store_direct
    store._do_store("job", [41, 42], list(range(135)), "req", None, None,
                    sink=True)

    assert captured["start"] == 0
    assert captured["end"] == 2
    assert captured["block_ids"] == [41, 42]
    assert captured["token_ids"][:134] == list(range(134))
    assert len(captured["token_ids"]) == 256
    assert set(captured["token_ids"][134:]) == {0xFFFFFFFF}
    assert captured["committed_valid"] == 134
    assert captured["verified_valid"] == 134
    assert captured["done"] == "req"


def test_preempt_store_stores_ceil_blocks_with_exact_boundary(tmp_path):
    store = RoundKVStore(str(tmp_path / "round-kv"), block_size=128)
    captured = {}

    class _FakeLru:
        content_addr = True

        def truncate_partial_tail(self, job_id):
            return True

        def set_valid_tokens(self, job_id, valid_tokens):
            captured["committed_valid"] = valid_tokens

    store._lru_store = _FakeLru()
    store._store_direct_available = lambda: True
    store._read_total_blocks = lambda job_id: 0
    store._mark_done = lambda request_id: captured.setdefault("done", request_id)

    def _store_direct(job_id, start, end, block_ids, token_ids, ev, stream):
        captured.update(start=start, end=end, block_ids=list(block_ids),
                        token_ids=list(token_ids))
        return True

    store._store_direct_arena_lru = _store_direct
    store._do_store("job", [41, 42], list(range(135)), "req", None, None,
                    valid_tokens=134)

    assert captured["start"] == 0
    assert captured["end"] == 2
    assert captured["block_ids"] == [41, 42]
    assert captured["token_ids"][:134] == list(range(134))
    assert len(captured["token_ids"]) == 256
    assert set(captured["token_ids"][134:]) == {0xFFFFFFFF}
    assert captured["committed_valid"] == 134
    assert captured["done"] == "req"


def test_preempt_sync_is_enabled_on_npu(tmp_path):
    store = RoundKVStore(str(tmp_path / "round-kv"), block_size=128)
    store._kv_caches = {"layer": object()}
    store._is_cuda = False
    store._is_npu = True
    captured = {}

    def _enqueue(job_id, block_ids, token_ids, request_id=None, sink=False,
                 valid_tokens=None):
        captured.update(job_id=job_id, block_ids=list(block_ids),
                        valid_tokens=valid_tokens)
        store._preempt_events[request_id].set()

    store.enqueue_store = _enqueue

    assert store.save_preempted_sync(
        "job", [41, 42], list(range(135)), "req", valid_tokens=134)
    assert captured == {
        "job_id": "job",
        "block_ids": [41, 42],
        "valid_tokens": 134,
    }


def test_phase2_decision_records_prefill_arena_route():
    store = SimpleNamespace(mark_inflight=lambda job_id: None)
    connector = _make_connector(store)
    connector._arena_sinked = set()
    connector._preempt_saved = {}
    connector._pending_arena_sink = {}
    connector._arena_sink_failed = set()
    connector._arena_sink_jobs = {}
    request = SimpleNamespace(
        request_id="req",
        job_id="job",
        prompt_token_ids=list(range(135)),
        kv_transfer_params={"prefill_zmq_address": "127.0.0.1:21001"},
    )

    assert connector.mark_arena_sink(request)
    assert connector._pending_arena_sink["req"] == (
        "job", list(range(135)), "127.0.0.1:21001")
    assert "req" in connector._arena_sinked


def test_phase2_prefill_sink_pops_bridge_and_enqueues_d2h():
    captured = {}

    class _Store:
        def mark_inflight(self, job_id):
            captured["inflight"] = job_id

        def enqueue_store(self, job_id, block_ids, token_ids, request_id,
                          sink=False):
            captured.update(job_id=job_id, block_ids=list(block_ids),
                            token_ids=list(token_ids), request_id=request_id,
                            sink=sink)

    engine = SimpleNamespace(
        state_lock=threading.Lock(),
        bridge_queue={"req": [41, 42]},
        _bridge_deadlines={"req": 1.0},
        _popped_bridge_ids=set(),
        request_completion_timeout_s=600.0,
    )
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector._block_size = 128
    connector.is_producer = True
    connector._round_kv_enabled = True
    connector._round_store_obj = _Store()
    connector.p2p_nccl_engine = engine
    connector._arena_sink_pending = set()
    connector._arena_sink_decode_addr = {}

    assert connector._handle_arena_sink_rpc(
        "req", "job", list(range(135)), "127.0.0.1:22001")
    assert engine.bridge_queue == {}
    assert engine._popped_bridge_ids == {"req"}
    assert captured["block_ids"] == [41, 42]
    assert captured["sink"] is True
    assert connector._arena_sink_decode_addr["req"] == "127.0.0.1:22001"


def test_phase2_d2h_completion_releases_prefill_source_blocks():
    queue = get_fast_release_queue()
    while not queue.empty():
        queue.get_nowait()
    engine = SimpleNamespace(
        state_lock=threading.Lock(),
        _outbound_pending_req_ids={"req"},
        _delay_free_ts={},
        _popped_bridge_ids={"req"},
        _bridge_deadlines={},
    )
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector._arena_sink_pending = {"req"}
    connector._arena_sink_decode_addr = {"req": "127.0.0.1:22001"}
    connector.p2p_nccl_engine = engine

    connector._on_round_store_done("req")

    request_id, timestamps = queue.get_nowait()
    assert request_id == "req"
    assert "arena_sink_done_ts" in timestamps
    assert "release_received_ts" in timestamps
    assert engine._outbound_pending_req_ids == set()
    assert engine._popped_bridge_ids == set()


def test_round_store_done_hook_precedes_scheduler_completion_publish():
    store = RoundKVStore.__new__(RoundKVStore)
    store._preempt_lock = threading.Lock()
    store._preempt_events = {}
    store._done_lock = threading.Lock()
    store._done = set()
    observed = []
    store._done_hook = lambda request_id: observed.append(
        store.drain_done())

    store._mark_done("req")

    assert observed == [set()]
    assert store.drain_done() == {"req"}


def test_round_store_consumed_done_hook_suppresses_duplicate_publish():
    store = RoundKVStore.__new__(RoundKVStore)
    store._preempt_lock = threading.Lock()
    store._preempt_events = {}
    store._done_lock = threading.Lock()
    store._done = set()
    observed = []

    def consume(request_id):
        observed.append(request_id)
        return True

    store._done_hook = consume
    store._mark_done("req")

    assert observed == ["req"]
    assert store.drain_done() == set()


def test_phase2_sink_enqueue_failure_restores_bridge():
    class _Store:
        def mark_inflight(self, job_id):
            pass

        def clear_inflight(self, job_id):
            pass

        def enqueue_store(self, *args, **kwargs):
            raise RuntimeError("queue unavailable")

    engine = SimpleNamespace(
        state_lock=threading.Lock(),
        bridge_queue={"req": [41, 42]},
        _bridge_deadlines={"req": 1.0},
        _popped_bridge_ids=set(),
        request_completion_timeout_s=600.0,
    )
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector.is_producer = True
    connector._round_kv_enabled = True
    connector._round_store_obj = _Store()
    connector.p2p_nccl_engine = engine
    connector._arena_sink_pending = set()
    connector._arena_sink_decode_addr = {}

    assert not connector._handle_arena_sink_rpc(
        "req", "job", list(range(135)), "127.0.0.1:22001")
    assert engine.bridge_queue == {"req": [41, 42]}
    assert engine._popped_bridge_ids == set()
    assert "req" in engine._bridge_deadlines


def test_phase2_decline_clears_scheduler_marker():
    # Keep the process-global outcome queue isolated from neighboring tests.
    drain_phase2_sink_outcomes()
    store = _FakeRoundStore()
    connector = _make_connector(store)
    connector._pending_arena_sink = {}
    connector._arena_sink_failed = set()
    connector._arena_sink_jobs = {"req": "job"}

    put_phase2_sink_outcome("req", False)
    connector._drain_phase2_sink_outcomes()

    assert "req" not in connector._arena_sinked
    assert "req" in connector._arena_sink_failed
    assert store.cleared == ["job"]


def test_producer_remembers_decode_address_after_allocation():
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector.is_producer = True
    connector.direct_block_mode = True
    connector._producer_decode_addresses = {}
    connector._round_kv_enabled = False
    request = SimpleNamespace(
        request_id="req",
        kv_transfer_params={"decode_zmq_address": "127.0.0.1:22001"},
    )

    connector.update_state_after_alloc(request, _FakeBlocks(), 0)

    assert connector._producer_decode_addresses == {
        "req": "127.0.0.1:22001"
    }


def test_producer_metadata_carries_decode_address_to_bridge_worker():
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector._block_size = 128
    connector.is_producer = True
    connector.direct_block_mode = True
    connector._round_kv_enabled = False
    connector._phase2_admission_gate = False
    connector._pending_arena_sink = {}
    connector._ph2_promote_q = []
    connector._shadow_tiering_experiment = False
    connector._shadow_promote_q = []
    connector._pending_finish_jobs = set()
    connector._rk_lk_cache = {}
    connector._rk_lk_seen = set()
    connector._rk_ssd_seg = {}
    connector._rk_step_no = 0
    connector._requests_need_load = {}
    connector.chunked_prefill = {}
    connector._producer_decode_addresses = {
        "req": "127.0.0.1:22001"
    }
    new_req = SimpleNamespace(
        req_id="req",
        prompt_token_ids=list(range(135)),
        block_ids=([41, 42], ),
        num_computed_tokens=0,
    )
    cached = SimpleNamespace(req_ids=[], num_computed_tokens=[],
                             new_block_ids=[], resumed_from_preemption=[])
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[new_req],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"req": 135},
    )

    metadata = connector.build_connector_meta(scheduler_output)

    assert len(metadata.requests) == 1
    assert metadata.requests[0].remote_decode_address == "127.0.0.1:22001"


def test_chunked_producer_metadata_keeps_decode_address_until_final_chunk():
    connector = P2pNcclConnector.__new__(P2pNcclConnector)
    connector._block_size = 128
    connector.is_producer = True
    connector.direct_block_mode = True
    connector._round_kv_enabled = False
    connector._phase2_admission_gate = False
    connector._pending_arena_sink = {}
    connector._ph2_promote_q = []
    connector._shadow_tiering_experiment = False
    connector._shadow_promote_q = []
    connector._pending_finish_jobs = set()
    connector._rk_lk_cache = {}
    connector._rk_lk_seen = set()
    connector._rk_ssd_seg = {}
    connector._rk_step_no = 0
    connector._requests_need_load = {}
    connector.chunked_prefill = {}
    connector._producer_decode_addresses = {
        "req": "127.0.0.1:22001"
    }

    first = SimpleNamespace(
        req_id="req",
        prompt_token_ids=list(range(135)),
        block_ids=([41], ),
        num_computed_tokens=0,
    )
    empty_cached = SimpleNamespace(req_ids=[], num_computed_tokens=[],
                                   new_block_ids=[],
                                   resumed_from_preemption=[])
    first_output = SimpleNamespace(
        scheduled_new_reqs=[first],
        scheduled_cached_reqs=empty_cached,
        num_scheduled_tokens={"req": 64},
    )
    first_metadata = connector.build_connector_meta(first_output)
    assert first_metadata.requests == []
    assert "req" in connector.chunked_prefill

    final_cached = SimpleNamespace(
        req_ids=["req"],
        num_computed_tokens=[64],
        new_block_ids=[[[42]]],
        resumed_from_preemption=[False],
    )
    final_output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=final_cached,
        num_scheduled_tokens={"req": 71},
    )
    final_metadata = connector.build_connector_meta(final_output)

    assert len(final_metadata.requests) == 1
    assert final_metadata.requests[0].remote_decode_address == (
        "127.0.0.1:22001")
    assert "req" not in connector.chunked_prefill
