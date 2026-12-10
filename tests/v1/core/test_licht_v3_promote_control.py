import itertools
import queue
import threading
import time

from vllm.v1.core.sched.licht_v3.round_kv_store import RoundKVStore


def _bare_store() -> RoundKVStore:
    store = object.__new__(RoundKVStore)
    store._promote_queue_depth = 4
    store._shadow_promote_high_reserve = 1
    store._shadow_promote_chunk_blocks = 32
    store._promote_q = queue.PriorityQueue(maxsize=4)
    store._promote_seq = itertools.count()
    store._promote_enqueue_tls = threading.local()
    store._promote_tls = threading.local()
    store._formal_landing_state_lock = threading.Lock()
    store._formal_landing_waiters = 0
    store._cpu_landing_reserve_slots = 0
    store._cpu_landing_reserve_frac = 0.0
    store._shadow_manifest_survival_slots = 0
    store._shadow_manifest_survival_frac = 0.25
    store._shadow_trace_intents = False
    store._shadow_trace_lifecycle_verbose = False
    store._shadow_cpu_pin_enabled = False
    store._shadow_cpu_pin_max_frac = 0.15
    store._shadow_cpu_pin_grace_s = 1.0
    store._shadow_cpu_pin_lock = threading.Lock()
    store._shadow_cpu_pins = []
    store._shadow_cpu_pinned_blocks = 0
    store._shadow_cpu_pin_stats = {
        "pinned": 0, "expired": 0, "reclaimed": 0, "pin_failed": 0,
        "budget_drop": 0, "renewed": 0, "handed_off": 0,
    }
    store._shadow_promote_lock = threading.Lock()
    store._shadow_exact_rounds = {}
    store._shadow_exact_pending_tasks = 0
    store._shadow_exact_prepare_timeout_s = 0.05
    store._shadow_exact_retry_window_s = 0.05
    store._shadow_exact_evict_budget_ms = 2.0
    store._shadow_formal_lru_grace_s = 0.01
    store._shadow_formal_evict_budget_ms = 5.0
    store._shadow_store_prepare_timeout_s = 0.25
    store._shadow_tiering_experiment = False
    return store


def test_n1_cpu_pin_expires_and_formal_reclaim_is_revocable():
    store = _bare_store()
    store._shadow_cpu_pin_enabled = True
    store._shadow_cpu_pin_max_frac = 0.5
    released = []

    class Allocator:
        num_slots = 10

    class Handle:
        def __init__(self, count):
            self.count = count

        def release(self):
            released.append(self.count)

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def load_pin_explicit(slot_gen, _dst):
            return Handle(len(slot_gen))

    store._lru_store = FakeLru()
    now = time.time()
    assert store._pin_shadow_cpu_result(
        "manifest", 1, [(1, 1), (2, 1)], now - 2.0, "MANIFEST")
    assert store._pin_shadow_cpu_result(
        "hash", 1, [(3, 1), (4, 1)], now + 10.0, "HASH")
    assert store._shadow_cpu_pinned_blocks == 4

    # The expired MANIFEST lease releases automatically.
    assert store._expire_shadow_cpu_pins(now + 2.0) == 2
    assert released == [2]
    assert store._shadow_cpu_pinned_blocks == 2

    # Formal capacity can revoke a still-live HASH lease; shadow pins never
    # force foreground to wait for their deadline.
    assert store._reclaim_shadow_cpu_pins(1) == 2
    assert released == [2, 2]
    assert store._shadow_cpu_pinned_blocks == 0


def test_large_exact_pin_is_chunked_for_bounded_reclaim():
    store = _bare_store()
    store._shadow_cpu_pin_enabled = True
    store._shadow_cpu_pin_max_frac = 1.0
    released = []

    class Allocator:
        num_slots = 100

    class Handle:
        def __init__(self, count):
            self.count = count

        def release(self):
            released.append(self.count)

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def load_pin_explicit(slot_gen, _dst):
            return Handle(len(slot_gen))

    store._lru_store = FakeLru()
    pairs = [(slot, 1) for slot in range(70)]
    assert store._pin_shadow_cpu_result(
        "hash", 1, pairs, time.time() + 10.0, "HASH")
    assert [entry["blocks"] for entry in store._shadow_cpu_pins] == [32, 32, 6]

    assert store._reclaim_shadow_cpu_pins(
        1, allowed_sources={"HASH"}) == 32
    assert released == [32]
    assert store._shadow_cpu_pinned_blocks == 38
    assert store._shadow_cpu_pin_stats["reclaim_requested"] == 1
    assert store._shadow_cpu_pin_stats["reclaim_overshoot"] == 31
    assert store._shadow_cpu_pin_stats["reclaim_entries"] == 1


def _install_test_pin(store, source, blocks, released):
    class Handle:
        def release(self):
            released.append(source)

    store._shadow_cpu_pins.append({
        "job_id": source.lower(), "agent_round": 1,
        "source": source, "deadline": time.time() + 10.0,
        "blocks": blocks, "handle": Handle(), "slot_keys": frozenset(),
    })
    store._shadow_cpu_pinned_blocks += blocks


def test_formal_landing_evicts_unpinned_lru_before_reclaiming_pins():
    store = _bare_store()
    store._shadow_tiering_experiment = True
    released = []
    _install_test_pin(store, "HASH", 2, released)

    class Allocator:
        num_slots = 10

        @staticmethod
        def count_free_accurate():
            return 0

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def ensure_free_slots(_need, **_kwargs):
            return True

    store._lru_store = FakeLru()
    assert store._ensure_cpu_landing_space(1, "formal", "ssd_promote")
    assert released == []
    assert store._shadow_cpu_pinned_blocks == 2
    assert store._shadow_intent_stats["formal_lru_first_ok"] == 1


def test_formal_landing_reclaims_manifest_before_exact_hash():
    store = _bare_store()
    store._shadow_tiering_experiment = True
    released = []
    _install_test_pin(store, "MANIFEST", 2, released)
    _install_test_pin(store, "HASH", 2, released)
    outcomes = iter([False, True])

    class Allocator:
        num_slots = 10

        @staticmethod
        def count_free_accurate():
            return 0

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def ensure_free_slots(_need, **_kwargs):
            return next(outcomes)

    store._lru_store = FakeLru()
    assert store._ensure_cpu_landing_space(1, "formal", "store_staged_direct")
    assert released == ["MANIFEST"]
    assert store._shadow_cpu_pinned_blocks == 2
    assert store._shadow_cpu_pin_stats["reclaimed_manifest"] == 2
    assert store._shadow_cpu_pin_stats.get("reclaimed_hash", 0) == 0


def test_formal_landing_reclaims_hash_only_as_liveness_fallback():
    store = _bare_store()
    store._shadow_tiering_experiment = True
    released = []
    _install_test_pin(store, "HASH", 2, released)
    outcomes = iter([False, False, True])

    class Allocator:
        num_slots = 10

        @staticmethod
        def count_free_accurate():
            return 0

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def ensure_free_slots(_need, **_kwargs):
            return next(outcomes)

    store._lru_store = FakeLru()
    assert store._ensure_cpu_landing_space(1, "formal", "ssd_promote")
    assert released == ["HASH"]
    assert store._shadow_cpu_pinned_blocks == 0
    assert store._shadow_cpu_pin_stats["reclaimed_hash"] == 2
    assert store._shadow_intent_stats[
        "formal_hash_emergency_reclaim_blocks"] == 2


def test_n1_cpu_pin_budget_rejects_before_transfer():
    store = _bare_store()
    store._shadow_cpu_pin_enabled = True
    store._shadow_cpu_pin_max_frac = 0.2

    class Allocator:
        num_slots = 10

    class FakeLru:
        _allocator = Allocator()

    store._lru_store = FakeLru()
    store._shadow_cpu_pinned_blocks = 2
    assert not store._shadow_cpu_pin_capacity_available(1)
    assert store._shadow_cpu_pin_stats["budget_drop"] == 1


def test_exact_pin_is_renewed_by_next_step_and_handed_to_formal_load():
    store = _bare_store()
    store._shadow_cpu_pin_enabled = True
    store._shadow_cpu_pin_max_frac = 0.5
    store._shadow_tiering_experiment = True
    released = []

    class Allocator:
        num_slots = 10

    class Handle:
        def release(self):
            released.append(True)

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def load_pin_explicit(_slot_gen, _dst):
            return Handle()

    store._lru_store = FakeLru()
    store.ssd_promote_active = lambda: True
    now = time.time()
    assert store._pin_shadow_cpu_result(
        "job", 3, [(1, 1), (2, 1)], now + 1.0, "HASH")
    old_deadline = store._shadow_cpu_pins[0]["deadline"]
    store._shadow_exact_rounds[("job", 3)] = old_deadline

    # A fresh Stage-2 N+1 replay may only have MANIFEST metadata, but it must
    # renew the already exact pin instead of queueing duplicate manifest I/O.
    assert store.enqueue_job_ssd_promote(
        "job", 2, agent_round=3, predicted_need_ts=now + 5.0)
    assert store._promote_enqueue_tls.last_reason == "EXACT_SUPERSEDED"
    assert store._shadow_cpu_pins[0]["deadline"] > old_deadline
    assert store._shadow_cpu_pin_stats["renewed"] == 2

    # The connector calls this only after formal load_batch_pin succeeded.
    assert store.release_shadow_cpu_pins("job", 3) == 2
    assert released == [True]
    assert store._shadow_cpu_pinned_blocks == 0
    assert store._shadow_cpu_pin_stats["handed_off"] == 2
    assert ("job", 3) not in store._shadow_exact_rounds


def test_exact_hint_pins_existing_cpu_prefix_without_duplicate_handles():
    store = _bare_store()
    store._shadow_cpu_pin_enabled = True
    store._shadow_cpu_pin_max_frac = 0.5
    store._shadow_tiering_experiment = True
    handles = []

    class Allocator:
        num_slots = 10

    class Handle:
        def release(self):
            pass

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def resolve_range_hashed(hashes, start):
            assert start == 0
            return len(hashes), [(1, 7), (2, 8)]

        @staticmethod
        def load_pin_explicit(slot_gen, _dst):
            handles.append(tuple(slot_gen))
            return Handle()

    store._lru_store = FakeLru()
    store._ssd_lookup_store = object()
    store._ensure_lookup_store = lambda: None
    store._ensure_ssd_lookup_store = lambda: None
    store.ssd_promote_active = lambda: True
    deadline = time.time() + 5.0

    assert store.enqueue_hashed_ssd_promote(
        "job", [11, 22], agent_round=4, predicted_need_ts=deadline)
    assert store.enqueue_hashed_ssd_promote(
        "job", [11, 22], agent_round=4,
        predicted_need_ts=deadline + 5.0)
    assert handles == [((1, 7), (2, 8))]
    assert store._shadow_cpu_pinned_blocks == 2
    assert store._shadow_cpu_pin_stats["renewed"] == 2


def test_manifest_queue_keeps_capacity_for_exact_hashes():
    store = _bare_store()
    assert store._put_promote("manifest-1", priority=10)
    assert store._put_promote("manifest-2", priority=10)
    assert store._put_promote("manifest-3", priority=10)
    assert not store._put_promote("manifest-4", priority=10)
    assert store._promote_enqueue_tls.last_reason == "LOW_PRIORITY_THROTTLED"
    assert store._put_promote("hash", priority=1)

    priority, _seq, item = store._promote_q.get_nowait()
    assert priority == 1
    assert item == "hash"


def test_speculative_promote_does_not_wait_for_cpu_space():
    store = _bare_store()
    store._ssd_tier = object()

    class FakeLru:
        @staticmethod
        def count_missing_hashes(_hashes):
            return 2

    store._lru_store = FakeLru()
    store._promote_stop = False
    store._landing_op_lock = threading.Lock()
    store._shadow_promote_space_timeout_s = 0.01
    store._ssd_promote_blocking = True
    store._ssd_promote_retry_s = 0.05
    store._ssd_promote_warn_s = 1.0
    store._promote_tls = threading.local()
    store._stat_promote_ms = 0.0
    calls = []

    def no_space(*args, **kwargs):
        calls.append((args, kwargs))
        return False

    store._ensure_cpu_landing_space = no_space
    records = [(1, 1, 101), (2, 1, 102)]
    assert store.promote_from_ssd(
        "job", 0, records, clear_inflight=False,
        speculative=True) is None
    assert len(calls) == 1
    assert calls[0][1]["preserve_reserve"] is True
    assert store._promote_tls.last_reason == "cpu_pressure"


def test_exact_hash_promote_evicts_for_mandatory_space_only():
    store = _bare_store()
    store._ssd_tier = object()

    class FakeLru:
        @staticmethod
        def count_missing_hashes(_hashes):
            return 2

    store._lru_store = FakeLru()
    store._promote_stop = False
    store._landing_op_lock = threading.Lock()
    store._shadow_promote_space_timeout_s = 0.01
    store._ssd_promote_blocking = True
    store._ssd_promote_retry_s = 0.05
    store._ssd_promote_warn_s = 1.0
    store._stat_promote_ms = 0.0
    captured = []

    def no_space(*args, **kwargs):
        captured.append((args, kwargs))
        return False

    store._ensure_cpu_landing_space = no_space
    records = [(1, 1, 101), (2, 1, 102)]
    assert store.promote_from_ssd(
        "job", 0, records, clear_inflight=False, speculative=True,
        speculative_source="HASH") is None
    assert len(captured) == 1
    assert captured[0][1]["preserve_reserve"] is False
    assert captured[0][1]["reclaim_shadow_pins"] is False
    assert captured[0][1]["evict_budget_ms"] == 2.0


def test_exact_hash_prepares_capacity_without_reclaiming_prediction_pins():
    store = _bare_store()
    captured = []

    class FakeLru:
        @staticmethod
        def count_missing_hashes(_hashes):
            return 3

    store._lru_store = FakeLru()

    def ensure(*args, **kwargs):
        captured.append((args, kwargs))
        return True

    store._ensure_cpu_landing_space = ensure
    ranges = [[0, [(1, 1, 101), (2, 1, 102), (3, 1, 103)]]]
    assert store._prepare_shadow_exact_capacity(
        "job", ranges, time.time() + 1.0)
    assert captured[0][0][:3] == (3, "job", "shadow_exact_prepare")
    assert captured[0][1]["preserve_reserve"] is False
    assert captured[0][1]["reclaim_shadow_pins"] is False
    assert captured[0][1]["evict_budget_ms"] == 2.0
    assert store._shadow_intent_stats["hash_prepare_blocks"] == 3
    assert store._shadow_intent_stats["hash_prepare_ok"] == 1


def test_manifest_promote_does_not_evict_into_survival_reserve():
    store = _bare_store()

    class Allocator:
        num_slots = 100

        @staticmethod
        def count_free_accurate():
            return 26

    class FakeLru:
        _allocator = Allocator()
        _bg_high = 20

        @staticmethod
        def count_missing_hashes(_hashes):
            return 2

    class FakeTier:
        def __init__(self):
            self.calls = 0

        def promote_inc(self, *_args, **_kwargs):
            self.calls += 1
            return [(1, 1), (2, 1)]

    store._lru_store = FakeLru()
    store._ssd_tier = FakeTier()
    store._promote_stop = False
    store._landing_op_lock = threading.Lock()
    store._shadow_promote_space_timeout_s = 0.01
    store._ssd_promote_blocking = True
    store._ssd_promote_retry_s = 0.05
    store._ssd_promote_warn_s = 1.0
    store._stat_promote_ms = 0.0
    store._stat_promote_ok = 0
    store._stat_promote_fail = 0
    store._stat_promote_blocks = 0
    store._ensure_cpu_landing_space = lambda *_args, **_kwargs: True

    records = [(1, 1, 101), (2, 1, 102)]
    # 25-slot survival reserve + 2 misses requires 27 free slots. MANIFEST
    # must drop without evicting existing CPU KV to make room.
    assert store.promote_from_ssd(
        "job", 0, records, clear_inflight=False, speculative=True,
        speculative_source="MANIFEST") is None
    assert store._promote_tls.last_reason == "survival_pressure"
    assert store._ssd_tier.calls == 0

    # Exact proxy HASH work keeps the existing policy under the same state.
    assert store.promote_from_ssd(
        "job", 0, records, clear_inflight=False, speculative=True,
        speculative_source="HASH") == [(1, 1), (2, 1)]
    assert store._ssd_tier.calls == 1


def test_speculative_landing_space_treats_reserve_as_mandatory():
    store = _bare_store()
    captured = {}

    class Allocator:
        num_slots = 100

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def ensure_free_slots(need, **kwargs):
            captured["need"] = need
            captured.update(kwargs)
            return True

    store._lru_store = FakeLru()
    store._landing_reserve_slots = lambda: 10
    assert store._ensure_cpu_landing_space(
        4, "job", "ssd_promote", timeout_s=0.01,
        preserve_reserve=True)
    assert captured["need"] == 14
    assert captured["soft_target"] == 14


def test_speculative_landing_yields_to_formal_waiter():
    store = _bare_store()
    store._landing_op_lock = threading.Lock()
    store._shadow_promote_space_timeout_s = 0.01
    store._formal_landing_waiters = 1

    assert not store._acquire_landing_op(speculative=True)
    assert not store._landing_op_lock.locked()

    store._formal_landing_waiters = 0
    assert store._acquire_landing_op(speculative=True)
    assert store._landing_op_lock.locked()
    store._landing_op_lock.release()


def test_shadow_prefetch_effectiveness_uses_actual_prompt_and_load_range():
    store = _bare_store()
    store._shadow_prefetch_lock = threading.Lock()
    store._shadow_prefetch_records = {
        ("job", 3): {
            "blocks": {0: 11, 1: 22, 2: 33},
            "deadline": time.time() + 1.0,
            "sources": {"MANIFEST"},
        }
    }
    store._shadow_prefetch_stats = {
        "read_blocks": 3,
        "matched_prompt_blocks": 0,
        "consumed_blocks": 0,
        "evicted_before_admit_blocks": 0,
        "not_required_blocks": 0,
        "mismatched_blocks": 0,
        "expired_blocks": 0,
    }
    store._shadow_prefetch_expire_grace_s = 10.0
    store._shadow_prefetch_last_log_ts = 0.0
    store._shadow_trace_intents = False

    class FakeLru:
        @staticmethod
        def missing_hash_mask(hashes):
            assert hashes == [22]
            return [False]

    store._lru_store = FakeLru()
    result = store.shadow_prefetch_observe_admit(
        "job", 3, [11, 22, 99], load_start_block=1, load_blocks=1)

    assert result == {
        "prefetched_blocks": 3,
        "matched_prompt_blocks": 2,
        "consumed_blocks": 1,
        "evicted_before_admit_blocks": 0,
        "not_required_blocks": 1,
        "mismatched_blocks": 1,
    }
    assert store._shadow_prefetch_stats["consumed_blocks"] == 1


def test_shadow_prefetch_eviction_is_attributed_once():
    store = _bare_store()
    now = time.time()
    key = ("job", 3)
    store._shadow_tiering_experiment = True
    store._shadow_trace_intents = False
    store._shadow_prefetch_lock = threading.Lock()
    store._shadow_prefetch_expire_grace_s = 10.0
    store._shadow_prefetch_records = {
        key: {
            "blocks": {1: 22},
            "read_meta": {1: {
                "read_ts": now - 0.5,
                "evicted": False,
                "source": "HASH",
            }},
            "deadline": now + 2.0,
            "sources": {"HASH"},
        }
    }
    store._shadow_prefetch_hash_index = {22: {("job", 3, 1)}}
    store._shadow_prefetch_stats = {
        "read_blocks": 1,
        "matched_prompt_blocks": 0,
        "consumed_blocks": 0,
        "evicted_before_admit_blocks": 0,
        "not_required_blocks": 0,
        "mismatched_blocks": 0,
        "expired_blocks": 0,
    }
    store._shadow_prefetch_evict_stats = {
        "blocks": 0,
        "age_ms_sum": 0.0,
        "age_ms_min": None,
        "age_ms_max": 0.0,
        "need_delta_ms_sum": 0.0,
        "before_need_blocks": 0,
        "after_need_blocks": 0,
        "free_after_sum": 0,
        "free_after_min": None,
        "free_after_max": 0,
        "age_buckets": {},
        "paths": {},
        "sources": {},
    }

    record = [(7, 11, 22)]
    store._shadow_prefetch_observe_evict(record, "lockfree", 123)
    store._shadow_prefetch_observe_evict(record, "lockfree", 124)

    stats = store._shadow_prefetch_evict_stats
    assert stats["blocks"] == 1
    assert stats["before_need_blocks"] == 1
    assert stats["paths"] == {"lockfree": 1}
    assert stats["sources"] == {"HASH": 1}
    assert stats["free_after_min"] == 123
    assert store._shadow_prefetch_records[key]["read_meta"][1]["evicted"]

    store._drop_shadow_prefetch_hash_refs_locked(
        key, store._shadow_prefetch_records.pop(key))
    assert store._shadow_prefetch_hash_index == {}


def test_ssd_capacity_check_includes_landing_reserve():
    store = _bare_store()

    class Allocator:
        @staticmethod
        def count_free_accurate():
            return 11

    class FakeLru:
        _allocator = Allocator()

        @staticmethod
        def count_missing_hashes(_hashes):
            return 2

    store._lru_store = FakeLru()
    store._landing_reserve_slots = lambda: 10
    records = [(1, 1, 101), (2, 1, 102)]

    assert not store.ssd_promote_capacity_available(records)
    assert store.ssd_promote_capacity_available(
        records, preserve_reserve=False)


def test_shadow_range_capacity_is_checked_by_worker_per_chunk():
    store = _bare_store()
    started = []
    store._ensure_promote_worker = lambda: started.append(True)

    assert store._enqueue_shadow_promote_ranges(
        "job", [[0, [(1, 1, 101)]]], {("job", 0, 1)})
    assert started == [True]
    priority, _seq, item = store._promote_q.get_nowait()
    assert priority == 10
    assert item[0] == "shadow_ranges"


def test_exact_queue_accounting_reserves_worker_priority():
    store = _bare_store()
    store._ensure_promote_worker = lambda: None
    ranges = [[0, [(1, 1, 101)]]]
    keys = {("job", 0, 1)}

    assert store._enqueue_shadow_promote_ranges(
        "job", ranges, keys, source="HASH")
    assert store._shadow_exact_pending_tasks == 1
    priority, _seq, item = store._promote_q.get_nowait()
    assert priority == 1
    assert item[-1] == "HASH"

    # A failed exact enqueue must not leave MANIFEST permanently throttled.
    while not store._promote_q.full():
        store._promote_q.put_nowait((0, next(store._promote_seq), "formal"))
    assert not store._enqueue_shadow_promote_ranges(
        "other", ranges, {("other", 0, 1)}, source="HASH")
    assert store._shadow_exact_pending_tasks == 1


def test_shadow_worker_retries_transient_foreground_contention():
    store = _bare_store()
    store._promote_stop = False
    store._shadow_promote_chunk_blocks = 32
    store._shadow_promote_retry_window_s = 0.1
    store._shadow_promote_retry_interval_s = 0.001
    store._shadow_promote_lock = threading.Lock()
    store._shadow_promote_pending = {("job", 0, 1)}
    store._shadow_trace_intents = False
    store._ssd_tier = type("Tier", (), {"_last_promote_timing": {
        "ssd_read_blocks": 1}})()
    marked = []
    cleared = []
    store.ssd_mark_inflight = marked.append
    store.ssd_clear_inflight = cleared.append
    calls = []

    def promote(*_args, **_kwargs):
        calls.append(1)
        store._promote_tls.last_reason = (
            "foreground_busy" if len(calls) == 1 else "")
        return None if len(calls) == 1 else [(1, 1)]

    store.promote_from_ssd = promote
    item = ("shadow_ranges", "job", [[0, [(2, 1, 101)]]],
            {("job", 0, 1)}, 2, time.time() + 1.0, "HASH")
    store._promote_q.put((1, 0, item))
    store._promote_q.put((99, 1, None))

    store._promote_loop()

    assert len(calls) == 2
    assert marked == ["job"]
    assert cleared == ["job"]
    assert not store._shadow_promote_pending


def test_running_manifest_yields_worker_to_queued_exact_hash():
    store = _bare_store()
    store._promote_stop = False
    store._shadow_promote_chunk_blocks = 2
    store._shadow_promote_retry_window_s = 0.1
    store._shadow_promote_retry_interval_s = 0.001
    store._shadow_promote_pending = {("manifest", 0, 4)}
    store._shadow_exact_pending_tasks = 1
    store._shadow_trace_intents = False
    marked = []
    cleared = []
    store.ssd_mark_inflight = marked.append
    store.ssd_clear_inflight = cleared.append
    calls = []
    store.promote_from_ssd = lambda *_args, **_kwargs: calls.append(1)
    records = [(index, 1, 100 + index) for index in range(4)]
    item = ("shadow_ranges", "manifest", [[0, records]],
            {("manifest", 0, 4)}, 2, time.time() + 1.0, "MANIFEST")
    store._promote_q.put((10, 0, item))
    store._promote_q.put((99, 1, None))

    store._promote_loop()

    assert calls == []
    assert marked == ["manifest"]
    assert cleared == ["manifest"]
    assert not store._shadow_promote_pending
