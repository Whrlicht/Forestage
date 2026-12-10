from vllm.v1.core.sched.licht_v3.tiering_intent import (
    StagedPrefix, StagedPrefixRegistry, TieringIntent, decode_intent,
    encode_intent)
from types import SimpleNamespace
import queue
import threading
import time


def _intent(job="job", round_id=2, deadline=20.0):
    return TieringIntent(
        action="DIRECT_TO_PREFILL", job_id=job, agent_round=round_id,
        source_step=10, admit_offset=1, predicted_need_ts=deadline,
        generation=10, fingerprint="abc", prefix_blocks=4)


def _entry(intent, slots, gens, size, released):
    return StagedPrefix(
        intent=intent, slot_ids=tuple(slots), slot_gens=tuple(gens),
        size_bytes=size, payload=object(), release=lambda: released.append(1),
        created_ts=1.0)


def test_intent_round_trip():
    intent = _intent()
    assert decode_intent(encode_intent(intent)) == intent


def test_hash_intent_round_trip():
    intent = TieringIntent(
        action="PROMOTE_HASHES_SSD_TO_CPU", job_id="job", agent_round=2,
        source_step=10, admit_offset=3, predicted_need_ts=20.0,
        generation=10, prefix_blocks=3,
        block_hashes=(11, 22, 33))
    assert decode_intent(encode_intent(intent)) == intent


def test_registry_requires_exact_generation_and_releases_mismatch():
    released = []
    registry = StagedPrefixRegistry(100)
    assert registry.put(_entry(_intent(), [1, 2], [4, 5], 40, released))
    assert registry.consume(job_id="job", agent_round=2,
                            slot_ids=[1, 2], slot_gens=[4, 6],
                            now_ts=10.0) is None
    assert released == [1]
    assert registry.used_bytes == 0


def test_registry_evicts_lru_and_consumes_match():
    released = []
    registry = StagedPrefixRegistry(60)
    registry.put(_entry(_intent("a"), [1], [1], 40, released))
    registry.put(_entry(_intent("b"), [2], [2], 40, released))
    assert released == [1]
    entry = registry.consume(job_id="b", agent_round=2,
                             slot_ids=[2], slot_gens=[2], now_ts=10.0)
    assert entry is not None
    entry.release()
    assert released == [1, 1]


def test_connector_shadow_intent_only_queues_existing_ssd_segment():
    from vllm.distributed.kv_transfer.kv_connector.v1.p2p.\
        p2p_nccl_connector import P2pNcclConnector

    marked = []
    connector = object.__new__(P2pNcclConnector)
    connector._shadow_tiering_experiment = True
    connector.is_producer = True
    connector._round_kv_enabled = True
    connector._round_store_obj = SimpleNamespace(
        ssd_mark_inflight=lambda job: marked.append(job))
    connector._shadow_promote_q = []
    connector._shadow_intent_generation = {}
    connector._rk_lookup_cached = lambda _request: (
        256, 2, None, (1, [(8, 3, 99), (9, 4, 100)]))
    request = SimpleNamespace(
        request_id="req", job_id="job", agent_round=2)
    intent = _intent()
    queued = connector.accept_shadow_intents(
        {intent.key(): intent}, [request])
    assert queued == 1
    assert marked == ["job"]
    assert connector._shadow_promote_q == [
        ("req", "job", 1, [8, 9], [3, 4], [99, 100])]
    # The same generation is idempotent.
    assert connector.accept_shadow_intents(
        {intent.key(): intent}, [request]) == 0


def test_worker_rejects_ssd_promote_beyond_configured_horizon():
    from vllm.distributed.kv_transfer.kv_connector.v1.p2p.\
        p2p_nccl_connector import P2pNcclConnector

    queued = []
    connector = object.__new__(P2pNcclConnector)
    connector._shadow_ssd_promote_horizon = 3
    connector._shadow_trace_worker_hints = False
    connector._round_store_obj = SimpleNamespace(
        enqueue_job_ssd_promote=lambda job, blocks, **kwargs: (
            queued.append((job, blocks, kwargs)) or True))
    base = dict(action="PROMOTE_SSD_TO_CPU", job_id="job", agent_round=2,
                source_step=10, predicted_need_ts=20.0, generation=10,
                prefix_blocks=4)

    connector._accept_worker_intents([
        TieringIntent(admit_offset=4, **base),
        TieringIntent(admit_offset=3, **base),
    ])

    assert len(queued) == 1
    assert queued[0][0:2] == ("job", 4)


def test_sidecar_accepts_prefill_token_ids_without_tokenizer():
    from vllm.v1.core.sched.licht_v3.shadow_sidecar import PredictorSidecar

    sidecar = object.__new__(PredictorSidecar)
    sidecar._tokenizer = None
    sidecar._arrival_tokenize_q = queue.Queue(maxsize=1)
    sidecar.counters = {"tokenize_queued": 0, "tokenize_dropped": 0}
    event = {"kind": "tokenized_arrival", "prompt_token_ids": [1, 2, 3]}

    sidecar._queue_arrival_tokenization(event)

    assert sidecar._arrival_tokenize_q.get_nowait() == event
    assert sidecar.counters["tokenize_queued"] == 1


def test_async_llm_notifies_sidecar_with_existing_prompt_tokens():
    from vllm.v1.engine.async_llm import AsyncLLM

    sent = []

    class Push:
        @staticmethod
        def send_pyobj(value, flags=0):
            sent.append((value, flags))

        @staticmethod
        def close(linger=0):
            pass

    engine = object.__new__(AsyncLLM)
    engine._shadow_token_push = Push()
    engine._shadow_token_ctx = None
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(extra_args={
            "job_id": "job", "trace_replay_assistant_round": 4}),
        arrival_time=12.5,
        prompt_token_ids=[7, 8, 9],
    )

    engine._notify_shadow_tokenized_arrival(request)

    assert len(sent) == 1
    assert sent[0][0]["prompt_token_ids"] == [7, 8, 9]
    assert sent[0][0]["agent_round"] == 4


def test_hint_promotes_job_owned_ssd_records_before_waiting(tmp_path):
    from vllm.v1.core.sched.licht_v3.arena_slot_file import (
        write_slot_file_v2)
    from vllm.v1.core.sched.licht_v3.round_kv_store import RoundKVStore

    first = tmp_path / "0_2.slot"
    second = tmp_path / "2_4.slot"
    write_slot_file_v2(str(first), [(8, 3, 99), (9, 4, 100)])
    write_slot_file_v2(str(second), [(10, 5, 101), (11, 6, 102)])
    queued = []
    marked = []
    store = object.__new__(RoundKVStore)
    store._shadow_tiering_experiment = True
    store._shadow_trace_intents = False
    store._ssd_lookup_store = SimpleNamespace(
        _list_incs=lambda _job: [
            (0, 2, str(first)), (2, 4, str(second))])
    store.ssd_promote_active = lambda: True
    store._ensure_ssd_lookup_store = lambda: None
    store.ssd_mark_inflight = lambda job: marked.append(job)
    store.ssd_clear_inflight = lambda _job: None
    store._enqueue_shadow_promote_ranges = lambda job, ranges, _keys, **_kw: (
        queued.extend((job, start, records) for start, records in ranges)
        or True)

    assert store.enqueue_job_ssd_promote("job", max_blocks=3)
    assert marked == []
    assert queued == [("job", 0, [
        (8, 3, 99), (9, 4, 100), (10, 5, 101)])]


def test_hint_promotes_nonzero_and_discontinuous_ssd_ranges(tmp_path):
    from vllm.v1.core.sched.licht_v3.arena_slot_file import (
        write_slot_file_v2)
    from vllm.v1.core.sched.licht_v3.round_kv_store import RoundKVStore

    first = tmp_path / "17_19.slot"
    second = tmp_path / "23_26.slot"
    write_slot_file_v2(str(first), [(8, 3, 99), (9, 4, 100)])
    write_slot_file_v2(
        str(second), [(10, 5, 101), (11, 6, 102), (12, 7, 103)])
    queued = []
    store = object.__new__(RoundKVStore)
    store._shadow_tiering_experiment = True
    store._shadow_trace_intents = False
    store._ssd_lookup_store = SimpleNamespace(
        _list_incs=lambda _job: [
            (17, 19, str(first)), (23, 26, str(second))])
    store.ssd_promote_active = lambda: True
    store._ensure_ssd_lookup_store = lambda: None
    store.ssd_mark_inflight = lambda _job: None
    store.ssd_clear_inflight = lambda _job: None
    store._enqueue_shadow_promote_ranges = lambda job, ranges, _keys, **_kw: (
        queued.extend((job, start, records) for start, records in ranges)
        or True)

    # max_blocks is an absolute historical-prefix end, not a record count.
    assert store.enqueue_job_ssd_promote("job", max_blocks=25)
    assert queued == [
        ("job", 17, [(8, 3, 99), (9, 4, 100)]),
        ("job", 23, [(10, 5, 101), (11, 6, 102)]),
    ]


def test_hint_canonicalizes_overlapping_snapshots_to_latest_records(
        tmp_path):
    import os
    from vllm.v1.core.sched.licht_v3.arena_slot_file import (
        write_slot_file_v2)
    from vllm.v1.core.sched.licht_v3.round_kv_store import RoundKVStore

    old = tmp_path / "0_4.slot"
    tail = tmp_path / "2_5.slot"
    uncommitted = tmp_path / "4_7.slot"
    write_slot_file_v2(str(old), [
        (1, 1, 10), (2, 1, 11), (3, 1, 12), (4, 1, 13)])
    write_slot_file_v2(str(tail), [
        (5, 2, 22), (6, 2, 23), (7, 2, 24)])
    write_slot_file_v2(str(uncommitted), [
        (8, 3, 34), (9, 3, 35), (10, 3, 36)])
    os.utime(old, ns=(1, 1))
    os.utime(tail, ns=(2, 2))
    os.utime(uncommitted, ns=(3, 3))

    store = object.__new__(RoundKVStore)
    store._ssd_lookup_store = SimpleNamespace(
        _list_incs=lambda _job: [
            (0, 4, str(old)), (2, 5, str(tail)),
            (4, 7, str(uncommitted))],
        _read_manifest=lambda _job: {"total_blocks": 5})

    assert store._canonical_shadow_ssd_ranges("job", 0) == [[0, [
        (1, 1, 10), (2, 1, 11), (5, 2, 22), (6, 2, 23),
        (7, 2, 24),
    ]]]


def test_hint_filters_cpu_resident_hashes_into_missing_ranges():
    from vllm.v1.core.sched.licht_v3.round_kv_store import RoundKVStore

    store = object.__new__(RoundKVStore)
    store._lru_store = SimpleNamespace(
        missing_hash_mask=lambda _hashes: [False, True, True, False, True])
    ranges = [[10, [
        (1, 1, 10), (2, 1, 11), (3, 1, 12), (4, 1, 13),
        (5, 1, 14),
    ]]]
    assert store._missing_shadow_ssd_ranges(ranges) == [
        [11, [(2, 1, 11), (3, 1, 12)]],
        [14, [(5, 1, 14)]],
    ]


def test_proxy_duplicate_does_not_publish_second_ssd_intent():
    from vllm.v1.core.sched.licht_v3.shadow_sidecar import PredictorSidecar

    records = []
    sidecar = object.__new__(PredictorSidecar)
    sidecar.shadow = SimpleNamespace(tiering_experiment=True)
    sidecar._proxy_ssd_intents = {("job", 3): 10.0}
    sidecar._write = records.append
    sidecar._on_arrival_hint({"job_id": "job", "agent_round": 3})

    assert records == [{
        "kind": "ssd_promote_intent", "ts": records[0]["ts"],
        "source": "proxy_arrival", "traj_id": "job", "agent_round": 3,
        "published": False, "skip_reason": "PROXY_DEDUP",
    }]


def test_proxy_defers_manifest_when_exact_tokenization_is_queued():
    from vllm.v1.core.sched.licht_v3.shadow_sidecar import PredictorSidecar

    published = []
    records = []
    pending = SimpleNamespace(curr_prompt_tokens=1024, n_output=128)
    shadow = SimpleNamespace(
        tiering_experiment=True, sim_step=10, block_size=128,
        pendings={("job", 3): pending},
        on_arrival_hint=lambda *_args: {
            "steps_until_eligible": 1, "admit_offset": 1},
        _predicted_current_step_duration=lambda: 4.0,
        predicted_step_end_ts=lambda: time.time() + 4.0)
    sidecar = object.__new__(PredictorSidecar)
    sidecar.shadow = shadow
    sidecar._proxy_ssd_intents = {}
    sidecar._tokenized_prefetch_enabled = True
    sidecar._token_state_lock = threading.Lock()
    sidecar._tokenize_manifest_fallbacks = {}
    sidecar._queue_arrival_tokenization = lambda _event: True
    sidecar._publish_intents = lambda intents: (
        published.extend(intents) or True)
    sidecar._write = records.append

    sidecar._on_arrival_hint({"job_id": "job", "agent_round": 3})

    assert published == []
    assert records[-1]["deferred_to_hash"] is True
    assert records[-1]["published"] is False


def test_proxy_tokenizer_uses_chat_template_and_block_aligned_lcp():
    from vllm.v1.core.sched.licht_v3.shadow_sidecar import PredictorSidecar

    calls = []
    sidecar = object.__new__(PredictorSidecar)
    sidecar._tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: (
            calls.append((messages, kwargs)) or [1, 2, 3]))
    tokens = sidecar._tokenize_chat_payload({
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function"}],
    })
    assert tokens == [1, 2, 3]
    assert calls[0][1]["tokenize"] is True
    assert calls[0][1]["add_generation_prompt"] is True
    assert calls[0][1]["tools"] == [{"type": "function"}]
    assert sidecar._block_aligned_lcp(
        list(range(300)), list(range(257)) + [999], 128) == 256


def test_stage2_n1_reuses_deferred_exact_prompt_hashes(monkeypatch):
    from vllm.v1.core.sched.licht_v3 import shadow_sidecar as sidecar_module
    from vllm.v1.core.sched.licht_v3.shadow_sidecar import PredictorSidecar

    request = SimpleNamespace(
        request_id="req", traj_id="job", agent_round=3,
        hit_length=384)
    event = SimpleNamespace(
        step_id=12, admitted=[], waiting_now=[request],
        sec_per_step_recent=4.0, step_wall_ts=time.time(), block_size=128)
    shadow = SimpleNamespace(
        tiering_experiment=True, pendings={},
        on_step_event=lambda _event: None,
        predict_waiting_horizons=lambda max_steps: {
            "req": {
                "first_eligible_step": 13,
                "admit_offset": 1,
                "admit_next_eligible_step": True,
                "admit_within_5_eligible_steps": True,
                "horizon_complete": True,
            }},
        _predicted_current_step_duration=lambda: 4.0)
    published = []
    records = []
    sidecar = object.__new__(PredictorSidecar)
    sidecar.snapshot_log = None
    sidecar.shadow = shadow
    sidecar.stage2_predictions = {}
    sidecar._token_state_lock = threading.Lock()
    sidecar._prompt_hashes = {("job", 3): (11, 22, 33)}
    sidecar._admitted_rounds = {}
    sidecar._proxy_ssd_intents = {}
    sidecar._device_staging_enabled = False
    sidecar._write = records.append
    sidecar._publish_intents = lambda intents: (
        published.extend(intents) or True)
    monkeypatch.setattr(sidecar_module, "decode_step_event",
                        lambda _encoded: event)

    sidecar._on_step_event(b"event")

    assert len(published) == 1
    assert published[0].action == "PROMOTE_HASHES_SSD_TO_CPU"
    assert published[0].admit_offset == 1
    assert published[0].block_hashes == (11, 22, 33)
    assert records[-1]["exact_hashes_available"] is True


def test_stage2_round_zero_does_not_pin_cross_round_hashes(monkeypatch):
    from vllm.v1.core.sched.licht_v3 import shadow_sidecar as sidecar_module
    from vllm.v1.core.sched.licht_v3.shadow_sidecar import PredictorSidecar

    request = SimpleNamespace(
        request_id="req", traj_id="job", agent_round=0,
        hit_length=384)
    event = SimpleNamespace(
        step_id=12, admitted=[], waiting_now=[request],
        sec_per_step_recent=4.0, step_wall_ts=time.time(), block_size=128)
    shadow = SimpleNamespace(
        tiering_experiment=True, pendings={},
        on_step_event=lambda _event: None,
        predict_waiting_horizons=lambda max_steps: {
            "req": {
                "first_eligible_step": 13, "admit_offset": 1,
                "admit_next_eligible_step": True,
                "admit_within_5_eligible_steps": True,
                "horizon_complete": True,
            }},
        _predicted_current_step_duration=lambda: 4.0)
    published = []
    records = []
    sidecar = object.__new__(PredictorSidecar)
    sidecar.snapshot_log = None
    sidecar.shadow = shadow
    sidecar.stage2_predictions = {}
    sidecar._token_state_lock = threading.Lock()
    sidecar._prompt_hashes = {("job", 0): (11, 22, 33)}
    sidecar._admitted_rounds = {}
    sidecar._proxy_ssd_intents = {}
    sidecar._device_staging_enabled = False
    sidecar._write = records.append
    sidecar._publish_intents = lambda intents: (
        published.extend(intents) or True)
    monkeypatch.setattr(sidecar_module, "decode_step_event",
                        lambda _encoded: event)

    sidecar._on_step_event(b"event")

    assert len(published) == 1
    assert published[0].action == "PROMOTE_SSD_TO_CPU"
    assert published[0].block_hashes == ()
    assert records[-1]["exact_hashes_available"] is False
