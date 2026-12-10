from __future__ import annotations

import pytest
from dataclasses import replace
import os
from types import SimpleNamespace

from vllm.v1.core.sched.licht_v3.decode_manager import LichtV3DecodeManager
from vllm.v1.core.sched.licht_v3.shadow_scheduler import (
    ShadowScheduler, _SimRunning, _SimWaiting)
from vllm.v1.core.sched.licht_v3.step_event import ReqSnapshot, StepEvent


def _event(*, step: int = 10, wall: float = 100.0,
           waiting: list[ReqSnapshot] | None = None) -> StepEvent:
    return StepEvent(
        step_id=step,
        step_wall_ts=wall,
        sec_per_step_recent=0.1,
        waiting_now=waiting or [],
        max_num_seqs=256,
        max_num_batched_tokens=167168,
        block_size=128,
        total_kv_blocks=1321,
        current_free_blocks=1321,
        future_free=[1321] * 301,
        future_alloc=[0] * 301,
        lichtv2_horizon_n=300,
        chunk_size_tokens=512,
        max_alloc_per_step_blocks=1306,
        long_tail_headroom_blocks=33,
        sched_scheme="longcap_fcfs",
        longcap_order="short",
        long_c=5120,
        long_theta=0.3,
        long_theta_relax=True,
        long_theta_relax_cap=1.0,
        long_reservation=True,
        longcap_footprint=True,
        dynamic_mode="C",
        dynamic_brb=17.955,
        dynamic_floor=256,
        dynamic_kmax=16,
        dynamic_alignment=128,
    )


def _shadow(tmp_path, monkeypatch) -> ShadowScheduler:
    if "LICHT_V3_STAGE1_ARRIVAL_MARGIN_S" not in os.environ:
        monkeypatch.setenv("LICHT_V3_STAGE1_ARRIVAL_MARGIN_S", "0")
    monkeypatch.setenv("LICHT_V3_SHADOW_PRED_LOG",
                       str(tmp_path / "pred.jsonl"))
    monkeypatch.setenv("LICHT_V3_STEP_TIME_LOG",
                       str(tmp_path / "step.jsonl"))
    shadow = ShadowScheduler(sub_addr="")
    shadow.on_step_event(_event())
    return shadow


def test_stage1_requires_p50_eta_before_next_schedule(tmp_path,
                                                       monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        # Keep the synthetic forward active in wall-clock time.
        shadow.step_wall_ts = __import__("time").time()
        result = shadow.on_decode_finish(
            traj_id="agent", agent_round_curr=0,
            decode_finish_ts=shadow.step_wall_ts,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=0.2,
            t_tool_p95_s=1.0, bucket="bash")
        assert result == 2
    finally:
        shadow.shutdown()


def test_stage1_injects_eligible_tool_with_historical_hit(tmp_path,
                                                           monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        shadow.step_wall_ts = __import__("time").time()
        result = shadow.on_decode_finish(
            traj_id="agent", agent_round_curr=0,
            decode_finish_ts=shadow.step_wall_ts,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=0.05,
            t_tool_p95_s=1.0, bucket="bash")
        pending = shadow.pendings[("agent", 1)]
        assert result == 1
        assert pending.est_num_tokens == 1300
    finally:
        shadow.shutdown()


def test_stage1_idle_prefill_ignores_stale_step_deadline(tmp_path,
                                                         monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        result = shadow.on_decode_finish(
            traj_id="idle", agent_round_curr=0, decode_finish_ts=100.0,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=10.0,
            t_tool_p95_s=20.0, bucket="bash")
        assert result == 1
    finally:
        shadow.shutdown()


def test_proxy_arrival_hint_refreshes_retained_tool_pending(tmp_path,
                                                            monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        now = __import__("time").time()
        shadow.step_wall_ts = now
        shadow.on_decode_finish(
            traj_id="agent", agent_round_curr=0, decode_finish_ts=now,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=30.0,
            t_tool_p95_s=60.0, bucket="bash")
        detail = shadow.on_arrival_hint("agent", 1, now + 0.01)
        assert detail is not None
        assert detail["admit_within_5_global_steps"] is True
        assert shadow.pendings[("agent", 1)].arrival_hint_ts == now + 0.01
    finally:
        shadow.shutdown()


def test_tokenized_proxy_arrival_registers_exact_ingress_ghost(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        now = __import__("time").time()
        shadow.step_wall_ts = now
        detail = shadow.on_tokenized_arrival(
            "regular-chat", 0, now, num_tokens=4096, hit_tokens=2048)
        pending = shadow.pendings[("regular-chat", 0)]
        assert pending.proxy_num_tokens == 4096
        assert pending.proxy_hit_tokens == 2048
        assert pending.arrival_hint_ts == now
        assert pending.proxy_ingress_only is True
        assert detail["horizon_complete"] is True
    finally:
        shadow.shutdown()


def test_tokenized_proxy_full_hit_is_schedulable(tmp_path, monkeypatch):
    """A fully cached prompt still enters scheduling to produce output."""
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        now = __import__("time").time()
        shadow.step_wall_ts = now
        detail = shadow.on_tokenized_arrival(
            "cached", 0, now, num_tokens=1331, hit_tokens=1331)
        assert detail["admit_next_global_step"] is True
        assert detail["admit_within_5_global_steps"] is True
    finally:
        shadow.shutdown()


def test_sidecar_tiered_hash_probe_counts_partial_tail():
    from vllm.v1.core.sched.licht_v3.shadow_sidecar import PredictorSidecar

    class Store:
        def __init__(self, expected_start, end):
            self.expected_start = expected_start
            self.end = end

        def resolve_range_hashed(self, hashes, start):
            assert start == self.expected_start
            return self.end, [(index, 1, value)
                              for index, value in enumerate(hashes, start)]

    hit, cpu_blocks, ssd_blocks = PredictorSidecar._resolve_tiered_hash_hit(
        [1, 2, 3], valid_tokens=257, block_size=128,
        cpu_store=Store(0, 1), ssd_store=Store(1, 3))
    assert hit == 257
    assert cpu_blocks == 1
    assert ssd_blocks == 2


def test_experimental_pending_survives_until_proxy_hint(tmp_path,
                                                         monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        shadow.on_decode_finish(
            traj_id="agent", agent_round_curr=0, decode_finish_ts=100.0,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=0.1,
            t_tool_p95_s=0.2, bucket="bash")
        shadow.on_step_event(_event(step=11, wall=102.0))
        assert ("agent", 1) in shadow.pendings
    finally:
        shadow.shutdown()


def test_experimental_arrival_margin_moves_first_eligible_step(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    monkeypatch.setenv("LICHT_V3_STAGE1_ARRIVAL_MARGIN_S", "0.65")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        now = __import__("time").time()
        shadow.step_wall_ts = now
        shadow._prev_step_for_time = {
            "emit_ts": now, "pred": 0.1, "pred_base": 0.1,
            "features": {}, "step_id": shadow.sim_step}
        shadow.on_decode_finish(
            traj_id="agent", agent_round_curr=0, decode_finish_ts=now,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=0.01,
            t_tool_p95_s=1.0, bucket="bash")
        pending = shadow.pendings[("agent", 1)]
        assert pending.pred_first_eligible_step >= shadow.sim_step + 6
        assert pending.pred_k_queue_stage1 == 2
    finally:
        shadow.shutdown()


def test_experimental_prefill_final_chunk_releases_before_next_admit(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        done = ReqSnapshot(
            request_id="done", traj_id=None, agent_round=None,
            num_prompt_tokens=512, num_computed_tokens=512,
            hit_length=0, admit_anchor=0, evictable_prefix=0,
            r_remaining=0, last_chunk_tokens=512)
        waiting = ReqSnapshot(
            request_id="next", traj_id=None, agent_round=None,
            num_prompt_tokens=128, arrival_time=101.0,
            arrival_step=11, hit_length=0, evictable_prefix=0)
        evt = replace(
            _event(step=11, wall=101.0, waiting=[waiting]),
            instance_role="prefill", running_now=[done],
            current_free_blocks=0, future_free=[0] * 301)
        shadow.on_step_event(evt)
        assert shadow.predict_waiting_request("next") is True
    finally:
        shadow.shutdown()


def test_experimental_stage2_reports_second_eligible_step(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        running = ReqSnapshot(
            request_id="running", traj_id=None, agent_round=None,
            num_prompt_tokens=128, num_computed_tokens=0,
            hit_length=0, admit_anchor=0, evictable_prefix=0,
            r_remaining=1, last_chunk_tokens=128)
        target = ReqSnapshot(
            request_id="target", traj_id=None, agent_round=None,
            num_prompt_tokens=128, arrival_time=101.0,
            arrival_step=11, hit_length=0, evictable_prefix=0)
        evt = replace(
            _event(step=11, wall=101.0, waiting=[target]),
            instance_role="prefill", running_now=[running],
            max_num_seqs=1, current_free_blocks=1320)
        shadow.on_step_event(evt)
        result = shadow.predict_waiting_horizon("target", max_steps=5)
        assert result is not None
        assert result["admit_offset"] == 2
        assert result["admit_next_eligible_step"] is False
        assert result["admit_within_5_eligible_steps"] is True
        assert result["horizon_complete"] is True
    finally:
        shadow.shutdown()


def test_authoritative_timeline_exposes_next_step_release(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    monkeypatch.setenv(
        "LICHT_V3_REPLAY_AUTHORITATIVE_FIRST_TIMELINE", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        target = ReqSnapshot(
            request_id="target", traj_id=None, agent_round=None,
            num_prompt_tokens=128, arrival_time=100.0,
            arrival_step=10, hit_length=0, evictable_prefix=0)
        event = replace(
            _event(waiting=[target]), instance_role="prefill",
            current_free_blocks=0,
            future_free=[0, 8] + [8] * 299,
            future_alloc=[0] * 301)
        shadow.on_step_event(event)
        result = shadow.predict_waiting_horizon("target", max_steps=5)
        assert result is not None
        assert result["admit_offset"] == 1
    finally:
        shadow.shutdown()


def test_mode_c_zero_chunk_matches_production_degenerate(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "1")
    monkeypatch.setenv("LICHT_V3_REPLAY_EXACT_DEGENERATE", "1")
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        shadow.dynamic_mode = "C"
        shadow.long_c = 128
        shadow.dynamic_kmax = 16
        waiting = _SimWaiting(
            request_id="new", num_tokens=4096, arrival_step=10,
            arrival_ts=100.0, blocks_needed=32, traj_id=None,
            agent_round=None, hit=0)
        assert shadow._candidate_chunk(
            waiting, token_budget=8192, chunk_size=0) == 4096

        running = _SimRunning(
            request_id="running", num_tokens=4096, admit_step=9,
            r_total=16, r_remaining=15, blocks_needed=32,
            computed_tokens=256, admit_anchor=0,
            last_chunk_tokens=512)
        assert shadow._running_chunk(
            running, token_budget=8192, chunk_size=0) == 512
    finally:
        shadow.shutdown()


def test_unarrived_ghosts_are_stage1_only():
    base = dict(
        traj_id="job", agent_round_next=1, decode_finish_ts=100.0,
        est_num_tokens=128, est_eta_step=1, est_tool_time_s=1.0,
        bucket="tool", curr_prompt_tokens=64, n_output=32)
    from vllm.v1.core.sched.licht_v3.shadow_scheduler import Pending
    stage1 = Pending(**base)
    proxy = Pending(**base, arrival_hint_ts=101.0)
    assert ShadowScheduler._include_unarrived_ghosts(stage1) is True
    assert ShadowScheduler._include_unarrived_ghosts(proxy) is False
    assert ShadowScheduler._include_unarrived_ghosts(None) is False


def test_stage2_replaces_agent_estimates_on_real_arrival(tmp_path,
                                                         monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        shadow.on_decode_finish(
            traj_id="agent", agent_round_curr=0, decode_finish_ts=100.0,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=0.05,
            t_tool_p95_s=1.0, bucket="bash")
        real = ReqSnapshot(
            request_id="real-request", traj_id="agent", agent_round=1,
            num_prompt_tokens=1450, arrival_time=100.07,
            arrival_step=11, hit_length=1100, num_computed_tokens=1100,
            evictable_prefix=8)
        shadow.on_step_event(_event(step=11, wall=100.1, waiting=[real]))
        pending = shadow.pendings[("agent", 1)]
        assert pending.request_id == "real-request"
        assert pending.real_num_tokens == 1450
        assert pending.real_arrival_step == 11
        assert pending.real_tool_time_s == pytest.approx(0.1)
    finally:
        shadow.shutdown()


def test_non_tool_waiting_gets_stage2_prediction(tmp_path, monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        real = ReqSnapshot(
            request_id="plain", traj_id=None, agent_round=None,
            num_prompt_tokens=400, arrival_time=100.01,
            arrival_step=10, hit_length=0, num_computed_tokens=0)
        shadow.on_step_event(_event(waiting=[real]))
        assert shadow.predict_waiting_request("plain") is True
    finally:
        shadow.shutdown()


def test_sidecar_send_failure_is_prediction_only():
    class FullSocket:
        def send_pyobj(self, *_args, **_kwargs):
            raise RuntimeError("queue full")

    manager = object.__new__(LichtV3DecodeManager)
    manager._sidecar_push = FullSocket()
    manager.counters = {}
    request = SimpleNamespace(
        request_id="r", job_id="j", traj_id="j", agent_round=0,
        arrival_time=1.0, num_tokens=10, output_token_ids=[1, 2])
    manager._send_round_to_sidecar(request, 2.0)
    assert manager.counters["sidecar_dropped"] == 1


def test_stale_pending_expires_without_periodic_timer(tmp_path, monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        assert shadow._timer_thread is None
        shadow.on_decode_finish(
            traj_id="stale", agent_round_curr=0, decode_finish_ts=100.0,
            curr_prompt_tokens=1000, n_output=100, t_tool_p50_s=0.1,
            t_tool_p95_s=0.2, bucket="bash")
        shadow.on_step_event(_event(step=11, wall=102.0))
        assert ("stale", 1) not in shadow.pendings
        assert shadow.counters["pending_expired"] == 1
    finally:
        shadow.shutdown()


def test_step_time_model_ignores_idle_gap(tmp_path, monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        idle = _event(step=11, wall=101.0)
        idle.num_scheduled_tokens_this_step = 0
        shadow.on_step_event(idle)
        observed = shadow.step_time_model.stats()["n_observed"]
        later = _event(step=12, wall=111.0)
        later.num_scheduled_tokens_this_step = 100
        shadow.on_step_event(later)
        assert shadow.step_time_model.stats()["n_observed"] == observed
    finally:
        shadow.shutdown()


def test_stage2_uses_short_first_then_fcfs(tmp_path, monkeypatch):
    shadow = _shadow(tmp_path, monkeypatch)
    try:
        older_long = ReqSnapshot(
            request_id="long", traj_id=None, agent_round=None,
            num_prompt_tokens=9000, arrival_time=99.0,
            arrival_step=9, hit_length=0, num_computed_tokens=0)
        newer_short = ReqSnapshot(
            request_id="short", traj_id=None, agent_round=None,
            num_prompt_tokens=400, arrival_time=100.0,
            arrival_step=10, hit_length=0, num_computed_tokens=0)
        shadow.on_step_event(_event(waiting=[older_long, newer_short]))
        shadow.max_slots = 1
        assert shadow.predict_waiting_request("short") is True
        assert shadow.predict_waiting_request("long") is False
    finally:
        shadow.shutdown()
