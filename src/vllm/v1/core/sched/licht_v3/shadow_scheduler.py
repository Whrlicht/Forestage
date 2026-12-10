# SPDX-License-Identifier: Apache-2.0
"""ShadowScheduler — decode-side mirror of prefill's scheduler.

Goal
----
Predict per-request K_queue (= scheduler steps between arrival in
prefill waiting and admission to running) in the SAME UNIT prefill
actually measures, with continuous correction as prefill state evolves.

Replaces the per-decode-finish single-pass admit-position approach in
`ProductionStepCountPredictor`.  Differences:

1. Persistent state — single instance, updated incrementally by prefill
   StepEvent messages.
2. Step-driven admit simulator — actually walks step-by-step, models
   running queue progress, releases blocks when running reqs finish.
3. Sees future arrivals — own `pending_arrivals` for in-flight tool
   calls + prefill's `waiting_now` snapshot for everything else.
4. Two-stage correction — Stage 1 estimates at decode-finish, Stage 2
   replaces estimates with real values once prefill receives the
   request and reports it in StepEvent.waiting_now / admitted.

Env vars
--------
* LICHT_V3_USE_SHADOW_SCHED=1     enable
* LICHT_V3_STEP_EVENT_SUB_ADDR    ZMQ sub address (e.g. tcp://10.0.0.1:5559)
* LICHT_V3_SHADOW_PRED_LOG        path for prediction/correction log
* LICHT_V3_DEFAULT_TOOL_RESULT_TOKENS  fallback when bucket median missing
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Optional

from vllm.logger import init_logger

from .online_step_time_predictor import OnlineStepTimePredictor
from .step_event import ReqSnapshot, StepEvent, decode_step_event

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# State dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RunningState:
    """A request mirrored from prefill's RUNNING queue."""
    request_id: str
    num_tokens: int            # total prompt tokens
    admit_step: int
    r_total: int               # full chunks needed (prefill phase only)
    r_remaining: int           # prefill chunks left.  0 ⇒ DECODE phase
                                # (no more chunks, and no scheduler-predictable
                                # release: blocks held until EOS, which we
                                # can't forecast — treat as static).
    blocks_needed: int         # ceil(num_tokens / block_size)
    computed_tokens: int = 0
    admit_anchor: int = 0
    evictable_prefix: int = 0
    last_chunk_tokens: int = 0
    traj_id: Optional[str] = None
    agent_round: Optional[int] = None
    in_decode_phase: bool = False   # True if r_remaining was 0 at mirror time


@dataclass
class WaitingState:
    """A request mirrored from prefill's WAITING queue."""
    request_id: str
    num_tokens: int
    arrival_step: int
    blocks_needed: int
    arrival_ts: float = 0.0
    traj_id: Optional[str] = None
    agent_round: Optional[int] = None
    # Prefix-cache hit on prefill (P5): tokens already cached (incl. KV
    # pushed back by回传) → fewer chunks to compute.  evictable_prefix =
    # the subset of hit blocks in the free queue (consumed at admit).
    # Both come straight from the prefill StepEvent's ReqSnapshot.
    hit_length: int = 0
    evictable_prefix: int = 0


@dataclass
class Pending:
    """A tool call registered locally by on_decode_finish, not yet seen
    by prefill (its next-round request hasn't reached prefill yet)."""
    traj_id: str
    agent_round_next: int      # K+1 — the round whose K_queue we predict
    decode_finish_ts: float
    # Stage-1 estimates
    est_num_tokens: int        # next-round prompt size estimate
    est_eta_step: int          # estimated arrival step on prefill
    est_tool_time_s: float     # T_tool estimate that fed eta
    bucket: str                # T1 bucket — for per-bucket result-token stats
    curr_prompt_tokens: int    # this round's prompt size (constant)
    n_output: int              # this round's assistant output tokens
    # T_tool predictions — p50 drives est_eta_step, p95 is the deadline
    # past which we treat this pending as OVERDUE (likely long-tail
    # mispredict) and stop letting it influence other targets' Stage 1
    # competition.  The pending itself is kept until its own Stage 2
    # fires (when prefill confirms arrival via StepEvent).
    t_tool_p50_s: float = 0.0
    t_tool_p95_s: float = 0.0
    # Proxy has received the real next-round HTTP request, but EngineCore has
    # not necessarily drained it into scheduler.waiting yet.
    arrival_hint_ts: Optional[float] = None
    # Exact proxy-side background tokenization. These refine the prompt size
    # and reusable block-aligned prefix without claiming the request has
    # already entered EngineCore.waiting.
    proxy_num_tokens: Optional[int] = None
    proxy_hit_tokens: Optional[int] = None
    proxy_ingress_only: bool = False
    # Stage-1 prediction (initial)
    pred_k_queue_stage1: Optional[int] = None
    # Stage-2 corrections (filled when prefill actually sees the request)
    real_num_tokens: Optional[int] = None
    real_arrival_step: Optional[int] = None
    real_tool_time_s: Optional[float] = None
    pred_k_queue_stage2: Optional[int] = None
    # Horizon semantics. ``first_eligible_step`` is a global prefill step;
    # offsets are counted from the first schedule call that can actually see
    # the request (1 means admitted in that first eligible call).
    pred_first_eligible_step: Optional[int] = None
    pred_admit_offset_stage1: Optional[int] = None
    pred_admit_offset_stage2: Optional[int] = None
    # Final ground truth (filled on admit)
    real_admit_step: Optional[int] = None
    actual_k_queue: Optional[int] = None
    # Bookkeeping
    request_id: Optional[str] = None    # filled at Stage 2
    # 回传 REMOVED (2026-05-21): no push-back fields on the pending.


# ---------------------------------------------------------------------------
# ShadowScheduler
# ---------------------------------------------------------------------------

class ShadowScheduler:
    """Decode-side mirror of prefill's scheduler + step-driven K_queue
    simulator.  Thread-safe (state mutated only by ZMQ subscriber thread
    and by on_decode_finish; lock guards both).
    """

    _DEFAULT_PRED_LOG = os.path.join(
        os.environ.get("RUN_OUTPUT_DIR", "./agentmem_exp"),
        "v3_shadow_predictions.jsonl")

    def __init__(self,
                 max_slots: int = 32,
                 block_size: int = 16,
                 total_kv_blocks: int = 16853,
                 sub_addr: Optional[str] = None,
                 pred_log_path: Optional[str] = None):
        # State (guarded by self._lock)
        self._lock = threading.RLock()
        self.sim_step = 0
        self.step_wall_ts = time.time()
        self.instance_role = ""
        self.sec_per_step = 0.05      # bootstrap; replaced by StepEvent
        # Real mirrors
        self.sim_running: dict[str, RunningState] = {}
        self.sim_waiting_real: dict[str, WaitingState] = {}
        # My pendings (registered by decode)
        self.pendings: dict[tuple[str, int], Pending] = {}
        # 回传 REMOVED (2026-05-21): no push-back wiring/registry.  The shadow
        # is now PURELY a predictor (K_queue stage1/2 + step-time), no
        # transfer.
        # Constants — updated from StepEvent on first message
        self.max_slots = max_slots
        self.max_num_batched_tokens = 0
        self.block_size = max(block_size, 1)
        self.total_kv_blocks = max(total_kv_blocks, 1)
        # LICHTV2 timeline + constants — mirrored from each StepEvent.
        # The simulator left-shifts these per simulated step and fills
        # the tail with total_kv_blocks ("future unknown, assume max").
        self.prefill_future_free: list[int] = []
        self.prefill_future_alloc: list[int] = []
        self.lichtv2_n: int = 50
        self.chunk_size_tokens: int = 5242
        self.max_alloc_per_step_blocks: int = 0
        self.long_tail_headroom_blocks: int = 0
        self.long_running_count: int = 0
        self.max_long_bridge: int = 2
        self.score_a: float = 3.0
        self.score_b: float = 1.0
        self.score_tmax_s: float = 120.0
        self.round_decay_alpha: float = 0.5
        self.current_free_blocks: int = self.total_kv_blocks
        # prefill-opt configuration, overwritten by every StepEvent.
        self.sched_scheme = ""
        self.longcap_order = "long"
        self.long_c = 5120
        self.long_theta = 0.0
        self.long_theta_relax = False
        self.long_theta_relax_cap = 0.8
        self.long_reservation = False
        self.longcap_footprint = True
        self.dynamic_mode = ""
        self.dynamic_brb = 216.0
        self.dynamic_floor = 256
        self.dynamic_kmax = 0
        self.dynamic_alignment = 1
        # Bucket stats for tool-result-tokens estimate (Stage 1 input)
        self.bucket_result_tokens: dict[str, list[int]] = {}
        # Observed delay not explained by the tool model: client/tool return,
        # proxy forwarding and the EngineCore input-drain boundary.  Stage 2
        # continuously calibrates it.  A conservative cold-start value is
        # used by production and can be set to zero in deterministic tests.
        self.arrival_residuals: dict[str, list[float]] = {}
        self.default_arrival_margin_s = float(os.environ.get(
            "LICHT_V3_STAGE1_ARRIVAL_MARGIN_S", "0.65"))
        self.tiering_experiment = (
            os.environ.get("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "0") == "1")
        self.default_result_tokens = int(os.environ.get(
            "LICHT_V3_DEFAULT_TOOL_RESULT_TOKENS", "200"))
        # Step-time predictor (RLS + multiplicative correction, see
        # online_step_time_predictor.py).  Features per step: 2-tuple of
        # (num_scheduled_tokens, num_running).  Cold start: predict()
        # returns None until first observe() lands.
        self.step_time_model = OnlineStepTimePredictor()
        # The PREVIOUS StepEvent's (features, emit_ts, prediction).
        # When the NEXT StepEvent arrives, its emit_ts - prev_emit_ts
        # gives the actual duration of the step whose features were
        # prev_features.
        self._prev_step_for_time: Optional[dict] = None
        self._step_time_log_path = os.environ.get(
            "LICHT_V3_STEP_TIME_LOG",
            os.path.join(
                os.environ.get("RUN_OUTPUT_DIR", "./agentmem_exp"),
                "v3_step_time.jsonl"))
        try:
            os.makedirs(os.path.dirname(self._step_time_log_path),
                        exist_ok=True)
            open(self._step_time_log_path, "w").close()
        except Exception as e:
            logger.warning("step_time log truncate failed: %s", e)
        # Logging
        self.pred_log_path = (pred_log_path
                              or os.environ.get("LICHT_V3_SHADOW_PRED_LOG",
                                                self._DEFAULT_PRED_LOG))
        try:
            os.makedirs(os.path.dirname(self.pred_log_path), exist_ok=True)
            open(self.pred_log_path, "w").close()
        except Exception as e:
            logger.warning("shadow pred log truncate failed: %s", e)
        # ZMQ sub thread
        self._sub_addr = sub_addr or os.environ.get(
            "LICHT_V3_STEP_EVENT_SUB_ADDR", "")
        self._stop = threading.Event()
        self._sub_thread: Optional[threading.Thread] = None
        if self._sub_addr:
            self._start_sub_thread()
        else:
            logger.info("ShadowScheduler: no sub addr — running in "
                        "register-only mode (no prefill state mirror).")
        # Background timer thread: every window_s, wake up and call
        # _maybe_resim so predictions get refreshed even during prefill
        # idle periods (no StepEvent stream to drive resim otherwise).
        self._timer_thread: Optional[threading.Thread] = None
        # Counters
        self.counters = {
            "step_events": 0,
            "register": 0,
            "stage2_match": 0,
            "stage2_no_match": 0,
            "predictions_written": 0,
            "resim_runs": 0,
            "resim_skipped_window": 0,
        }
        # Rate-limited resim: events mark `dirty`; resim only fires when
        # at least `_resim_window_s` has passed since the last resim.
        # The NEW pending's own prediction in on_decode_finish runs
        # immediately (bypasses the window) since the caller needs the
        # return value.
        # State changes are driven by StepEvent/decode events. A periodic
        # Python timer only repeats identical work and can contend for CPU;
        # keep it disabled unless explicitly requested for diagnostics.
        self._resim_window_s = float(os.environ.get(
            "LICHT_V3_RESIM_WINDOW_S", "0"))
        self._needs_resim = False
        self._last_resim_ts = 0.0
        # Tracks stage2 match count at last resim — used to force a resim
        # whenever a Stage-2 correction happens, so corrections show up
        # in pred_k_queue_stage2 even when the window says "skip".
        self._stage2_match_at_last_resim = 0
        # Start background timer for window-based resim during idle prefill.
        if self._resim_window_s > 0:
            self._start_window_timer()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _start_sub_thread(self) -> None:
        def _run():
            try:
                import zmq
            except ImportError:
                logger.warning("ShadowScheduler: zmq not available; sub "
                               "thread disabled")
                return
            ctx = zmq.Context()
            sock = ctx.socket(zmq.SUB)
            sock.connect(self._sub_addr)
            sock.setsockopt_string(zmq.SUBSCRIBE, "")
            sock.setsockopt(zmq.RCVTIMEO, 200)
            logger.info("ShadowScheduler: subscribed to StepEvent at %s",
                        self._sub_addr)
            while not self._stop.is_set():
                try:
                    buf = sock.recv()
                except zmq.Again:
                    continue
                except Exception as e:
                    logger.warning("StepEvent recv error: %s", e)
                    continue
                try:
                    evt = decode_step_event(buf)
                    self.on_step_event(evt)
                except Exception as e:
                    logger.warning("StepEvent decode/apply error: %s", e)
            try:
                sock.close()
                ctx.term()
            except Exception:
                pass
        self._sub_thread = threading.Thread(
            target=_run, daemon=True, name="LichtV3-ShadowSub")
        self._sub_thread.start()

    def _start_window_timer(self) -> None:
        """Background thread: every _resim_window_s, call _maybe_resim
        with dirty mark.  Ensures predictions stay fresh even when no
        StepEvent / decode-finish arrives for a while."""
        def _run():
            while not self._stop.is_set():
                if self._stop.wait(self._resim_window_s):
                    break
                try:
                    with self._lock:
                        if self.pendings:
                            self._mark_dirty_for_resim()
                            self._maybe_resim(force=False)
                except Exception as e:
                    logger.debug("window timer resim err: %s", e)
        self._timer_thread = threading.Thread(
            target=_run, daemon=True, name="LichtV3-ShadowTimer")
        self._timer_thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        if self._sub_thread is not None:
            self._sub_thread.join(timeout=2.0)
        if self._timer_thread is not None:
            self._timer_thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # Event entry points
    # ------------------------------------------------------------------

    def on_step_event(self, evt: StepEvent) -> None:
        with self._lock:
            self._prune_stale_pendings(evt.step_wall_ts)
            self.counters["step_events"] += 1
            self.sim_step = evt.step_id
            self.step_wall_ts = evt.step_wall_ts
            self.instance_role = evt.instance_role
            if evt.sec_per_step_recent > 0:
                self.sec_per_step = evt.sec_per_step_recent
            if evt.max_num_seqs > 0:
                self.max_slots = evt.max_num_seqs
            if evt.max_num_batched_tokens > 0:
                self.max_num_batched_tokens = evt.max_num_batched_tokens
            if evt.block_size > 0:
                self.block_size = evt.block_size
            if evt.total_kv_blocks > 0:
                self.total_kv_blocks = evt.total_kv_blocks
            # LICHTV2 timeline + constants — overwritten each StepEvent.
            if evt.future_free:
                self.prefill_future_free = list(evt.future_free)
                self.prefill_future_alloc = list(evt.future_alloc)
            if evt.lichtv2_horizon_n > 0:
                self.lichtv2_n = evt.lichtv2_horizon_n
            if evt.chunk_size_tokens > 0:
                self.chunk_size_tokens = evt.chunk_size_tokens
            if evt.max_alloc_per_step_blocks > 0:
                self.max_alloc_per_step_blocks = evt.max_alloc_per_step_blocks
            self.long_tail_headroom_blocks = evt.long_tail_headroom_blocks
            self.long_running_count = evt.long_running_count
            if evt.max_long_bridge > 0:
                self.max_long_bridge = evt.max_long_bridge
            self.score_a = evt.score_a
            self.score_b = evt.score_b
            self.score_tmax_s = evt.score_tmax_s
            self.round_decay_alpha = evt.round_decay_alpha
            self.current_free_blocks = evt.current_free_blocks
            self.sched_scheme = evt.sched_scheme
            self.longcap_order = evt.longcap_order
            self.long_c = evt.long_c
            self.long_theta = evt.long_theta
            self.long_theta_relax = evt.long_theta_relax
            self.long_theta_relax_cap = evt.long_theta_relax_cap
            self.long_reservation = evt.long_reservation
            self.longcap_footprint = evt.longcap_footprint
            self.dynamic_mode = evt.dynamic_mode
            self.dynamic_brb = evt.dynamic_brb
            self.dynamic_floor = evt.dynamic_floor
            self.dynamic_kmax = evt.dynamic_kmax
            self.dynamic_alignment = evt.dynamic_alignment

            # 0) Step-time observe-then-predict cycle.
            #    When this StepEvent (step N) arrives, the duration of the
            #    PREVIOUS step (step N-1) is known: this_emit_ts - prev_emit_ts.
            #    Its tokens were `prev.num_scheduled_tokens_this_step`.
            #    Verify the prediction we made on prev's arrival, then
            #    feed the observation to the model, then make a fresh
            #    prediction for step N (whose tokens are this event's).
            self._handle_step_time(evt)

            # 1) Overwrite real mirrors from authoritative snapshot
            self._refresh_real_mirrors(evt)

            # 2) Stage-2 correction: match prefill's waiting/admitted
            #    against my pendings.  Earlier matches (waiting_now) are
            #    preferred over later (admitted) so we get the longest
            #    correction window.
            self._stage2_match(evt)

            # 3) Re-simulate BEFORE finalize so pred_k_queue_stage2 is
            #    captured on pendings that admit in the same StepEvent
            #    where their Stage-2 correction happened.
            #
            #    Force the resim (bypass window) when:
            #      - a Stage 2 correction just happened this event, OR
            #      - prefill admitted / finished / preempted something
            #        this event (real state changed → other in-flight
            #        predictions may need update).
            #    Otherwise (empty step), normal window logic applies.
            had_stage2_match = (
                self.counters["stage2_match"]
                > self._stage2_match_at_last_resim)
            state_changed = bool(
                evt.admitted or evt.finished or evt.preempted)
            # Compute keys about to be finalized — skip them in resim so
            # their pred_k_queue_stage2 is preserved from the previous
            # resim (which doesn't have the off-by-one of "advance one
            # step past the actual admit").
            admit_keys_to_skip = {
                (r.traj_id, r.agent_round)
                for r in evt.admitted
                if r.traj_id is not None and r.agent_round is not None
            }
            self._mark_dirty_for_resim()
            self._maybe_resim(force=had_stage2_match or state_changed,
                              skip_keys=admit_keys_to_skip)

            # 4) Finalize predictions for any pending that just admitted
            self._finalize_on_admit(evt)
            # 回传 REMOVED (2026-05-21): no firing here — shadow only predicts.

    def _prune_stale_pendings(self, now: float) -> None:
        default_grace = "300.0" if self.tiering_experiment else "1.0"
        grace = float(os.environ.get("LICHT_V3_PENDING_GRACE_S",
                                     default_grace))
        stale = []
        for key, pending in self.pendings.items():
            if pending.real_arrival_step is not None:
                continue
            deadline = max(pending.t_tool_p95_s, pending.t_tool_p50_s, 0.0)
            if now - pending.decode_finish_ts > deadline + grace:
                stale.append(key)
        for key in stale:
            del self.pendings[key]
            self.counters["pending_expired"] = (
                self.counters.get("pending_expired", 0) + 1)

    def on_arrival_hint(self, traj_id: str, agent_round: int,
                        arrival_hint_ts: float) -> Optional[dict]:
        """Refresh a tool pending when proxy receives the real next round."""
        with self._lock:
            pending = self.pendings.get((str(traj_id), int(agent_round)))
            if pending is None or pending.real_arrival_step is not None:
                return None
            pending.arrival_hint_ts = float(arrival_hint_ts)
            detail = self.predict_pending_horizon(pending, max_steps=5)
            pending.pred_first_eligible_step = detail["first_eligible_step"]
            pending.pred_admit_offset_stage1 = detail["admit_offset"]
            return dict(detail)

    def on_tokenized_arrival(self, traj_id: str, agent_round: int,
                             arrival_ts: float, num_tokens: int,
                             hit_tokens: int) -> dict:
        """Inject an exact-size proxy ingress candidate into shared replay."""
        with self._lock:
            traj_id = str(traj_id)
            agent_round = int(agent_round)
            num_tokens = max(int(num_tokens), 1)
            hit_tokens = max(min(int(hit_tokens), num_tokens), 0)
            key = (traj_id, agent_round)
            pending = self.pendings.get(key)
            if pending is None:
                pending = Pending(
                    traj_id=traj_id, agent_round_next=agent_round,
                    decode_finish_ts=float(arrival_ts),
                    est_num_tokens=num_tokens,
                    est_eta_step=self.sim_step + 1,
                    est_tool_time_s=0.0, bucket="proxy_ingress",
                    curr_prompt_tokens=0, n_output=0,
                    t_tool_p50_s=0.0, t_tool_p95_s=300.0,
                    arrival_hint_ts=float(arrival_ts),
                    proxy_ingress_only=True)
                self.pendings[key] = pending
            pending.arrival_hint_ts = float(arrival_ts)
            pending.proxy_num_tokens = num_tokens
            pending.proxy_hit_tokens = hit_tokens
            pending.est_num_tokens = num_tokens
            self._mark_dirty_for_resim()
            detail = self.predict_pending_horizon(pending, max_steps=5)
            pending.pred_first_eligible_step = detail["first_eligible_step"]
            pending.pred_admit_offset_stage1 = detail["admit_offset"]
            return dict(detail)

    def on_decode_finish(self,
                         traj_id: str,
                         agent_round_curr: int,
                         decode_finish_ts: float,
                         curr_prompt_tokens: int,
                         n_output: int,
                         t_tool_p50_s: float,
                         bucket: str,
                         t_tool_p95_s: float = 0.0,
                         ) -> Optional[int]:
        """Stage 1: register a pending arrival, estimate, predict.

        Returns the initial K_queue prediction (in scheduler steps) or
        None if the simulator cannot produce a meaningful answer.
        """
        with self._lock:
            self.counters["register"] += 1
            agent_round_next = agent_round_curr + 1
            key = (traj_id, agent_round_next)
            # Estimate next-round prompt tokens.
            est_result_tokens = self._estimate_result_tokens(bucket)
            est_num_tokens = (curr_prompt_tokens + n_output
                              + est_result_tokens)
            sec_until_arrival = max(t_tool_p50_s, 0.0)
            predicted_step_s = self._predicted_current_step_duration()
            est_eta_step = self.sim_step + max(
                math.ceil(sec_until_arrival / max(predicted_step_s, 1e-3)),
                1)
            # p95 defaults to 2× p50 if caller didn't pass one (back-compat).
            p95 = (t_tool_p95_s
                   if t_tool_p95_s > 0 else max(2 * t_tool_p50_s, 1.0))
            pending = Pending(
                traj_id=traj_id,
                agent_round_next=agent_round_next,
                decode_finish_ts=decode_finish_ts,
                est_num_tokens=est_num_tokens,
                est_eta_step=est_eta_step,
                est_tool_time_s=sec_until_arrival,
                bucket=bucket,
                curr_prompt_tokens=curr_prompt_tokens,
                n_output=n_output,
                t_tool_p50_s=float(t_tool_p50_s),
                t_tool_p95_s=float(p95),
            )
            self.pendings[key] = pending
            # ① Always immediate: predict for the new pending so caller
            #    (tier_planner) gets a return value right now.
            try:
                if self.tiering_experiment:
                    detail = self.predict_pending_horizon(
                        pending, max_steps=5)
                    pending.pred_first_eligible_step = detail[
                        "first_eligible_step"]
                    pending.pred_admit_offset_stage1 = detail["admit_offset"]
                    k = 1 if detail["admit_next_global_step"] else 2
                else:
                    k = self._simulate_k_queue(pending)
                pending.pred_k_queue_stage1 = k
            except Exception as e:
                logger.warning("Stage1 simulation failed: %s", e)
                k = None
            # ② Mark dirty so other in-flight pendings get re-simulated
            #    later (within the resim window).
            self._mark_dirty_for_resim()
            return k

    # ------------------------------------------------------------------
    # Internal: step-time observe/predict
    # ------------------------------------------------------------------

    def _handle_step_time(self, evt: StepEvent) -> None:
        """Observe the duration of the just-completed step (if we have
        a prediction outstanding for it), then make a fresh prediction
        for the step that just started.

        Timing model
        ------------
        StepEvent is emitted at the END of schedule() (before worker
        execute).  So between two StepEvents N and N+1 the wall time
        covers: worker.execute(N) + post-process + input-queue drain +
        schedule(N+1).  This entire interval = "step N's duration"
        from the model's point of view, and the tokens that produced
        it are `num_scheduled_tokens` from StepEvent N.
        """
        prev = self._prev_step_for_time
        if prev is not None:
            actual_duration = max(evt.step_wall_ts - prev["emit_ts"], 1e-6)
            prev_features = prev["features"]
            predicted = prev["pred"]
            predicted_base = prev["pred_base"]
            # Empty scheduler calls are followed by an arbitrary idle gap
            # until the next request arrives. That wall time is not model
            # execution latency and must not train the step-time predictor.
            idle_observation = (
                int(prev_features.get("num_scheduled_tokens", 0)) <= 0)
            if not idle_observation:
                self.step_time_model.observe(prev_features, actual_duration)
            # Snapshot model state AFTER observation for logging.
            st = self.step_time_model.stats()
            try:
                with open(self._step_time_log_path, "a") as f:
                    f.write(json.dumps({
                        "ts": evt.step_wall_ts,
                        "step_id": prev["step_id"],
                        "features": prev_features,
                        "predicted_s": predicted,
                        "predicted_base_s": predicted_base,
                        "actual_s": actual_duration,
                        "abs_err_s": (None if predicted is None
                                       else abs(predicted - actual_duration)),
                        "used_for_training": not idle_observation,
                        "model": {
                            "n_observed": st["n_observed"],
                            "weights_scaled": st["weights_scaled"],
                            "correction": st["correction"],
                        },
                    }) + "\n")
            except Exception:
                pass
        # Make a fresh prediction for THIS step.  Build the features
        # dict from the just-arrived StepEvent.  Its duration will be
        # measured when the next StepEvent arrives.
        cur_features = {
            "num_scheduled_tokens":
                int(evt.num_scheduled_tokens_this_step),
            "num_running": len(evt.running_now),
        }
        pred = self.step_time_model.predict(cur_features)
        pred_base = self.step_time_model.predict_base(cur_features)
        self._prev_step_for_time = {
            "emit_ts": evt.step_wall_ts,
            "step_id": evt.step_id,
            "features": cur_features,
            "pred": pred,
            "pred_base": pred_base,
        }

    def predicted_step_end_ts(self) -> Optional[float]:
        """Predicted wall-clock END of the current prefill step =
        latest StepEvent emit_ts (real step start anchor) + the
        step-time predictor's duration estimate for this step.

        Used by the decode-side tier decision (Gate 1: does a returning
        request arrive before this step ends?).  Returns None during
        cold start (no step-time prediction yet)."""
        prev = self._prev_step_for_time
        if prev is None:
            return None
        emit = prev.get("emit_ts")
        pred = prev.get("pred")
        if emit is None or pred is None:
            return None
        return float(emit) + float(pred)

    def _predicted_current_step_duration(self) -> float:
        prev = self._prev_step_for_time
        if prev is not None and prev.get("pred") is not None:
            return max(float(prev["pred"]), 1e-3)
        return max(float(self.sec_per_step), 1e-3)

    # ------------------------------------------------------------------
    # Internal: mirror refresh + Stage-2 correction
    # ------------------------------------------------------------------

    def _refresh_real_mirrors(self, evt: StepEvent) -> None:
        """Mirror prefill state and classify each running req's phase.

        Matches LICHTV2 backfill semantics:
          - prefill phase (r_remaining > 0): chunked alloc per step,
            release at t=R (delay-free).  These reqs are dynamic in the
            simulator's timeline.
          - decode phase (r_remaining == 0): blocks held STATICALLY for
            the entire lookahead horizon.  LICHTV2's timeline doesn't
            predict decode-phase EOS either; both real LICHTV2 and our
            simulator are intentionally conservative here.
        """
        new_running: dict[str, RunningState] = {}
        for r in evt.running_now:
            nt = r.num_prompt_tokens
            blocks = max(
                (nt + self.block_size - 1) // self.block_size, 1)
            r_total = self._r_total(nt, r.hit_length)
            admit_step = (r.admit_step
                          if r.admit_step is not None
                          else self.sim_step)
            # Prefer prefill-supplied r_remaining (exact, from
            # _licht_v2_R_at on real num_computed_tokens).  Fallback
            # to a coarse derivation from admit_step.
            if r.r_remaining is not None:
                prefill_rem = int(r.r_remaining)
            else:
                prefill_rem = max(
                    r_total - (self.sim_step - admit_step), 0)
            in_decode = (prefill_rem == 0
                         and r.request_id not in evt.finished)
            if self.tiering_experiment and self.instance_role == "prefill":
                in_decode = False
            new_running[r.request_id] = RunningState(
                request_id=r.request_id,
                num_tokens=nt,
                admit_step=admit_step,
                r_total=r_total,
                r_remaining=prefill_rem,
                blocks_needed=blocks,
                computed_tokens=int(r.num_computed_tokens),
                admit_anchor=int(r.admit_anchor),
                evictable_prefix=int(r.evictable_prefix),
                last_chunk_tokens=int(r.last_chunk_tokens),
                traj_id=r.traj_id,
                agent_round=r.agent_round,
                in_decode_phase=in_decode,
            )
        self.sim_running = new_running

        new_waiting: dict[str, WaitingState] = {}
        for w in evt.waiting_now:
            nt = w.num_prompt_tokens
            blocks = max(
                (nt + self.block_size - 1) // self.block_size, 1)
            arr = (w.arrival_step
                   if w.arrival_step is not None else self.sim_step)
            new_waiting[w.request_id] = WaitingState(
                request_id=w.request_id,
                num_tokens=nt,
                arrival_step=arr,
                blocks_needed=blocks,
                arrival_ts=float(w.arrival_time),
                traj_id=w.traj_id,
                agent_round=w.agent_round,
                hit_length=int(getattr(w, "hit_length", 0) or 0),
                evictable_prefix=int(getattr(w, "evictable_prefix", 0) or 0),
            )
        self.sim_waiting_real = new_waiting

    def _stage2_match(self, evt: StepEvent) -> None:
        """When prefill reports a request in waiting_now or admitted
        that matches one of our pendings (by traj_id + agent_round),
        replace estimates with real values.

        Only the first match wins per pending — subsequent occurrences
        in later StepEvents are ignored once Stage 2 has run.
        """
        for batch, source in ((evt.waiting_now, "waiting"),
                              (evt.admitted, "admitted"),
                              (evt.running_now, "running")):
            for r in batch:
                if r.traj_id is None or r.agent_round is None:
                    continue
                key = (r.traj_id, r.agent_round)
                p = self.pendings.get(key)
                if p is None or p.real_num_tokens is not None:
                    continue  # not ours, or already corrected
                self.counters["stage2_match"] += 1
                p.real_num_tokens = r.num_prompt_tokens
                p.real_arrival_step = (r.arrival_step
                                       if r.arrival_step is not None
                                       else self.sim_step)
                p.real_tool_time_s = max(
                    evt.step_wall_ts - p.decode_finish_ts, 0.0)
                p.request_id = r.request_id
                # _stage2_match is purely PREDICTION correction (K_queue) +
                # bucket stats (回传 removed 2026-05-21).
                # Update bucket stat: actual tool_result_tokens
                actual_result_tokens = max(
                    p.real_num_tokens - p.curr_prompt_tokens - p.n_output,
                    0)
                self._update_bucket_result_tokens(
                    p.bucket, actual_result_tokens)
                predicted_tool_arrival = (
                    p.decode_finish_ts + p.t_tool_p50_s)
                self._update_arrival_residual(
                    p.bucket,
                    max(float(r.arrival_time) - predicted_tool_arrival, 0.0))

    def _finalize_on_admit(self, evt: StepEvent) -> None:
        """When a pending's request is in evt.admitted, compute the
        ground-truth K_queue and write the prediction record."""
        for r in evt.admitted:
            if r.traj_id is None or r.agent_round is None:
                continue
            key = (r.traj_id, r.agent_round)
            p = self.pendings.get(key)
            if p is None:
                continue  # not one of ours (e.g. round 0)
            arrival = (p.real_arrival_step
                       if p.real_arrival_step is not None
                       else (r.arrival_step
                             if r.arrival_step is not None
                             else self.sim_step))
            admit = self.sim_step
            actual_kq = max(admit - arrival, 0)
            p.real_admit_step = admit
            p.actual_k_queue = actual_kq
            self._write_prediction_record(p)
            del self.pendings[key]

    def _resim_all_in_flight(
            self,
            skip_keys: Optional[set] = None) -> None:
        """Re-simulate all in-flight pendings.

        `skip_keys` — set of (traj_id, agent_round) to NOT resim, used
        when a pending is about to be finalized in the same StepEvent
        (its simulator would advance one extra step past the actual
        admit and overstate K_queue by 1).  The previous resim's value
        for that pending is left intact and used by finalize_on_admit.
        """
        resim_now = time.time()
        overdue_skip_s = float(os.environ.get(
            "LICHT_V3_RESIM_OVERDUE_SKIP_S", "10.0"))
        for p in self.pendings.values():
            if p.actual_k_queue is not None:
                continue
            if p.proxy_ingress_only:
                continue
            if (skip_keys is not None
                    and (p.traj_id, p.agent_round_next) in skip_keys):
                continue
            if (p.arrival_hint_ts is None
                    and resim_now - (p.decode_finish_ts
                                     + max(p.t_tool_p50_s, 0.0))
                    > overdue_skip_s):
                # s53 2P: overdue with no hint on this sidecar means the
                # next round almost certainly admitted on the OTHER
                # prefill (this sidecar never sees that admit and so
                # never finalizes the pending).  Under 1P every admit was
                # visible and this state did not exist.  Without this
                # skip the zombie set grows to hundreds for the full
                # prune grace and the 500ms resim loop burns a complete
                # simulation per zombie per tick, saturating the core.
                self.counters["resim_zombie_skipped"] = (
                    self.counters.get("resim_zombie_skipped", 0) + 1)
                continue
            try:
                k = self._simulate_k_queue(p)
                if p.real_num_tokens is None:
                    # No Stage-2 yet → keep updating Stage 1 prediction
                    p.pred_k_queue_stage1 = k
                else:
                    p.pred_k_queue_stage2 = k
            except Exception as e:
                logger.debug("re-sim failed for %s/%d: %s",
                             p.traj_id, p.agent_round_next, e)

    def _mark_dirty_for_resim(self) -> None:
        self._needs_resim = True

    def _maybe_resim(self, *, force: bool = False,
                     skip_keys: Optional[set] = None) -> None:
        """Rate-limited re-simulation of all in-flight pendings.

        Fires only when:
          - There's a pending dirty marker AND the resim window has
            elapsed since the last run, OR
          - `force=True` (caller bypasses window — used when a Stage-2
            correction MUST be reflected in pred_k_queue_stage2 of the
            current StepEvent before finalize-on-admit runs).
        `skip_keys` is forwarded to `_resim_all_in_flight`.
        """
        if not self._needs_resim and not force:
            return
        now = time.monotonic()
        if (not force) and (now - self._last_resim_ts
                            < self._resim_window_s):
            self.counters["resim_skipped_window"] += 1
            return
        self._resim_all_in_flight(skip_keys=skip_keys)
        self._needs_resim = False
        self._last_resim_ts = now
        self._stage2_match_at_last_resim = self.counters["stage2_match"]
        self.counters["resim_runs"] += 1

    # ------------------------------------------------------------------
    # Internal: step-driven admit simulator
    # ------------------------------------------------------------------

    def _simulate_k_queue(self, target_pending: Pending,
                          max_sim_steps: int = 1) -> int:
        """Single-round binary admit predictor for `target_pending`.

        Returns:
          1 — predicted to admit in the very next prefill scheduler step
          2 — predicted NOT to admit in the next prefill step
              (field name kept for backward-compat with existing
              pred_k_queue_stage1 / stage2 / actual_k_queue analysis,
              but interpretation is now binary: 1 = True, 2 = False)

        Periodic resim (every 500ms / every StepEvent) refreshes this
        binary prediction.  False → True transition naturally signals
        "ready to admit imminently".  No multi-round / step-count
        guessing — which was the source of stage>1 inaccuracy.

        Mechanism (mirrors prefill's LICHTV2 scheduling for ONE step):
          1. Shift prefill timeline left by 1 (= "next step's timeline").
          2. Advance sim_running by one chunk.
          3. Build candidate list = real_waiting + target + filtered
             in-flight pendings.
          4. LICHT score sort, try _lv2_can_admit, _lv2_apply_to_timeline.
          5. If target admitted in this round → return 1; else 2.

        Filters (user-confirmed design):
          - Stage-2 corrected pendings: skip (already in mirror).
          - T_tool_p50 > LICHT_V3_LONG_TOOL_THRESHOLD_S (default 5s):
            skip (long tool, won't compete soon).
          - Overdue (wall_clock - decode_finish_ts > p95): skip.
        """
        _ = max_sim_steps  # kept for signature compat
        N = self.lichtv2_n
        block_size = max(self.block_size, 1)
        chunk = max(self.chunk_size_tokens, 1)
        max_alloc = max(self.max_alloc_per_step_blocks, 1)
        headroom = self.long_tail_headroom_blocks
        long_bridge = max(self.max_long_bridge, 1)
        target_key = (target_pending.traj_id,
                      target_pending.agent_round_next)
        long_tool_threshold_s = float(os.environ.get(
            "LICHT_V3_LONG_TOOL_THRESHOLD_S", "5.0"))

        # ----- 1) Initial state copies -----
        sim_ff = list(self.prefill_future_free) or [
            self.total_kv_blocks] * (N + 1)
        sim_fa = list(self.prefill_future_alloc) or [0] * (N + 1)
        sim_running = [
            _running_copy(r) for r in self.sim_running.values()
            if (r.traj_id, r.agent_round) != target_key
        ]
        sim_waiting: list[_SimWaiting] = []
        target_real_hit = 0
        target_real_ev = 0
        target_real_arrival_ts = 0.0
        for w in self.sim_waiting_real.values():
            if ((target_pending.request_id is not None
                 and w.request_id == target_pending.request_id)
                    or (w.traj_id, w.agent_round) == target_key):
                # Target has already arrived → remember prefill's REAL reported
                # prefix hit (system prefix + blocks not yet LRU-evicted).
                # Used below for stage2 instead of a pre-arrival estimate.
                target_real_hit = int(getattr(w, "hit_length", 0) or 0)
                target_real_ev = int(getattr(w, "evictable_prefix", 0) or 0)
                target_real_arrival_ts = float(w.arrival_ts)
                continue
            sim_waiting.append(_SimWaiting(
                request_id=w.request_id, num_tokens=w.num_tokens,
                arrival_step=w.arrival_step, arrival_ts=w.arrival_ts,
                blocks_needed=w.blocks_needed,
                traj_id=w.traj_id, agent_round=w.agent_round,
                # P5: real prefix hit reported by prefill (ground truth,
                # reflects whatever the prefix cache holds incl.回传'd KV).
                hit=w.hit_length, evictable=w.evictable_prefix))
        long_count = self.long_running_count

        # ----- 2) Target placement -----
        target_arrival_step: Optional[int] = None
        target_already_in_waiting = (
            target_pending.real_arrival_step is not None
            and target_pending.real_arrival_step <= self.sim_step
        )
        num_tok_t = (target_pending.real_num_tokens
                     if target_pending.real_num_tokens is not None
                     else target_pending.est_num_tokens)
        # Stage 1 assumes the historical conversation prefix is resident in
        # the SSD/arena tier; only the not-yet-known tool result is new work.
        # Stage 2 replaces this estimate with prefill's authoritative lookup.
        if target_already_in_waiting:
            hit_t = min(target_real_hit, max(num_tok_t - 1, 0))
            ev_t = target_real_ev
        else:
            hit_t = min(target_pending.curr_prompt_tokens
                        + target_pending.n_output,
                        max(num_tok_t - 1, 0))
            ev_t = hit_t // block_size
        if target_already_in_waiting:
            target_arrival_step = int(target_pending.real_arrival_step)
            sim_waiting.append(_SimWaiting(
                request_id=f"target:{target_key[0]}:{target_key[1]}",
                num_tokens=num_tok_t,
                arrival_step=target_arrival_step,
                arrival_ts=target_real_arrival_ts,
                blocks_needed=max(
                    (num_tok_t + block_size - 1) // block_size, 1),
                traj_id=target_key[0], agent_round=target_key[1],
                _is_target=True, hit=hit_t, evictable=ev_t))
        else:
            step_end = self.predicted_step_end_ts()
            if step_end is None:
                step_end = (self.step_wall_ts
                            + self._predicted_current_step_duration())
            target_eta = self._predicted_arrival_ts(target_pending)
            # If the predicted end is already in the past, prefill is idle:
            # the returning request itself wakes the next schedule call, so a
            # stale deadline must not reject it.  With an active forward, ETA
            # must fall before that forward's predicted end.
            if step_end > time.time() and target_eta > step_end:
                return 2
            target_arrival_step = self.sim_step
            sim_waiting.append(_SimWaiting(
                request_id=f"target:{target_key[0]}:{target_key[1]}",
                num_tokens=num_tok_t,
                arrival_step=target_arrival_step, arrival_ts=target_eta,
                blocks_needed=max(
                    (num_tok_t + block_size - 1) // block_size, 1),
                traj_id=target_key[0], agent_round=target_key[1],
                _is_target=True, hit=hit_t, evictable=ev_t))

        # ----- 3) Other in-flight pendings as competition -----
        # Precise arrival check (replaces the old crude "T_tool > 5s →
        # exclude" filter): a pending becomes a waiting competitor in the
        # NEXT prefill step iff its predicted arrival time falls at or
        # before the END of the CURRENT real step.
        #
        #   t_step_end = real_step_start + predicted_step_duration
        #              = latest StepEvent emit_ts (option A, ground-truth
        #                anchor) + step-time predictor's estimate for this
        #                step.
        #   t_arrive   = decode_finish_ts + T_tool_p50  (send latency is
        #                empirically negligible → ignored)
        #
        # Anchoring to the REAL step start each StepEvent (NOT accumulating
        # predicted durations across steps) bounds the error to a single
        # step's prediction (~0.3s) instead of compounding.  Long-tool
        # requests are no longer dropped wholesale — they are re-checked
        # every StepEvent and injected only once they are about to arrive.
        now_wall = time.time()
        t_step_end = None
        prev_st = self._prev_step_for_time
        if prev_st is not None:
            _emit = prev_st.get("emit_ts")
            _pred = prev_st.get("pred")
            if _emit is not None and _pred is not None:
                t_step_end = _emit + _pred
        if t_step_end is None:
            t_step_end = (self.step_wall_ts
                          + self._predicted_current_step_duration())
        for p in self.pendings.values():
            if p is target_pending:
                continue
            if p.actual_k_queue is not None:
                continue
            if p.real_arrival_step is not None:
                continue  # Stage-2 corrected → already in mirror
            if (p.arrival_hint_ts is not None
                    and now_wall - p.arrival_hint_ts > float(os.environ.get(
                        "LICHT_V3_HINTED_GHOST_TTL_S", "5.0"))):
                continue  # arrived >TTL ago → mirror is authoritative
            if p.traj_id is not None and any(
                    (w.traj_id, w.agent_round)
                    == (p.traj_id, p.agent_round_next)
                    for w in self.sim_waiting_real.values()):
                continue  # mirror twin exists → ghost would double-count
            # ⑤ Overdue / timeout: past the p95 deadline and still not
            #    arrived → treat as long-tail/stuck, don't compete.
            if (p.t_tool_p95_s > 0
                    and now_wall - p.decode_finish_ts > p.t_tool_p95_s):
                continue
            # ④ Precise arrival: will it have arrived by this step's end?
            t_arrive = p.decode_finish_ts + p.t_tool_p50_s
            if t_step_end > now_wall and t_arrive > t_step_end:
                continue
            hit_p = min(p.curr_prompt_tokens + p.n_output,
                        max(p.est_num_tokens - 1, 0))
            ev_p = hit_p // block_size
            sim_waiting.append(_SimWaiting(
                request_id=f"pending:{p.traj_id}:{p.agent_round_next}",
                num_tokens=p.est_num_tokens,
                arrival_step=self.sim_step, arrival_ts=t_arrive,
                blocks_needed=max(
                    (p.est_num_tokens + block_size - 1) // block_size, 1),
                traj_id=p.traj_id, agent_round=p.agent_round_next,
                _is_target=False, hit=hit_p, evictable=ev_p))

        # Recompute mode-C S* from the exact mirrored state plus eligible
        # ghosts. The StepEvent's chunk/timeline belong to the previous
        # schedule call; production rebuilds both before every waiting pass.
        chunk = max(self._mode_c_chunk(sim_running, sim_waiting), 1)

        # ----- 4) SINGLE-round simulation -----
        #         Binary semantic: predict whether target admits in the
        #         very next prefill step.  Return 1 = True (admit next),
        #         2 = False (not admit next).  Periodic re-sim refreshes
        #         this prediction every window (500ms / StepEvent), so
        #         the False → True transition naturally captures
        #         "imminent admit" once it becomes true.
        sim_step_cursor = self.sim_step + 1

        # (a) Rebuild from current free blocks and the newly computed S*.
        # Left-shifting the prior StepEvent timeline was a major optimistic
        # error when mode-C changed chunk size between adjacent steps.
        projected_free = self.current_free_blocks
        if self.tiering_experiment and self.instance_role == "prefill":
            for request in sim_running:
                if (request.computed_tokens >= request.num_tokens
                        and not request.in_decode_phase):
                    projected_free += (
                        _lv2_release_blocks(
                            request.num_tokens, request.admit_anchor,
                            block_size)
                        + request.evictable_prefix)
        if self.tiering_experiment:
            sim_ff, sim_fa = self._build_future_timeline(
                sim_running, chunk,
                min(projected_free, self.total_kv_blocks))
        else:
            sim_ff = sim_ff[1:] + [self.total_kv_blocks]
            sim_fa = sim_fa[1:] + [0]

        # ReqSnapshot is emitted after _update_after_schedule, so its logical
        # computed/r_remaining state already includes step N.  Only the
        # authoritative timeline is shifted; advancing requests again would
        # be an off-by-one release bug.
        sim_running = [r for r in sim_running if r.r_remaining > 0]
        long_count = sum(1 for r in sim_running if r.r_remaining > N)
        token_budget = max(self.max_num_batched_tokens, 1)
        for r in sim_running:
            token_budget -= self._running_chunk(r, token_budget, chunk)

        reservation = self._build_long_reservation(
            sim_waiting, sim_running, sim_ff)
        short_skipped = False
        long_lane_closed = False

        # (c) Admit pass — strict LICHTV2 order + 3 Guards.
        if sim_waiting:
            while (sim_waiting and len(sim_running) < self.max_slots
                   and token_budget > 0):
                # Production prefill-opt is shorts-first and FCFS in each lane.
                sim_waiting.sort(key=lambda w: (
                    0 if w.num_tokens - w.hit <= self.long_c else 1,
                    w.arrival_ts, w.request_id))
                w = sim_waiting.pop(0)
                is_long = w.num_tokens - w.hit > self.long_c
                if long_lane_closed and is_long:
                    continue
                admitted_chunk = self._candidate_chunk(
                    w, token_budget, chunk)
                if admitted_chunk <= 0:
                    continue
                if not self._prefill_opt_can_admit(
                        w=w, candidate_chunk=admitted_chunk,
                        candidate_num_tokens=w.num_tokens,
                        candidate_hit=w.hit,
                        candidate_evictable_prefix=w.evictable,
                        future_free=sim_ff, future_alloc=sim_fa,
                        N=N, chunk_size=admitted_chunk,
                        block_size=block_size,
                        max_alloc_per_step=max_alloc,
                        long_tail_headroom=headroom,
                        long_count=long_count,
                        max_long_bridge=long_bridge,
                        sim_running=sim_running,
                        short_skipped=short_skipped,
                        reservation=reservation):
                    if is_long:
                        long_lane_closed = True
                    else:
                        short_skipped = True
                    continue
                _lv2_apply_to_timeline(
                    candidate_num_tokens=w.num_tokens,
                    candidate_hit=w.hit,
                    candidate_evictable_prefix=w.evictable,
                    future_free=sim_ff,
                    future_alloc=sim_fa,
                    N=N, chunk_size=admitted_chunk, block_size=block_size)
                token_budget -= admitted_chunk
                if w._is_target:
                    return 1   # binary True: target admits next step
                if reservation[0] == w.request_id:
                    reservation = (None, 0, -1, False)
                r_total = _lv2_R_at(w.num_tokens, w.hit, admitted_chunk)
                if r_total > N:
                    long_count += 1
                sim_running.append(_SimRunning(
                    request_id=w.request_id,
                    num_tokens=w.num_tokens,
                    admit_step=sim_step_cursor,
                    r_total=r_total,
                    r_remaining=r_total,
                    blocks_needed=max(
                        (w.num_tokens + block_size - 1) // block_size, 1),
                    computed_tokens=w.hit + admitted_chunk,
                    admit_anchor=w.hit,
                    last_chunk_tokens=admitted_chunk,
                    evictable_prefix=w.evictable,
                ))

        # Target was not admitted in this round → binary False.
        return 2

    def predict_waiting_request(self, request_id: str) -> Optional[bool]:
        """Stage-2 next-step prediction for any authoritative waiting req."""
        with self._lock:
            w = self.sim_waiting_real.get(request_id)
            if w is None:
                return None
            traj_id = str(w.traj_id or f"request:{request_id}")
            agent_round = int(w.agent_round or 0)
            synthetic = Pending(
                traj_id=traj_id,
                agent_round_next=agent_round,
                decode_finish_ts=w.arrival_ts,
                est_num_tokens=w.num_tokens,
                est_eta_step=w.arrival_step,
                est_tool_time_s=0.0,
                bucket="stage2",
                curr_prompt_tokens=w.hit_length,
                n_output=0,
                real_num_tokens=w.num_tokens,
                real_arrival_step=w.arrival_step,
                real_tool_time_s=0.0,
                request_id=request_id,
            )
            return self._simulate_k_queue(synthetic) == 1

    def predict_pending_horizon(self, pending: Pending,
                                max_steps: int = 5) -> dict:
        """Return online eligible-step semantics for a Stage-1 pending.

        Scheduler replay remains deliberately one-step: state beyond the next
        real StepEvent is too speculative under pressure.  The sidecar calls
        this again on every StepEvent, so ``within_5`` means the target is
        within five *global* boundaries and is predicted to admit at its first
        eligible boundary.  This avoids presenting an oracle-like N+5 number.
        """
        duration = self._predicted_current_step_duration()
        step_end = self.predicted_step_end_ts()
        if step_end is None:
            step_end = self.step_wall_ts + duration
        eta = self._predicted_arrival_ts(pending)
        if step_end <= time.time():
            # Idle engine: the arrival wakes the first eligible schedule.
            steps_until_eligible = 1
        else:
            steps_until_eligible = 1 + max(
                math.ceil((eta - step_end) / max(duration, 1e-3)), 0)
        first = self.sim_step + steps_until_eligible
        # Do not extrapolate an arbitrarily distant queue from one snapshot.
        # The sidecar refreshes this on every real StepEvent and begins the
        # five-step replay once ETA is close enough.
        horizon_complete = steps_until_eligible <= max_steps
        global_limit = min(steps_until_eligible + max_steps - 1,
                           max_steps * 2)
        global_offset = (self._simulate_admit_offset(
            pending, max_steps=global_limit) if horizon_complete else None)
        admit_offset = (None if global_offset is None else
                        global_offset - steps_until_eligible + 1)
        if admit_offset is not None and admit_offset <= 0:
            admit_offset = None
        admit_next = (steps_until_eligible == 1 and admit_offset == 1)
        return {
            "predicted_arrival_ts": eta,
            "first_eligible_step": first,
            "steps_until_eligible": steps_until_eligible,
            "admit_offset": admit_offset,
            "admit_next_global_step": admit_next,
            "admit_within_5_global_steps": (
                global_offset is not None and global_offset <= max_steps),
            "admit_within_5_eligible_steps": (
                admit_offset is not None and admit_offset <= max_steps),
            "horizon_complete": horizon_complete,
        }

    def predict_waiting_horizon(self, request_id: str,
                                max_steps: int = 5) -> Optional[dict]:
        """Stage-2 horizon record rooted at an authoritative waiting state."""
        batch = self.predict_waiting_horizons(max_steps=max_steps)
        return batch.get(request_id)

    def predict_waiting_horizons(self, max_steps: int = 5) -> dict[str, dict]:
        """Replay once and return Stage-2 horizons for the whole waiting set."""
        if not self.sim_waiting_real:
            return {}
        offsets = self._simulate_admit_offset(None, max_steps=max_steps)
        assert isinstance(offsets, dict)
        result = {}
        for request_id in self.sim_waiting_real:
            offset = offsets.get(request_id)
            result[request_id] = {
                "first_eligible_step": self.sim_step + 1,
                "steps_until_eligible": 1,
                "admit_offset": offset,
                "admit_next_eligible_step": offset == 1,
                "admit_within_5_eligible_steps": (
                    offset is not None and offset <= max_steps),
                "horizon_complete": self.tiering_experiment,
            }
        return result

    def _simulate_admit_offset(
            self, target: Optional[Pending], max_steps: int = 5
            ) -> Optional[int] | dict[str, int]:
        """Stateful prefill-opt replay returning a global 1-based offset."""
        block_size = max(self.block_size, 1)
        collect_all = target is None
        target_key = (("__batch__", -1) if target is None else
                      (target.traj_id, target.agent_round_next))
        all_target_ids = (set(self.sim_waiting_real) if collect_all else set())
        admitted_offsets: dict[str, int] = {}
        running = [_running_copy(r) for r in self.sim_running.values()
                   if (r.traj_id, r.agent_round) != target_key]
        waiting: list[_SimWaiting] = []
        target_waiting: Optional[WaitingState] = None
        for real in self.sim_waiting_real.values():
            is_target = (real.request_id in all_target_ids if collect_all else
                         ((target is not None
                           and target.request_id is not None
                           and real.request_id == target.request_id)
                          or (real.traj_id, real.agent_round) == target_key))
            if is_target:
                target_waiting = real
            waiting.append(_SimWaiting(
                request_id=real.request_id, num_tokens=real.num_tokens,
                arrival_step=real.arrival_step, arrival_ts=real.arrival_ts,
                blocks_needed=real.blocks_needed, traj_id=real.traj_id,
                agent_round=real.agent_round, _is_target=is_target,
                hit=real.hit_length, evictable=real.evictable_prefix))

        target_eta = (0.0 if target is None else
                      self._predicted_arrival_ts(target))
        target_injected = target_waiting is not None
        if not target_injected and target is not None:
            num_tokens = (target.real_num_tokens or target.proxy_num_tokens
                          or target.est_num_tokens)
            hit = (target.proxy_hit_tokens
                   if target.proxy_hit_tokens is not None else
                   min(target.curr_prompt_tokens + target.n_output,
                       max(num_tokens - 1, 0)))
            target_candidate = _SimWaiting(
                request_id=f"target:{target_key[0]}:{target_key[1]}",
                num_tokens=num_tokens, arrival_step=self.sim_step,
                arrival_ts=target_eta,
                blocks_needed=max(_ceil_div(num_tokens, block_size), 1),
                traj_id=target_key[0], agent_round=target_key[1],
                _is_target=True, hit=hit, evictable=hit // block_size)
        else:
            target_candidate = None

        ghost_candidates: list[tuple[float, _SimWaiting]] = []
        include_unarrived_ghosts = self._include_unarrived_ghosts(target)
        # A hinted pending becomes real waiting-queue state within ~1s and
        # is then covered by the waiting_now mirror.  Keeping its ghost
        # copy alive longer double-counts it (and with sparse step receipt
        # the stage2 match that would clear it is usually missed), which
        # floods the simulation with phantom competitors and drives the
        # within-horizon admit prediction to zero (s53 ghost-flood bug).
        hinted_ghost_ttl = float(os.environ.get(
            "LICHT_V3_HINTED_GHOST_TTL_S", "5.0"))
        ghost_now = time.time()
        # Exact dedup: a pending whose (traj, round) is already present in
        # the waiting/running mirror has physically arrived — its ghost copy
        # would double-count it.  The TTL above only covers the short
        # proxy->waiting in-flight gap where no mirror twin exists yet.
        mirror_keys = set()
        for real in self.sim_waiting_real.values():
            if real.traj_id is not None and real.agent_round is not None:
                mirror_keys.add((str(real.traj_id), int(real.agent_round)))
        for rr in self.sim_running.values():
            if rr.traj_id is not None and rr.agent_round is not None:
                mirror_keys.add((str(rr.traj_id), int(rr.agent_round)))
        for pending in self.pendings.values():
            if pending is target or pending.real_arrival_step is not None:
                continue
            if (not include_unarrived_ghosts
                    and pending.arrival_hint_ts is None):
                continue
            if (pending.arrival_hint_ts is not None
                    and ghost_now - pending.arrival_hint_ts
                    > hinted_ghost_ttl):
                continue
            if (pending.traj_id is not None
                    and (str(pending.traj_id),
                         int(pending.agent_round_next)) in mirror_keys):
                continue
            eta = self._predicted_arrival_ts(pending)
            num_tokens = pending.proxy_num_tokens or pending.est_num_tokens
            hit = (pending.proxy_hit_tokens
                   if pending.proxy_hit_tokens is not None else
                   min(pending.curr_prompt_tokens + pending.n_output,
                       max(num_tokens - 1, 0)))
            ghost_candidates.append((eta, _SimWaiting(
                request_id=(f"pending:{pending.traj_id}:"
                            f"{pending.agent_round_next}"),
                num_tokens=num_tokens,
                arrival_step=self.sim_step, arrival_ts=eta,
                blocks_needed=max(
                    _ceil_div(num_tokens, block_size), 1),
                traj_id=pending.traj_id,
                agent_round=pending.agent_round_next,
                hit=hit, evictable=hit // block_size)))

        free = self.current_free_blocks
        duration = self._predicted_current_step_duration()
        boundary = self.predicted_step_end_ts()
        if boundary is None or boundary <= time.time():
            # With no active prefill forward, a future arrival itself wakes
            # EngineCore and becomes the first eligible schedule boundary.
            # Stage-2 targets are already waiting and therefore use now.
            boundary = (target_eta if target is not None
                        and target_waiting is None else
                        max(time.time(), self.step_wall_ts))

        for offset in range(1, max(max_steps, 1) + 1):
            step_boundary = boundary + duration * (offset - 1)
            if target_candidate is not None and target_eta <= step_boundary:
                waiting.append(target_candidate)
                target_candidate = None
                target_injected = True
            remaining_ghosts = []
            for eta, ghost in ghost_candidates:
                if eta <= step_boundary:
                    waiting.append(ghost)
                else:
                    remaining_ghosts.append((eta, ghost))
            ghost_candidates = remaining_ghosts

            authoritative_first = (
                offset == 1
                and os.environ.get(
                    "LICHT_V3_REPLAY_AUTHORITATIVE_FIRST_TIMELINE", "0") == "1"
                and bool(self.prefill_future_free))
            retained = []
            for request in running:
                if (request.computed_tokens >= request.num_tokens
                        and not request.in_decode_phase):
                    if not authoritative_first:
                        free += (_lv2_release_blocks(
                            request.num_tokens, request.admit_anchor, block_size)
                                 + request.evictable_prefix)
                else:
                    retained.append(request)
            running = retained
            free = min(max(free, 0), self.total_kv_blocks)

            chunk = self._mode_c_chunk(running, waiting)
            if authoritative_first:
                future_free = (list(self.prefill_future_free[1:])
                               + [self.total_kv_blocks])
                future_alloc = (list(self.prefill_future_alloc[1:])
                                + [0])
            else:
                future_free, future_alloc = self._build_future_timeline(
                    running, chunk, free)
            token_budget = max(self.max_num_batched_tokens, 1)
            for request in running:
                if request.in_decode_phase:
                    continue
                cap = self._running_chunk(request, token_budget, chunk)
                if cap <= 0:
                    continue
                request.computed_tokens = min(
                    request.num_tokens, request.computed_tokens + cap)
                request.last_chunk_tokens = cap
                request.r_remaining = _lv2_R_at(
                    request.num_tokens, request.computed_tokens, max(cap, 1))
                token_budget -= cap

            reservation = self._build_long_reservation(
                waiting, running, future_free)
            short_skipped = False
            long_lane_closed = False
            skipped: list[_SimWaiting] = []
            long_count = sum(
                1 for r in running if not r.in_decode_phase and
                _lv2_R_at(r.num_tokens, r.computed_tokens,
                          max(r.last_chunk_tokens, 1)) > self.lichtv2_n)
            # Sort once per simulated offset: the key fields are immutable
            # while the admit loop below only pops, so re-sorting per
            # candidate (the previous behaviour) was an accidental
            # O(Q^2 log Q) hotspot that saturated the sidecar core at deep
            # queues and starved replay (s53 2P 10rps).
            waiting.sort(key=lambda w: (
                0 if w.num_tokens - w.hit <= self.long_c else 1,
                w.arrival_ts, w.request_id))
            # Head cap: only the first few dozen candidates in admit order
            # can possibly be admitted within the 5-step horizon; deeper
            # candidates neither admit nor allocate in this timeline, so
            # skipping them is result-identical while bounding per-step
            # simulation cost at saturation-depth queues (s53: uncapped
            # O(Q) per offset saturated the sidecar core at Q~400+).
            examined = 0
            sim_head_cap = int(os.environ.get(
                "LICHT_V3_SIM_HEAD_CAP", "64"))
            while (waiting and len(running) < self.max_slots
                   and token_budget > 0):
                if examined >= sim_head_cap:
                    break
                examined += 1
                candidate = waiting.pop(0)
                is_long = candidate.num_tokens - candidate.hit > self.long_c
                if long_lane_closed and is_long:
                    skipped.append(candidate)
                    continue
                cap = self._candidate_chunk(candidate, token_budget, chunk)
                if cap <= 0 or not self._prefill_opt_can_admit(
                        w=candidate, candidate_chunk=max(cap, 1),
                        candidate_num_tokens=candidate.num_tokens,
                        candidate_hit=candidate.hit,
                        candidate_evictable_prefix=candidate.evictable,
                        future_free=future_free, future_alloc=future_alloc,
                        N=self.lichtv2_n, chunk_size=max(cap, 1),
                        block_size=block_size,
                        max_alloc_per_step=max(
                            self.max_alloc_per_step_blocks, 1),
                        long_tail_headroom=self.long_tail_headroom_blocks,
                        long_count=long_count,
                        max_long_bridge=max(self.max_long_bridge, 1),
                        sim_running=running, short_skipped=short_skipped,
                        reservation=reservation):
                    skipped.append(candidate)
                    if is_long:
                        long_lane_closed = True
                    else:
                        short_skipped = True
                    continue
                _lv2_apply_to_timeline(
                    candidate_num_tokens=candidate.num_tokens,
                    candidate_hit=candidate.hit,
                    candidate_evictable_prefix=candidate.evictable,
                    future_free=future_free, future_alloc=future_alloc,
                    N=self.lichtv2_n, chunk_size=max(cap, 1),
                    block_size=block_size)
                if candidate._is_target:
                    if collect_all:
                        admitted_offsets[candidate.request_id] = offset
                    else:
                        return offset
                token_budget -= cap
                running.append(_SimRunning(
                    request_id=candidate.request_id,
                    num_tokens=candidate.num_tokens,
                    admit_step=self.sim_step + offset,
                    r_total=_lv2_R_at(candidate.num_tokens,
                                      candidate.hit, max(cap, 1)),
                    r_remaining=_lv2_R_at(
                        candidate.num_tokens, candidate.hit + cap,
                        max(cap, 1)),
                    blocks_needed=candidate.blocks_needed,
                    computed_tokens=min(
                        candidate.num_tokens, candidate.hit + cap),
                    admit_anchor=candidate.hit, last_chunk_tokens=cap,
                    evictable_prefix=candidate.evictable))
                if reservation[0] == candidate.request_id:
                    reservation = (None, 0, -1, False)
            waiting.extend(skipped)
            free = min(max(future_free[0], 0), self.total_kv_blocks)
        return admitted_offsets if collect_all else None

    @staticmethod
    def _include_unarrived_ghosts(target: Optional[Pending]) -> bool:
        """Keep speculative competitors only for the speculative stage.

        A Stage-1 target has not reached the proxy and must be evaluated with
        other tool ETA predictions. Proxy-tokenized and Stage-2 targets are
        authoritative arrival stages; mixing still-unreturned tools into those
        queues systematically under-predicts admission. An explicit env value
        remains available for controlled A/B runs.
        """
        configured = os.environ.get(
            "LICHT_V3_REPLAY_INCLUDE_UNARRIVED_GHOSTS")
        if configured is not None:
            return configured == "1"
        return target is not None and target.arrival_hint_ts is None

    def _predicted_arrival_ts(self, pending: Pending,
                              quantile: float = 0.5) -> float:
        if pending.arrival_hint_ts is not None:
            return float(pending.arrival_hint_ts)
        margin = (self._arrival_residual(pending.bucket, quantile)
                  if self.tiering_experiment else 0.0)
        return pending.decode_finish_ts + pending.t_tool_p50_s + margin

    def _arrival_residual(self, bucket: str, quantile: float) -> float:
        samples = self.arrival_residuals.get(bucket)
        if not samples:
            samples = self.arrival_residuals.get("*")
        if not samples:
            return max(self.default_arrival_margin_s, 0.0)
        ordered = sorted(samples)
        idx = min(int(max(quantile, 0.0) * (len(ordered) - 1)),
                  len(ordered) - 1)
        return float(ordered[idx])

    def _update_arrival_residual(self, bucket: str, residual_s: float) -> None:
        if not 0.0 <= residual_s <= 300.0:
            return
        for key in (bucket, "*"):
            values = self.arrival_residuals.setdefault(key, [])
            values.append(float(residual_s))
            if len(values) > 512:
                del values[:-512]

    def _r_total(self, num_tokens: int, hit_length: int) -> int:
        """Chunked-prefill chunks needed.  Uses the prefill-synced
        chunk_size_tokens (real per-step chunk, dynamic-aware) instead of a
        hardcoded 5242, so the shadow fallback R matches prefill."""
        remaining = max(num_tokens - hit_length, 0)
        chunk = max(getattr(self, "chunk_size_tokens", 5242), 1)
        return max((remaining + chunk - 1) // chunk, 1)

    def _build_future_timeline(
            self, running: list["_SimRunning"], chunk: int,
            current_free: int) -> tuple[list[int], list[int]]:
        """Mirror Scheduler._licht_v2_build_timeline for a new step."""
        N = self.lichtv2_n
        block_size = max(self.block_size, 1)
        caps: dict[str, int] = {}
        for request in running:
            if request.computed_tokens >= request.num_tokens:
                continue
            cap = self._running_chunk(request, request.num_tokens, chunk)
            caps[request.request_id] = max(cap, 1)
        future_free = [0] * (N + 1)
        future_alloc = [0] * (N + 1)
        previous = max(min(int(current_free), self.total_kv_blocks), 0)
        for t in range(N + 1):
            delta_free = 0
            delta_alloc = 0
            for request in running:
                cap = caps.get(request.request_id)
                if cap is None:
                    continue
                rounds = _lv2_R_at(
                    request.num_tokens, request.computed_tokens, cap)
                if t < rounds:
                    blocks = _lv2_B_at(
                        request.num_tokens, request.computed_tokens, t,
                        cap, block_size)
                    delta_free -= blocks
                    delta_alloc += blocks
                elif t == rounds:
                    delta_free += (
                        _lv2_release_blocks(
                            request.num_tokens, request.admit_anchor,
                            block_size)
                        + request.evictable_prefix)
            future_free[t] = previous + delta_free
            future_alloc[t] = delta_alloc
            previous = future_free[t]
        return future_free, future_alloc

    def _mode_c_chunk(self, running: list["_SimRunning"],
                      waiting: list["_SimWaiting"]) -> int:
        if self.dynamic_mode != "C":
            return max(self.chunk_size_tokens, 0)
        longs: list[tuple[int, int]] = []
        short_count = 0
        state = [*((r.num_tokens, r.computed_tokens) for r in running),
                 *((w.num_tokens, w.hit) for w in waiting)]
        for num_tokens, computed in state:
            remaining = max(num_tokens - computed, 0)
            if remaining <= 0:
                continue
            if remaining <= self.long_c:
                short_count += 1
            else:
                longs.append((remaining, computed))
        if not longs:
            return 0
        sum_dc = sum(d * c for c, d in longs)
        sum_d = sum(d for _, d in longs)
        value = math.sqrt(self.dynamic_brb * sum_dc
                          / (max(short_count, 1) * max(sum_d, 1)))
        return max(int(value) // 16 * 16, self.dynamic_floor)

    def _candidate_chunk(self, request: "_SimWaiting",
                         token_budget: int,
                         chunk_size: Optional[int] = None) -> int:
        remaining = max(request.num_tokens - request.hit, 0)
        if remaining <= 0:
            # Production admits a fully cached prompt so it can produce the
            # output token. No prompt KV is allocated; one token is only a
            # scheduler-budget sentinel in the replay.
            return 1 if token_budget > 0 else 0
        if remaining <= self.long_c:
            cap = remaining
        else:
            cap = max(self.chunk_size_tokens if chunk_size is None
                      else chunk_size, 0)
            exact_degenerate = (
                self.dynamic_mode == "C" and cap <= 0
                and os.environ.get(
                    "LICHT_V3_REPLAY_EXACT_DEGENERATE", "0") == "1")
            if exact_degenerate:
                # Production _dyn_degenerate returns 0 for a newly admitted
                # request; zero means no cap, i.e. schedule all remaining.
                cap = remaining
            elif self.dynamic_kmax > 0:
                cap = max(cap, (remaining + self.dynamic_kmax - 1)
                          // self.dynamic_kmax)
            if cap <= 0:
                cap = remaining
        alignment = max(self.dynamic_alignment, 1)
        if alignment > 1 and cap < remaining:
            cap += (-request.hit - cap) % alignment
        cap = min(cap, remaining, token_budget)
        if alignment > 1 and cap < remaining:
            cap -= (request.hit + cap) % alignment
        return max(cap, 0)

    def _running_chunk(self, request: "_SimRunning", token_budget: int,
                       chunk_size: int) -> int:
        remaining = max(request.num_tokens - request.computed_tokens, 0)
        if remaining <= 0 or token_budget <= 0:
            return 0
        if remaining <= self.long_c:
            cap = remaining
        else:
            cap = max(chunk_size, 0)
            c0 = max(request.num_tokens - request.admit_anchor, 0)
            kmax_floor = 0
            if self.dynamic_kmax > 0:
                kmax_floor = ((c0 + self.dynamic_kmax - 1)
                              // self.dynamic_kmax)
            if (self.dynamic_mode == "C" and cap <= 0
                    and os.environ.get(
                        "LICHT_V3_REPLAY_EXACT_DEGENERATE", "0") == "1"):
                cap = max(request.last_chunk_tokens, kmax_floor)
                if cap <= 0:
                    cap = remaining
            else:
                cap = max(cap, kmax_floor)
                if cap <= 0:
                    cap = request.last_chunk_tokens or remaining
        alignment = max(self.dynamic_alignment, 1)
        if alignment > 1 and cap < remaining:
            cap += (-request.computed_tokens - cap) % alignment
        cap = min(cap, remaining, token_budget)
        if alignment > 1 and cap < remaining:
            cap -= (request.computed_tokens + cap) % alignment
        return max(cap, 0)

    def _prefill_opt_can_admit(
            self, *, w: "_SimWaiting", candidate_chunk: int,
            candidate_num_tokens: int, candidate_hit: int,
            candidate_evictable_prefix: int, future_free: list[int],
            future_alloc: list[int], N: int, chunk_size: int,
            block_size: int, max_alloc_per_step: int,
            long_tail_headroom: int, long_count: int,
            max_long_bridge: int,
            sim_running: list["_SimRunning"], short_skipped: bool,
            reservation: tuple[Optional[str], int, int, bool]) -> bool:
        remaining = max(candidate_num_tokens - candidate_hit, 0)
        if (remaining > self.long_c and self.long_theta > 0
                and self.longcap_footprint):
            current_long_blocks = sum(
                r.blocks_needed for r in sim_running
                if max(r.num_tokens - r.computed_tokens, 0) > self.long_c)
            candidate_blocks = max(
                (candidate_num_tokens + block_size - 1) // block_size, 1)
            if current_long_blocks > 0:
                # Mirror the real scheduler (s53 fix): in relax mode the real
                # admit path SKIPS the projected long-footprint theta check
                # and instead caps the CURRENT total footprint (computed-so-
                # far blocks of every running request plus the candidate's
                # hit+chunk) at relax_cap.  The previous shadow model applied
                # relax_cap to the PROJECTED full L+C footprint, which at
                # deep long-heavy queues exceeds the cap long before the
                # current footprint does, so the shadow rejected longs the
                # real scheduler admitted (stage2 recall collapsed to ~37%
                # for longbench, FN branch theta_cap).
                relax_active = (self.long_theta_relax and not short_skipped)
                if relax_active:
                    cur_total = sum(
                        (max(r.computed_tokens, 0) + block_size - 1)
                        // block_size for r in sim_running)
                    cand_current = (max(candidate_hit, 0)
                                    + max(candidate_chunk, 1)
                                    + block_size - 1) // block_size
                    if (cur_total + cand_current
                            > self.long_theta_relax_cap
                            * self.total_kv_blocks):
                        return False
                else:
                    if (current_long_blocks + candidate_blocks
                            > self.long_theta * self.total_kv_blocks):
                        return False
                if future_free and future_free[0] < candidate_blocks:
                    return False
        resv_id, resv_blocks, resv_t, resv_active = reservation
        if resv_active and w.request_id != resv_id:
            if remaining > self.long_c:
                return False
            t = min(resv_t, len(future_free) - 1)
            rounds = _lv2_R_at(candidate_num_tokens, candidate_hit,
                               max(candidate_chunk, 1))
            if (rounds > t
                    and future_free[t] - w.blocks_needed < resv_blocks):
                return False
        return _lv2_can_admit(
            candidate_num_tokens=candidate_num_tokens,
            candidate_hit=candidate_hit,
            candidate_evictable_prefix=candidate_evictable_prefix,
            future_free=future_free, future_alloc=future_alloc,
            N=N, chunk_size=max(candidate_chunk, 1),
            block_size=block_size,
            max_alloc_per_step=max_alloc_per_step,
            long_tail_headroom=long_tail_headroom,
            long_count=long_count, max_long_bridge=max_long_bridge)

    def _build_long_reservation(
            self, waiting: list["_SimWaiting"],
            running: list["_SimRunning"], future_free: list[int]
            ) -> tuple[Optional[str], int, int, bool]:
        if not self.long_reservation:
            return None, 0, -1, False
        longs = [w for w in waiting
                 if w.num_tokens - w.hit > self.long_c]
        if not longs:
            return None, 0, -1, False
        head = min(longs, key=lambda w: (w.arrival_ts, w.request_id))
        current_long = sum(
            r.blocks_needed for r in running
            if max(r.num_tokens - r.computed_tokens, 0) > self.long_c)
        if (self.long_theta > 0 and current_long > 0
                and current_long + head.blocks_needed
                > self.long_theta * self.total_kv_blocks):
            return head.request_id, head.blocks_needed, -1, False
        for t, free in enumerate(future_free):
            if free >= head.blocks_needed:
                return head.request_id, head.blocks_needed, t, True
        return head.request_id, head.blocks_needed, -1, False

    # ------------------------------------------------------------------
    # Bucket stats
    # ------------------------------------------------------------------

    def _estimate_result_tokens(self, bucket: str) -> int:
        samples = self.bucket_result_tokens.get(bucket)
        if not samples:
            return self.default_result_tokens
        sv = sorted(samples)
        return int(sv[len(sv) // 2])

    def _update_bucket_result_tokens(self, bucket: str,
                                     actual_tokens: int) -> None:
        if actual_tokens <= 0 or actual_tokens > 100_000:
            return  # sanity bound
        lst = self.bucket_result_tokens.setdefault(bucket, [])
        lst.append(int(actual_tokens))
        # Keep last 200 samples for rolling median.
        if len(lst) > 200:
            del lst[:len(lst) - 200]

    # ------------------------------------------------------------------
    # Prediction log
    # ------------------------------------------------------------------

    def _write_prediction_record(self, p: Pending) -> None:
        try:
            rec = {
                "ts": time.time(),
                "traj_id": p.traj_id,
                "agent_round_next": p.agent_round_next,
                "request_id": p.request_id,
                "bucket": p.bucket,
                # estimates
                "est_num_tokens": p.est_num_tokens,
                "est_eta_step": p.est_eta_step,
                "est_tool_time_s": p.est_tool_time_s,
                # reality (from Stage 2 + admit)
                "real_num_tokens": p.real_num_tokens,
                "real_arrival_step": p.real_arrival_step,
                "real_tool_time_s": p.real_tool_time_s,
                "real_admit_step": p.real_admit_step,
                # predictions
                "pred_k_queue_stage1": p.pred_k_queue_stage1,
                "pred_k_queue_stage2": p.pred_k_queue_stage2,
                "pred_first_eligible_step": p.pred_first_eligible_step,
                "pred_admit_offset_stage1": p.pred_admit_offset_stage1,
                "pred_admit_offset_stage2": p.pred_admit_offset_stage2,
                "actual_k_queue": p.actual_k_queue,
            }
            with open(self.pred_log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self.counters["predictions_written"] += 1
        except Exception as e:
            logger.debug("shadow pred log write failed: %s", e)


# ---------------------------------------------------------------------------
# Internal simulator dataclasses (kept private — used in _simulate_k_queue)
# ---------------------------------------------------------------------------

@dataclass
class _SimRunning:
    request_id: str
    num_tokens: int
    admit_step: int
    r_total: int
    r_remaining: int
    blocks_needed: int
    computed_tokens: int = 0
    admit_anchor: int = 0
    last_chunk_tokens: int = 0
    in_decode_phase: bool = False
    evictable_prefix: int = 0


@dataclass
class _SimWaiting:
    request_id: str
    num_tokens: int
    arrival_step: int
    arrival_ts: float
    blocks_needed: int
    traj_id: Optional[str]
    agent_round: Optional[int]
    _is_target: bool = False
    # P5: prefix-cache hit modelled on prefill (回传'd prefix).  hit =
    # tokens already cached (chunking starts after it); evictable = hit
    # blocks consumed from the free queue at admit.
    hit: int = 0
    evictable: int = 0


@dataclass
class _SimPending:
    key: tuple
    num_tokens: int
    blocks_needed: int
    eta_step: int
    is_target: bool


def _running_copy(r: RunningState) -> _SimRunning:
    return _SimRunning(
        request_id=r.request_id,
        num_tokens=r.num_tokens,
        admit_step=r.admit_step,
        r_total=r.r_total,
        r_remaining=r.r_remaining,
        blocks_needed=r.blocks_needed,
        computed_tokens=r.computed_tokens,
        admit_anchor=r.admit_anchor,
        last_chunk_tokens=r.last_chunk_tokens,
        in_decode_phase=r.in_decode_phase,
        evictable_prefix=r.evictable_prefix,
    )


# ---------------------------------------------------------------------------
# LICHTV2 admission helpers (mirror of prefill scheduler functions)
# ---------------------------------------------------------------------------

def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _lv2_R_at(num_tokens: int, current_offset: int,
              chunk_size: int) -> int:
    remaining = max(num_tokens - current_offset, 0)
    if remaining <= 0:
        return 0
    return _ceil_div(remaining, chunk_size)


def _lv2_release_blocks(num_tokens: int, num_computed_at_admit: int,
                        block_size: int) -> int:
    net = max(num_tokens - num_computed_at_admit, 0)
    return _ceil_div(net, block_size)


def _lv2_B_at(num_tokens: int, current_offset: int, t: int,
              chunk_size: int, block_size: int) -> int:
    """Blocks newly allocated by request at future step `t`, relative
    to NOW (offset = current_offset).  Mirror of _licht_v2_B_at."""
    Ri = _lv2_R_at(num_tokens, current_offset, chunk_size)
    if not (0 <= t < Ri):
        return 0
    remaining_now = max(num_tokens - current_offset, 0)
    cum_t = current_offset + min(chunk_size * (t + 1), remaining_now)
    cum_prev = current_offset + (
        min(chunk_size * t, remaining_now) if t > 0 else 0)
    return max(_ceil_div(cum_t, block_size)
               - _ceil_div(cum_prev, block_size), 0)


def _lv2_score(K: int, t_wait_s: float, a: float, b: float,
               tmax_s: float, alpha: float) -> float:
    """Mirror of LICHT prefill score (line 67 of queue_time/simulator.py).
    Higher = higher priority."""
    K = max(K, 0)
    wait_term = max(t_wait_s - tmax_s, 0.0)
    round_decay = (1.0 + K) ** (-alpha)
    return a * math.log1p(K) + b * round_decay * wait_term


def _lv2_can_admit(candidate_num_tokens: int, candidate_hit: int,
                   candidate_evictable_prefix: int,
                   future_free: list[int], future_alloc: list[int],
                   N: int, chunk_size: int, block_size: int,
                   max_alloc_per_step: int,
                   long_tail_headroom: int, long_count: int,
                   max_long_bridge: int) -> bool:
    """Mirror of _licht_v2_can_admit.  Returns True if candidate fits
    under all three LICHTV2 guards."""
    Rj = _lv2_R_at(candidate_num_tokens, candidate_hit, chunk_size)
    if Rj <= 0:
        return True  # nothing to schedule, let regular path handle
    long_tail = Rj > N
    # Guard 1: long-tail concurrency cap (only for long-tail candidates)
    if long_tail:
        if long_count + 1 > max_long_bridge:
            return False
    # Guard 2 threshold: headroom ONLY for long-tail candidates, else 0
    # (mirror of prefill's _licht_v2_can_admit line 1032-1034).
    threshold = long_tail_headroom if long_tail else 0
    cum_delta = 0
    for t in range(0, N + 1):
        if t == 0:
            cum_delta -= candidate_evictable_prefix
        bit_j = 0
        if t < Rj:
            bit_j = _lv2_B_at(candidate_num_tokens, candidate_hit, t,
                              chunk_size, block_size)
            cum_delta -= bit_j
        elif t == Rj:
            cum_delta += (_lv2_release_blocks(
                candidate_num_tokens, candidate_hit, block_size)
                + candidate_evictable_prefix)
        # Guard 2: block availability
        ff = future_free[t] if t < len(future_free) else 0
        if ff + cum_delta < threshold:
            return False
        # Guard 3: per-step alloc budget
        if t < Rj:
            fa = future_alloc[t] if t < len(future_alloc) else 0
            if fa + bit_j > max_alloc_per_step:
                return False
    return True


def _lv2_apply_to_timeline(candidate_num_tokens: int, candidate_hit: int,
                            candidate_evictable_prefix: int,
                            future_free: list[int],
                            future_alloc: list[int],
                            N: int, chunk_size: int,
                            block_size: int) -> None:
    """Mirror of _licht_v2_apply_to_timeline.  Mutates future_free /
    future_alloc IN PLACE to commit candidate's events."""
    Rj = _lv2_R_at(candidate_num_tokens, candidate_hit, chunk_size)
    if Rj <= 0:
        return
    cum_delta = 0
    for t in range(0, N + 1):
        if t == 0:
            cum_delta -= candidate_evictable_prefix
        if t < Rj:
            bit = _lv2_B_at(candidate_num_tokens, candidate_hit, t,
                            chunk_size, block_size)
            cum_delta -= bit
            if t < len(future_alloc):
                future_alloc[t] += bit
        elif t == Rj:
            cum_delta += (_lv2_release_blocks(
                candidate_num_tokens, candidate_hit, block_size)
                + candidate_evictable_prefix)
        if t < len(future_free):
            future_free[t] += cum_delta
