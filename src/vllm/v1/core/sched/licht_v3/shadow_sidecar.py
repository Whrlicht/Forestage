# SPDX-License-Identifier: Apache-2.0
"""Out-of-process LICHT-V3 tool-time and next-step predictor."""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from vllm.logger import init_logger

from .features_adapter import get_tokenizer
from .predictors import ToolTimePredictorWrapper
from .shadow_scheduler import ShadowScheduler
from .step_event import decode_step_event
from .tiering_intent import TieringIntent, encode_intent_batch

logger = init_logger(__name__)


class PredictorSidecar:
    def __init__(self, *, step_sub_addr: str, tool_bind_addr: str,
                 predictor_dir: str, model: str, tokenizer_mode: str,
                 trust_remote_code: bool, tokenizer_revision: str | None,
                 event_log: str, snapshot_log: str = "",
                 intent_bind_addr: str = ""):
        import zmq
        self._zmq = zmq
        self._stop = False
        self._ctx = zmq.Context()
        self._step_sub = self._ctx.socket(zmq.SUB)
        self._step_sub.setsockopt(zmq.LINGER, 0)
        self._step_sub.setsockopt(zmq.RCVHWM, 16)
        self._step_sub.setsockopt_string(zmq.SUBSCRIBE, "")
        self._step_sub.connect(step_sub_addr)
        self._tool_pull = self._ctx.socket(zmq.PULL)
        self._tool_pull.setsockopt(zmq.LINGER, 0)
        self._tool_pull.setsockopt(zmq.RCVHWM, 4096)
        self._tool_pull.bind(tool_bind_addr)
        self._intent_pub = None
        if intent_bind_addr:
            self._intent_pub = self._ctx.socket(zmq.PUB)
            self._intent_pub.setsockopt(zmq.LINGER, 0)
            self._intent_pub.setsockopt(zmq.SNDHWM, 2)
            self._intent_pub.bind(intent_bind_addr)

        def tokenizer_provider():
            return get_tokenizer(model, tokenizer_mode, trust_remote_code,
                                 tokenizer_revision)

        self.tool_predictor = ToolTimePredictorWrapper.from_run_dir(
            predictor_dir, tokenizer_provider=tokenizer_provider)
        # Pay the lazy tokenizer construction cost while the model workers are
        # starting, not on the first real decode-finish event.  This process is
        # isolated from both engine processes, so startup warmup cannot hold an
        # engine GIL or delay a scheduler step.
        warm_started = time.perf_counter()
        self._tokenizer = None
        try:
            self._tokenizer = tokenizer_provider()
            logger.info("LICHTV3 sidecar tokenizer warmup_ms=%.1f",
                        (time.perf_counter() - warm_started) * 1000.0)
        except Exception as e:
            logger.warning("LICHTV3 sidecar tokenizer warmup failed: %s", e)
        self.shadow = ShadowScheduler(sub_addr="")
        self.event_log = Path(event_log)
        self.event_log.parent.mkdir(parents=True, exist_ok=True)
        self.event_log.write_text("")
        snapshot_log = (snapshot_log
                        or os.environ.get("LICHT_V3_SHADOW_SNAPSHOT_LOG", ""))
        self.snapshot_log = Path(snapshot_log) if snapshot_log else None
        if self.snapshot_log is not None:
            self.snapshot_log.parent.mkdir(parents=True, exist_ok=True)
            self.snapshot_log.write_text("")
        self.last_round: dict[str, tuple[dict, float]] = {}
        self.stage2_predictions: dict[str, tuple[int, bool]] = {}
        # Suppress duplicate HTTP/proxy notifications for the same real round.
        # Stage 2 may still re-probe CPU residency: without pinning, a useful
        # proxy promotion can be evicted again before admission.
        self._proxy_ssd_intents: dict[tuple[str, int], float] = {}
        self._token_state_lock = threading.Lock()
        self._prompt_tokens: dict[tuple[str, int], list[int]] = {}
        # Exact prompt hashes may arrive several steps before the configured
        # SSD promotion horizon. Retain them in the isolated sidecar so a
        # later Stage-2 N+1 refresh can publish an exact HASH intent instead
        # of falling back to a lower-confidence job manifest.
        self._prompt_hashes: dict[tuple[str, int], tuple[int, ...]] = {}
        self._actual_round_chains: dict[tuple[str, int], list[int]] = {}
        self._pending_output_tokens: dict[tuple[str, int], list[int]] = {}
        self._admitted_rounds: dict[tuple[str, int], float] = {}
        self._tokenize_manifest_fallbacks: dict[
            tuple[str, int], TieringIntent] = {}
        self._arrival_tokenize_q: "queue.Queue" = queue.Queue(maxsize=4096)
        self._arrival_tokenize_stop = threading.Event()
        self._arrival_tokenize_thread = threading.Thread(
            target=self._arrival_tokenize_loop, daemon=True,
            name="LichtV3-ProxyTokenizer")
        self._trace_intents = (
            os.environ.get("LICHT_V3_SHADOW_TRACE_INTENTS", "0") == "1")
        # Keep N+5 replay/metrics, but bound actual SSD->CPU speculation to a
        # smaller default window so distant predictions do not occupy arena.
        self._ssd_promote_horizon = min(max(int(os.environ.get(
            "LICHT_V3_SHADOW_SSD_PROMOTE_HORIZON", "3")), 1), 5)
        self._device_staging_enabled = (
            os.environ.get(
                "LICHT_V3_SHADOW_DEVICE_STAGING_ENABLE", "0") == "1")
        self._tokenized_prefetch_enabled = (
            os.environ.get("LICHT_V3_PREFILL_TOKENIZED_HINT", "1") == "1")
        # Read-only views of the same content-address tables used by the
        # producer scheduler.  They are opened lazily on the tokenizer thread
        # after the workers have created their metadata, never on an engine
        # or proxy hot path.
        self._cpu_probe_store = None
        self._ssd_probe_store = None
        self._cache_probe_last_open = 0.0
        self.counters = {"steps": 0, "rounds": 0, "tools": 0,
                         "no_tool": 0, "errors": 0,
                         "intent_batches": 0, "intent_drops": 0,
                         "tokenize_queued": 0, "tokenize_dropped": 0,
                         "tokenize_ok": 0, "tokenize_failed": 0}
        self._arrival_tokenize_thread.start()
        logger.info("LICHTV3 sidecar ready step_sub=%s tool_bind=%s",
                    step_sub_addr, tool_bind_addr)

    def stop(self, *_args) -> None:
        self._stop = True

    def _write(self, record: dict) -> None:
        # Keep one appending handle instead of open/close per record: at
        # saturation the stage2 loops emit thousands of records per second
        # and per-record open() was a measurable share of the sidecar core
        # (s53). flush() keeps the file tailable for live analysis.
        try:
            f = getattr(self, "_event_log_fh", None)
            if f is None or f.closed:
                f = self.event_log.open("a")
                self._event_log_fh = f
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
            f.flush()
        except Exception:
            pass

    def _publish_intents(self, intents: list[TieringIntent]) -> bool:
        intents = [
            intent for intent in intents
            if (str(intent.action) not in (
                "PROMOTE_SSD_TO_CPU", "PROMOTE_HASHES_SSD_TO_CPU")
                or int(intent.admit_offset) <= self._ssd_promote_horizon)
        ]
        if self._intent_pub is None or not intents:
            return False
        try:
            self._intent_pub.send(
                encode_intent_batch(intents), flags=self._zmq.NOBLOCK)
            self.counters["intent_batches"] += 1
            if self._trace_intents:
                logger.info("shadow intent published count=%d actions=%s",
                            len(intents),
                            [intent.action for intent in intents])
            return True
        except Exception as e:
            self.counters["intent_drops"] += 1
            if self._trace_intents:
                logger.info("shadow intent publish dropped: %s", e)
            return False

    def _queue_arrival_tokenization(self, event: dict) -> bool:
        has_tokens = isinstance(event.get("prompt_token_ids"), list)
        if (not has_tokens
                and (getattr(self, "_tokenizer", None) is None
                     or not event.get("chat_payload"))):
            return False
        try:
            self._arrival_tokenize_q.put_nowait(dict(event))
            self.counters["tokenize_queued"] += 1
            return True
        except queue.Full:
            self.counters["tokenize_dropped"] += 1
            return False

    def _tokenize_chat_payload(self, payload: dict) -> list[int]:
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError("arrival hint has no chat messages")
        kwargs = dict(payload.get("chat_template_kwargs") or {})
        kwargs.update({
            "tokenize": True,
            "add_generation_prompt": bool(
                payload.get("add_generation_prompt", True)),
            "continue_final_message": bool(
                payload.get("continue_final_message", False)),
        })
        for key in ("tools", "documents", "chat_template"):
            if payload.get(key) is not None:
                kwargs[key] = payload[key]
        tokens = self._tokenizer.apply_chat_template(messages, **kwargs)
        if hasattr(tokens, "tolist"):
            tokens = tokens.tolist()
        if (isinstance(tokens, list) and len(tokens) == 1
                and isinstance(tokens[0], list)):
            tokens = tokens[0]
        if not isinstance(tokens, list):
            raise TypeError("chat template did not return token ids")
        return [int(token) for token in tokens]

    def _remember_decode_chain(self, job_id: str, agent_round: int,
                               output_tokens: list[int]) -> None:
        key = (str(job_id), int(agent_round))
        with self._token_state_lock:
            prompt = self._prompt_tokens.get(key)
            if prompt is None:
                self._pending_output_tokens[key] = list(output_tokens)
                return
            self._actual_round_chains[key] = prompt + list(output_tokens)

    @staticmethod
    def _block_aligned_lcp(previous: list[int], current: list[int],
                           block_size: int) -> int:
        lcp = 0
        for old, new in zip(previous, current):
            if old != new:
                break
            lcp += 1
        return (lcp // max(int(block_size), 1)) * max(int(block_size), 1)

    def _ensure_cache_probe_stores(self) -> None:
        if not self.shadow.tiering_experiment:
            return
        now = time.monotonic()
        if (self._cpu_probe_store is not None
                and self._ssd_probe_store is not None):
            return
        if now - self._cache_probe_last_open < 1.0:
            return
        self._cache_probe_last_open = now
        from .arena_lru_store import LruArenaStore
        if self._cpu_probe_store is None:
            cpu_path = os.environ.get(
                "LICHT_V3_SHADOW_CPU_ARENA_PATH", "/dev/shm/licht_round_kv")
            try:
                with open(os.path.join(cpu_path, "_arena_meta.json")) as f:
                    meta = json.load(f)
                self._cpu_probe_store = LruArenaStore.open_or_create(
                    cpu_path, num_slots=int(meta["num_slots"]),
                    block_size=int(meta["block_size"]), wait_timeout_s=1.0)
            except Exception:
                self._cpu_probe_store = None
        if self._ssd_probe_store is None:
            try:
                from .ssd_tier import SsdTier
                meta_path = os.environ.get(
                    "LICHT_SSD_META_PATH", "/dev/shm/licht_ssd_meta")
                meta = SsdTier.read_meta(meta_path)
                if meta:
                    self._ssd_probe_store = LruArenaStore.open_or_create(
                        meta_path, num_slots=int(meta["num_slots"]),
                        block_size=int(meta["block_size"]),
                        wait_timeout_s=1.0)
            except Exception:
                self._ssd_probe_store = None

    @staticmethod
    def _resolve_tiered_hash_hit(hashes: list[int], valid_tokens: int,
                                 block_size: int, cpu_store,
                                 ssd_store) -> tuple[int, int, int]:
        """Return (hit_tokens, cpu_blocks, ssd_blocks), contiguous only."""
        if not hashes:
            return 0, 0, 0
        cpu_blocks = 0
        if cpu_store is not None:
            result = cpu_store.resolve_range_hashed(hashes, 0)
            if result is not None:
                cpu_blocks = min(int(result[0]), len(hashes))
        end = cpu_blocks
        if end < len(hashes) and ssd_store is not None:
            result = ssd_store.resolve_range_hashed(hashes[end:], end)
            if result is not None:
                end = min(int(result[0]), len(hashes))
        ssd_blocks = max(end - cpu_blocks, 0)
        hit_tokens = (int(valid_tokens) if end == len(hashes)
                      else end * max(int(block_size), 1))
        return min(hit_tokens, int(valid_tokens)), cpu_blocks, ssd_blocks

    def _probe_global_cache(self, prompt_tokens: list[int]
                            ) -> tuple[int, list[int], int, int, bool]:
        """Probe the production CPU+SSD hash tables for an exact prefix."""
        from .arena_block_hash import block_hashes
        from .arena_lru_store import pad_partial_block_tokens
        block_size = max(int(self.shadow.block_size), 1)
        valid_tokens = len(prompt_tokens)
        if valid_tokens <= 0:
            return 0, [], 0, 0, False
        padded = pad_partial_block_tokens(
            prompt_tokens, valid_tokens, block_size)
        hashes = block_hashes(
            padded, block_size, len(padded) // block_size)
        self._ensure_cache_probe_stores()
        probe_available = (self._cpu_probe_store is not None
                           or self._ssd_probe_store is not None)
        hit, cpu_blocks, ssd_blocks = self._resolve_tiered_hash_hit(
            hashes, valid_tokens, block_size,
            self._cpu_probe_store, self._ssd_probe_store)
        return hit, hashes, cpu_blocks, ssd_blocks, probe_available

    def _arrival_tokenize_loop(self) -> None:
        while not self._arrival_tokenize_stop.is_set():
            try:
                event = self._arrival_tokenize_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if event is None:
                return
            started = time.perf_counter()
            try:
                job_id = str(event["job_id"])
                agent_round = int(event.get("agent_round", 0) or 0)
                supplied_tokens = event.get("prompt_token_ids")
                token_source = ("prefill_api" if isinstance(
                    supplied_tokens, list) else "sidecar_tokenizer")
                prompt_tokens = (
                    [int(token) for token in supplied_tokens]
                    if isinstance(supplied_tokens, list) else
                    self._tokenize_chat_payload(
                        dict(event.get("chat_payload") or {})))
                key = (job_id, agent_round)
                with self._token_state_lock:
                    self._prompt_tokens[key] = prompt_tokens
                    output = self._pending_output_tokens.pop(key, None)
                    if output is not None:
                        self._actual_round_chains[key] = (
                            prompt_tokens + output)
                    previous = self._actual_round_chains.get(
                        (job_id, agent_round - 1))
                    already_admitted = key in self._admitted_rounds
                    # Only the immediately previous chain is required for
                    # block-LCP. Bound memory for long agent trajectories.
                    cutoff = agent_round - 1
                    for mapping in (self._prompt_tokens,
                                    self._prompt_hashes,
                                    self._actual_round_chains,
                                    self._pending_output_tokens):
                        stale = [stored_key for stored_key in mapping
                                 if stored_key[0] == job_id
                                 and stored_key[1] < cutoff]
                        for stored_key in stale:
                            mapping.pop(stored_key, None)
                block_size = max(int(self.shadow.block_size), 1)
                lcp_hit_tokens = (self._block_aligned_lcp(
                    previous, prompt_tokens, block_size)
                    if previous is not None else 0)
                cache_probe_started = time.perf_counter()
                (global_hit, prompt_hashes, cpu_hit_blocks, ssd_hit_blocks,
                 cache_probe_available) = self._probe_global_cache(prompt_tokens)
                # Once the production tables are open they are authoritative:
                # token equality alone does not prove the KV is still resident.
                # LCP remains only a startup fallback while metadata is absent.
                hit_tokens = (global_hit if cache_probe_available
                              else lcp_hit_tokens)
                cache_probe_s = time.perf_counter() - cache_probe_started
                if already_admitted:
                    with self._token_state_lock:
                        self._tokenize_manifest_fallbacks.pop(key, None)
                    self.counters["tokenize_ok"] += 1
                    self._write({
                        "kind": "proxy_tokenized_arrival", "ts": time.time(),
                        "traj_id": job_id, "agent_round": agent_round,
                        "num_prompt_tokens": len(prompt_tokens),
                        "hit_tokens": hit_tokens,
                        "lcp_hit_tokens": lcp_hit_tokens,
                        "cpu_hit_blocks": cpu_hit_blocks,
                        "ssd_hit_blocks": ssd_hit_blocks,
                        "cache_probe_s": cache_probe_s,
                        "cache_probe_available": cache_probe_available,
                        "history_available": previous is not None,
                        "tokenize_s": time.perf_counter() - started,
                        "skip_reason": "ALREADY_ADMITTED",
                    })
                    continue
                with self._token_state_lock:
                    self._prompt_hashes[key] = tuple(
                        int(value) for value in prompt_hashes)
                detail = self.shadow.on_tokenized_arrival(
                    job_id, agent_round,
                    float(event.get(
                        "proxy_recv_ts",
                        event.get("arrival_time", time.time()))),
                    len(prompt_tokens), hit_tokens)
                hash_intent_published = False
                if (agent_round > 0 and prompt_hashes
                        and detail.get("admit_within_5_global_steps")):
                    eligible = int(detail.get("steps_until_eligible") or 1)
                    admit = int(detail.get("admit_offset") or 1)
                    offset = min(max(eligible + admit - 1, 1), 5)
                    duration = max(
                        self.shadow._predicted_current_step_duration(), 0.001)
                    need_ts = self.shadow.predicted_step_end_ts()
                    if need_ts is None or need_ts <= time.time():
                        need_ts = time.time() + offset * duration
                    else:
                        need_ts += max(offset - 1, 0) * duration
                    need_ts = max(
                        need_ts,
                        time.time() + max(float(os.environ.get(
                            "LICHT_V3_PROXY_HINT_TTL_S", "5.0")), 0.1))
                    hash_intent_published = self._publish_intents([
                        TieringIntent(
                            action="PROMOTE_HASHES_SSD_TO_CPU",
                            job_id=job_id, agent_round=agent_round,
                            source_step=self.shadow.sim_step,
                            admit_offset=offset,
                            predicted_need_ts=float(need_ts),
                            generation=self.shadow.sim_step,
                            prefix_blocks=len(prompt_hashes),
                            block_hashes=tuple(prompt_hashes))])
                    if hash_intent_published:
                        self._proxy_ssd_intents[(job_id, agent_round)] = (
                            time.time())
                self.counters["tokenize_ok"] += 1
                with self._token_state_lock:
                    self._tokenize_manifest_fallbacks.pop(key, None)
                self._write({
                    "kind": "proxy_tokenized_arrival", "ts": time.time(),
                    "traj_id": job_id, "agent_round": agent_round,
                    "num_prompt_tokens": len(prompt_tokens),
                    "hit_tokens": hit_tokens,
                    "lcp_hit_tokens": lcp_hit_tokens,
                    "cpu_hit_blocks": cpu_hit_blocks,
                    "ssd_hit_blocks": ssd_hit_blocks,
                    "cache_probe_s": cache_probe_s,
                    "token_source": token_source,
                    "cache_probe_available": cache_probe_available,
                    "hash_intent_published": hash_intent_published,
                    "history_available": previous is not None,
                    "tokenize_s": time.perf_counter() - started,
                    "source_step": self.shadow.sim_step,
                    "predicted_admit_offset": detail.get("admit_offset"),
                    "predicted_next_step": detail.get(
                        "admit_next_global_step"),
                    "predicted_within_5": detail.get(
                        "admit_within_5_global_steps"),
                })
            except Exception as e:
                self.counters["tokenize_failed"] += 1
                fallback = None
                try:
                    failed_key = (str(event["job_id"]), int(
                        event.get("agent_round", 0) or 0))
                    with self._token_state_lock:
                        fallback = self._tokenize_manifest_fallbacks.pop(
                            failed_key, None)
                except Exception:
                    failed_key = None
                if fallback is not None and self._publish_intents([fallback]):
                    self._proxy_ssd_intents[fallback.key()] = time.time()
                    self._write({
                        "kind": "ssd_promote_intent", "ts": time.time(),
                        "source": "tokenization_fallback",
                        "traj_id": fallback.job_id,
                        "agent_round": fallback.agent_round,
                        "source_step": fallback.source_step,
                        "intent_offset": fallback.admit_offset,
                        "prefix_blocks": fallback.prefix_blocks,
                        "predicted_need_ts": fallback.predicted_need_ts,
                        "published": True,
                    })
                if self._trace_intents:
                    logger.info("proxy arrival tokenization failed: %s", e)

    def _on_decode_finish(self, event: dict) -> None:
        event_started = time.perf_counter()
        queue_delay_s = max(time.time() - float(event["decode_finish_ts"]),
                            0.0)
        self.counters["rounds"] += 1
        job_id = str(event["job_id"])
        self._remember_decode_chain(
            job_id, int(event.get("agent_round", 0) or 0),
            [int(token) for token in event.get("output_token_ids", [])])
        previous = self.last_round.pop(job_id, None)
        if previous is not None:
            previous_tc, previous_finish = previous
            measured = max(float(event["arrival_time"]) - previous_finish,
                           0.0)
            self.tool_predictor.observe_for_job(job_id, previous_tc, measured)

        request = SimpleNamespace(
            request_id=event["request_id"], job_id=job_id,
            output_token_ids=event.get("output_token_ids", []))
        tc = self.tool_predictor.extract_tool_call_for_request(request)
        if tc is None:
            self.counters["no_tool"] += 1
            return
        prediction = self.tool_predictor.predict_full_for_request(request,
                                                                  tc=tc)
        inference_s = time.perf_counter() - event_started
        if prediction is None:
            self.counters["no_tool"] += 1
            return
        self.counters["tools"] += 1
        finish_ts = float(event["decode_finish_ts"])
        self.last_round[job_id] = (tc, finish_ts)
        output_count = len(event.get("output_token_ids", []))
        k = self.shadow.on_decode_finish(
            traj_id=str(event["traj_id"]),
            agent_round_curr=int(event["agent_round"]),
            decode_finish_ts=finish_ts,
            curr_prompt_tokens=int(event["num_prompt_tokens"]),
            n_output=output_count,
            t_tool_p50_s=float(prediction["p50"]),
            t_tool_p95_s=float(prediction["p95"]),
            bucket=str(prediction["bucket"]),
        )
        pending = self.shadow.pendings.get(
            (str(event["traj_id"]), int(event["agent_round"]) + 1))
        if pending is not None:
            first = pending.pred_first_eligible_step
            steps_until = (None if first is None else
                           first - self.shadow.sim_step)
            detail = {
                "predicted_arrival_ts": self.shadow._predicted_arrival_ts(
                    pending),
                "first_eligible_step": first,
                "steps_until_eligible": steps_until,
                "admit_offset": pending.pred_admit_offset_stage1,
                "admit_within_5_global_steps": (
                    steps_until is not None and steps_until <= 5
                    and pending.pred_admit_offset_stage1 is not None
                    and (steps_until + pending.pred_admit_offset_stage1 - 1)
                    <= 5),
                "admit_within_5_eligible_steps": (
                    pending.pred_admit_offset_stage1 is not None
                    and pending.pred_admit_offset_stage1 <= 5),
                "horizon_complete": (
                    steps_until is not None and steps_until <= 5),
            }
        else:
            detail = {}
        self._write({
            "kind": "stage1", "ts": time.time(),
            "request_id": event["request_id"],
            "traj_id": event["traj_id"],
            "agent_round_next": int(event["agent_round"]) + 1,
            "tool_p50_s": float(prediction["p50"]),
            "tool_p95_s": float(prediction["p95"]),
            "tool_source": prediction["source"],
            "sidecar_queue_delay_s": queue_delay_s,
            "sidecar_inference_s": inference_s,
            "predicted_next_step_admit": k == 1,
            "predicted_arrival_ts": detail.get("predicted_arrival_ts"),
            "predicted_first_eligible_step": detail.get(
                "first_eligible_step"),
            "steps_until_eligible": detail.get("steps_until_eligible"),
            "predicted_admit_offset": detail.get("admit_offset"),
            "predicted_within_5_global_steps": detail.get(
                "admit_within_5_global_steps"),
            "predicted_within_5_eligible_steps": detail.get(
                "admit_within_5_eligible_steps"),
            "horizon_complete": detail.get("horizon_complete", False),
        })
        if (self.shadow.tiering_experiment and self._intent_pub is not None
                and os.environ.get(
                    "LICHT_V3_STAGE1_DIRECT_ENABLE", "0") == "1"
                and pending is not None
                and pending.pred_admit_offset_stage1 == 1):
            conservative_arrival = (
                finish_ts + float(prediction["p95"])
                + self.shadow._arrival_residual(str(prediction["bucket"]),
                                                0.9))
            step_end = self.shadow.predicted_step_end_ts()
            now = time.time()
            if step_end is None or step_end <= now:
                # Idle prefill: the returning request wakes the first eligible
                # schedule, so the conservative arrival itself is the need
                # deadline and idle tool time is useful transfer headroom.
                step_end = conservative_arrival
            min_lead = float(os.environ.get(
                "LICHT_V3_STAGE1_DIRECT_MIN_LEAD_S", "0.05"))
            timing_ok = (conservative_arrival <= step_end
                         and step_end - now >= min_lead)
            if timing_ok:
                self._publish_intents([TieringIntent(
                    action="DIRECT_TO_PREFILL", job_id=job_id,
                    agent_round=int(event["agent_round"]) + 1,
                    source_step=self.shadow.sim_step, admit_offset=1,
                    predicted_need_ts=float(step_end),
                    generation=self.shadow.sim_step,
                    prefix_blocks=max(
                        (int(event["num_prompt_tokens"]) + output_count)
                        // max(self.shadow.block_size, 1), 0))])
            elif self._trace_intents:
                logger.info(
                    "shadow stage1 direct skipped job=%s conservative=%.6f "
                    "need=%.6f now=%.6f min_lead=%.3f",
                    job_id[:32], conservative_arrival, step_end, now,
                    min_lead)

    def _on_step_event(self, encoded: bytes) -> None:
        if self.snapshot_log is not None:
            try:
                # ``encoded`` already is one compact JSON object.  Keeping the
                # raw publisher payload makes offline replay independent of
                # future changes to the sidecar's derived logs.
                with self.snapshot_log.open("ab") as f:
                    f.write(encoded.rstrip(b"\n") + b"\n")
            except Exception:
                pass
        event = decode_step_event(encoded)
        admitted_now = {r.request_id for r in event.admitted}
        admitted_keys = {
            (str(r.traj_id), int(r.agent_round or 0))
            for r in event.admitted if r.traj_id is not None
        }
        now = time.time()
        with self._token_state_lock:
            for key in admitted_keys:
                self._admitted_rounds[key] = now
                self._prompt_hashes.pop(key, None)
            self._admitted_rounds = {
                key: admitted for key, admitted in self._admitted_rounds.items()
                if now - admitted <= 300.0
            }
        self._proxy_ssd_intents = {
            key: created for key, created in self._proxy_ssd_intents.items()
            if key not in admitted_keys and now - created <= 300.0
        }
        for request_id, (source_step, prediction) in list(
                self.stage2_predictions.items()):
            consecutive = event.step_id == source_step + 1
            self._write({
                "kind": "stage2_truth", "ts": time.time(),
                "source_step": source_step,
                "truth_step": event.step_id,
                "request_id": request_id,
                "predicted_next_step_admit": prediction,
                "actual_next_step_admit": (
                    request_id in admitted_now if consecutive else None),
                "truth_valid": consecutive,
            })
        self.stage2_predictions.clear()
        self.shadow.on_step_event(event)
        if self.shadow.tiering_experiment:
            waiting_horizons = self.shadow.predict_waiting_horizons(
                max_steps=5)
        else:
            waiting_horizons = {}
            for request in event.waiting_now:
                legacy = self.shadow.predict_waiting_request(
                    request.request_id)
                if legacy is not None:
                    waiting_horizons[request.request_id] = {
                        "first_eligible_step": event.step_id + 1,
                        "admit_offset": 1 if legacy else None,
                        "admit_next_eligible_step": bool(legacy),
                        "admit_within_5_eligible_steps": bool(legacy),
                        "horizon_complete": False,
                    }
        intents = []
        for request in event.waiting_now:
            horizon = waiting_horizons.get(request.request_id)
            if horizon is None:
                continue
            prediction = bool(horizon["admit_next_eligible_step"])
            request_key = (str(request.traj_id),
                           int(request.agent_round or 0))
            with self._token_state_lock:
                exact_hashes = (
                    tuple(self._prompt_hashes.get(request_key, ()))
                    if int(request.agent_round or 0) > 0 else ())
            self.stage2_predictions[request.request_id] = (
                event.step_id, prediction)
            self._write({
                "kind": "stage2", "ts": time.time(),
                "source_step": event.step_id,
                "request_id": request.request_id,
                "traj_id": request.traj_id,
                "agent_round": request.agent_round,
                "predicted_next_step_admit": prediction,
                "predicted_first_eligible_step": horizon[
                    "first_eligible_step"],
                "predicted_admit_offset": horizon["admit_offset"],
                "predicted_within_5_eligible_steps": horizon[
                    "admit_within_5_eligible_steps"],
                "horizon_complete": horizon["horizon_complete"],
                "exact_hashes_available": bool(exact_hashes),
            })
            if (self.shadow.tiering_experiment
                    and not self._early_eager_mode()
                    and horizon["horizon_complete"]
                    and horizon["admit_offset"] is not None
                    and request.traj_id):
                offset = int(horizon["admit_offset"])
                action = (
                    "PROMOTE_HASHES_SSD_TO_CPU" if exact_hashes else
                    "DIRECT_TO_PREFILL"
                    if offset == 1 and self._device_staging_enabled else
                    "PROMOTE_SSD_TO_CPU")
                historical_tokens = int(request.hit_length)
                pending = (self.shadow.pendings.get(
                    (str(request.traj_id), int(request.agent_round or 0)))
                           if request.traj_id else None)
                if pending is not None:
                    historical_tokens = max(
                        historical_tokens,
                        pending.curr_prompt_tokens + pending.n_output)
                predicted_step_s = max(
                    self.shadow._predicted_current_step_duration(),
                    event.sec_per_step_recent, 0.001)
                intents.append(TieringIntent(
                    action=action, job_id=str(request.traj_id),
                    agent_round=int(request.agent_round or 0),
                    source_step=event.step_id, admit_offset=offset,
                    predicted_need_ts=(event.step_wall_ts
                                       + offset * predicted_step_s),
                    generation=event.step_id,
                    prefix_blocks=max(
                        len(exact_hashes) if exact_hashes else
                        historical_tokens // max(event.block_size, 1), 0),
                    block_hashes=exact_hashes))
        self._publish_intents(intents)

    def _early_eager_mode(self) -> bool:
        # A6 ablation (s53): early-eager = eager semantics at arrival-hint
        # visibility.  Promote on every proxy arrival with a naive immediate
        # deadline; no replay prediction, no step-driven refresh (stage-2).
        cached = getattr(self, "_early_eager_cached", None)
        if cached is None:
            cached = os.environ.get(
                "LICHT_V3_PREFETCH_TIMING",
                "off").strip().lower() == "early_eager"
            self._early_eager_cached = cached
        return cached

    def _on_arrival_hint(self, event: dict) -> None:
        if not self.shadow.tiering_experiment:
            return
        job_id = str(event.get("job_id") or event.get("traj_id") or "")
        agent_round = int(event.get("agent_round", 0) or 0)
        if not job_id:
            return
        if agent_round <= 0:
            self._queue_arrival_tokenization(event)
            return
        intent_key = (job_id, agent_round)
        if intent_key in self._proxy_ssd_intents:
            self._queue_arrival_tokenization(event)
            self._write({
                "kind": "ssd_promote_intent", "ts": time.time(),
                "source": "proxy_arrival", "traj_id": job_id,
                "agent_round": agent_round, "published": False,
                "skip_reason": "PROXY_DEDUP",
            })
            return
        if self._early_eager_mode():
            detail = None
        else:
            detail = self.shadow.on_arrival_hint(
                job_id, agent_round,
                float(event.get("proxy_recv_ts", time.time())))
        pending = self.shadow.pendings.get((job_id, agent_round))
        global_offset = None
        if (detail is not None
                and detail.get("steps_until_eligible") is not None
                and detail.get("admit_offset") is not None):
            global_offset = (int(detail["steps_until_eligible"])
                             + int(detail["admit_offset"]) - 1)
        self._write({
            "kind": "stage1_arrival_hint", "ts": time.time(),
            "traj_id": job_id, "agent_round": agent_round,
            "source_step": self.shadow.sim_step,
            "predicted_admit_offset_global": global_offset,
            "predicted_within_5_global_steps": (
                global_offset is not None and global_offset <= 5),
            "scheduler_replay_available": detail is not None,
        })
        # A real proxy arrival is authoritative evidence that a reusable
        # multi-round request is on its way to this prefill. At high load the
        # conservative replay often cannot place it within five steps, but
        # SSD->CPU still has useful lead time. Replay therefore controls only
        # priority metadata here, not whether the best-effort promotion runs.
        intent_offset = min(max(int(global_offset or 5), 1), 5)
        duration = max(self.shadow._predicted_current_step_duration(), 0.001)
        need_ts = self.shadow.predicted_step_end_ts()
        if need_ts is None or need_ts <= time.time():
            need_ts = time.time() + intent_offset * duration
        else:
            need_ts += max(intent_offset - 1, 0) * duration
        if self._early_eager_mode():
            # Naive timing: only the TTL floor below protects the blocks.
            intent_offset = 1
            need_ts = time.time()
        # The proxy hint precedes EngineCore input-drain. Keep only the CPU
        # promotion intent alive across that gap; device staging has its own
        # much tighter deadline path.
        hint_ttl = float(os.environ.get(
            "LICHT_V3_PROXY_HINT_TTL_S", "5.0"))
        need_ts = max(need_ts, time.time() + max(hint_ttl, 0.1))
        historical_tokens = 0
        if pending is not None:
            historical_tokens = max(
                int(pending.curr_prompt_tokens) + int(pending.n_output), 0)
        block_size = max(int(getattr(self.shadow, "block_size", 128)), 1)
        # Exact prompt hashes arrive from the isolated tokenizer in tens of
        # milliseconds. Avoid queueing an earlier low-confidence MANIFEST for
        # the same round; retain MANIFEST only when tokenization cannot even
        # be queued (missing payload/tokenizer or queue pressure).
        manifest_intent = TieringIntent(
            action="PROMOTE_SSD_TO_CPU", job_id=job_id,
            agent_round=agent_round, source_step=self.shadow.sim_step,
            admit_offset=intent_offset, predicted_need_ts=float(need_ts),
            generation=self.shadow.sim_step,
            prefix_blocks=historical_tokens // block_size)
        tokenized_enabled = getattr(
            self, "_tokenized_prefetch_enabled", True)
        if tokenized_enabled:
            with self._token_state_lock:
                self._tokenize_manifest_fallbacks[intent_key] = manifest_intent
        tokenization_queued = self._queue_arrival_tokenization(event)
        if not tokenization_queued:
            with self._token_state_lock:
                self._tokenize_manifest_fallbacks.pop(intent_key, None)
        defer_to_hash = tokenized_enabled and tokenization_queued
        published = False
        if not defer_to_hash:
            published = self._publish_intents([manifest_intent])
        if published:
            self._proxy_ssd_intents[intent_key] = time.time()
        self._write({
            "kind": "ssd_promote_intent", "ts": time.time(),
            "source": "proxy_arrival", "traj_id": job_id,
            "agent_round": agent_round, "source_step": self.shadow.sim_step,
            "replay_offset": global_offset, "intent_offset": intent_offset,
            "prefix_blocks": historical_tokens // block_size,
            "predicted_need_ts": float(need_ts), "published": published,
            "deferred_to_hash": defer_to_hash,
        })

    def run(self) -> None:
        zmq = self._zmq
        poller = zmq.Poller()
        poller.register(self._step_sub, zmq.POLLIN)
        poller.register(self._tool_pull, zmq.POLLIN)
        while not self._stop:
            for socket, _ in poller.poll(200):
                try:
                    if socket is self._step_sub:
                        self._on_step_event(self._step_sub.recv())
                        self.counters["steps"] += 1
                    else:
                        event = self._tool_pull.recv_pyobj()
                        if event.get("kind") == "arrival_hint":
                            self._on_arrival_hint(event)
                        elif event.get("kind") == "tokenized_arrival":
                            self._queue_arrival_tokenization(event)
                        else:
                            self._on_decode_finish(event)
                except Exception as e:
                    self.counters["errors"] += 1
                    logger.exception("LICHTV3 sidecar event failed: %s", e)
        self.shadow.shutdown()
        self._arrival_tokenize_stop.set()
        try:
            self._arrival_tokenize_q.put_nowait(None)
        except queue.Full:
            pass
        self._arrival_tokenize_thread.join(timeout=2.0)
        for store in (self._cpu_probe_store, self._ssd_probe_store):
            if store is not None:
                try:
                    store.close()
                except Exception:
                    pass
        self._step_sub.close(linger=0)
        self._tool_pull.close(linger=0)
        if self._intent_pub is not None:
            self._intent_pub.close(linger=0)
        self._ctx.term()
        logger.info("LICHTV3 sidecar stopped counters=%s", self.counters)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step-sub-addr", required=True)
    parser.add_argument("--tool-bind-addr", required=True)
    parser.add_argument("--predictor-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer-mode", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--event-log", required=True)
    parser.add_argument("--snapshot-log", default="")
    parser.add_argument("--intent-bind-addr", default="")
    args = parser.parse_args()
    sidecar = PredictorSidecar(**vars(args))
    signal.signal(signal.SIGINT, sidecar.stop)
    signal.signal(signal.SIGTERM, sidecar.stop)
    sidecar.run()


if __name__ == "__main__":
    main()
