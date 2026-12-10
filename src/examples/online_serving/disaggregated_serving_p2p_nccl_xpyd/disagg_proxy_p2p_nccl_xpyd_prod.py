# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import socket
import threading
import time
import uuid
import re
from urllib.request import urlopen
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import aiohttp
import msgpack
import zmq
from quart import Quart, Response, jsonify, make_response, request


DEFAULT_PING_SECONDS = 5
AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)


@dataclass
class NodeInfo:
    zmq_address: str
    expire_at: float
    waiting: float = 0.0
    running: float = 0.0
    kv_usage: float = 0.0
    metrics_ts: float = 0.0


class NodeRegistry:

    def __init__(self, ttl_seconds: int) -> None:
        self._ttl_seconds = ttl_seconds
        self._instances: "OrderedDict[str, NodeInfo]" = OrderedDict()
        self._cv = threading.Condition()

    def upsert(self, http_address: str, zmq_address: str) -> bool:
        is_new = False
        with self._cv:
            if http_address not in self._instances:
                is_new = True
                self._instances[http_address] = NodeInfo(
                    zmq_address=zmq_address,
                    expire_at=time.time() + self._ttl_seconds,
                )
            else:
                # Registration is also the worker heartbeat. Preserve the
                # latest load snapshot across heartbeats so routing does not
                # briefly fall back to round-robin every ping interval.
                node = self._instances[http_address]
                node.zmq_address = zmq_address
                node.expire_at = time.time() + self._ttl_seconds
            self._instances.move_to_end(http_address)
            self._remove_expired_locked()
            self._cv.notify_all()
        return is_new

    def snapshot(self) -> list[tuple[str, NodeInfo]]:
        with self._cv:
            self._remove_expired_locked()
            return list(self._instances.items())

    def update_metrics(self, http_address: str, **metrics: float) -> None:
        with self._cv:
            node = self._instances.get(http_address)
            if node is None:
                return
            for key in ("waiting", "running", "kv_usage"):
                if key in metrics:
                    setattr(node, key, float(metrics[key]))
            node.metrics_ts = time.time()

    def wait_until_ready(self, timeout_seconds: int = 0) -> bool:
        deadline = None if timeout_seconds <= 0 else (time.time() + timeout_seconds)
        with self._cv:
            while True:
                self._remove_expired_locked()
                if self._instances:
                    return True
                if deadline is not None:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        return False
                else:
                    remaining = None
                self._cv.wait(timeout=remaining)

    def _remove_expired_locked(self) -> None:
        now = time.time()
        while self._instances:
            first_key = next(iter(self._instances))
            value = self._instances[first_key]
            if value.expire_at > now:
                break
            print(
                "Remove stale node "
                f"[HTTP:{first_key}, ZMQ:{value.zmq_address}, expire_at:{value.expire_at}]"
            )
            self._instances.pop(first_key, None)


class DisaggProxy:

    def __init__(self, ping_seconds: int, kv_send_type: str,
                 standalone_upstreams: list[str] | None = None) -> None:
        self.prefill_nodes = NodeRegistry(ttl_seconds=ping_seconds)
        self.decode_nodes = NodeRegistry(ttl_seconds=ping_seconds)
        self.kv_send_type = kv_send_type.upper()
        self.standalone_upstreams = standalone_upstreams or []
        self._rr_counter = 0
        self._rr_lock = threading.Lock()
        # Prefill routing policy (s53): rr (default, legacy) / jsq / split.
        # jsq   = least outstanding prefill forwards (proxy-side counter).
        # split = LAPS-Spatial: length-estimate >= threshold -> long lane
        #         (highest-port worker); idle takeover when enabled.
        self._prefill_route_policy = os.environ.get(
            "DISAGG_PREFILL_ROUTE_POLICY", "rr").strip().lower()
        self._split_threshold_tokens = int(os.environ.get(
            "DISAGG_SPLIT_THRESHOLD_TOKENS", "8192"))
        self._split_chars_per_token = max(1.0, float(os.environ.get(
            "DISAGG_SPLIT_CHARS_PER_TOKEN", "4.0")))
        self._split_dynamic = os.environ.get(
            "DISAGG_SPLIT_DYNAMIC", "1") == "1"
        self._prefill_inflight: dict[str, int] = {}
        self._prefill_inflight_lock = threading.Lock()
        # s53 LAPS-SP fix: route by UNCACHED prefill length (what LAPS
        # actually classifies on), not by total prompt chars.  The proxy
        # has no cache probe, so approximate uncached = this round's total
        # chars minus the same job's previous round total (the history is
        # prefix-cache resident under multi-turn reuse).  Multi-turn trace
        # sends a job's rounds serially, so the previous-round total is the
        # correct prefix baseline.
        self._job_cum_chars: dict[str, int] = {}
        self._job_cum_lock = threading.Lock()
        print(f"PREFILL-ROUTE policy={self._prefill_route_policy} "
              f"split_thr={self._split_threshold_tokens} "
              f"split_dynamic={int(self._split_dynamic)}", flush=True)
        self._lb_enabled = os.environ.get("LICHT_DECODE_LB", "1") != "0"
        self._lb_poll_seconds = max(
            0.5, float(os.environ.get("LICHT_DECODE_LB_POLL_SECONDS", "5.0")))
        self._lb_high_watermark = max(
            1.0, float(os.environ.get("LICHT_DECODE_LB_HIGH_WATERMARK", "32")))
        self._lb_low_watermark = min(
            self._lb_high_watermark,
            max(0.0, float(os.environ.get("LICHT_DECODE_LB_LOW_WATERMARK", "12"))))
        self._lb_stale_seconds = max(
            self._lb_poll_seconds * 3,
            float(os.environ.get("LICHT_DECODE_LB_STALE_SECONDS", "5")))
        self._lb_state: dict[str, bool] = {}
        self._lb_logged_state: dict[str, bool] = {}
        # Requests can arrive much faster than the metrics poll interval.
        # Account for those dispatches locally so a single low snapshot does
        # not receive the whole burst before its next /metrics update.
        self._lb_virtual_pending: dict[str, float] = {}
        self._lb_virtual_updated = time.monotonic()
        self._lb_balance_delta = max(
            0.0, float(os.environ.get("LICHT_DECODE_LB_BALANCE_DELTA", "1.0")))
        self._lb_monitor_stop = threading.Event()
        self._hint_ctx = None
        self._hint_sockets: dict[int, Any] = {}
        if os.environ.get("LICHT_V3_SHADOW_TIERING_EXPERIMENT", "0") == "1":
            self._hint_ctx = zmq.Context()
        if self._lb_enabled and not self.standalone_upstreams:
            threading.Thread(
                target=self._poll_decode_metrics,
                name="decode-load-monitor",
                daemon=True,
            ).start()

    @staticmethod
    def _metric_value(body: str, name: str) -> float | None:
        match = re.search(
            rf"(?m)^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([-+0-9.eE]+)\s*$",
            body,
        )
        if not match:
            return None
        try:
            return float(match.group(1))
        except ValueError:
            return None

    def _poll_decode_metrics(self) -> None:
        while not self._lb_monitor_stop.wait(self._lb_poll_seconds):
            for http_address, _ in self.decode_nodes.snapshot():
                try:
                    with urlopen(
                            f"http://{http_address}/metrics",
                            timeout=min(self._lb_poll_seconds, 1.0)) as response:
                        body = response.read().decode("utf-8", errors="replace")
                    waiting = self._metric_value(
                        body, "vllm:num_requests_waiting")
                    running = self._metric_value(
                        body, "vllm:num_requests_running")
                    kv_usage = self._metric_value(
                        body, "vllm:kv_cache_usage_perc")
                    if kv_usage is None:
                        kv_usage = self._metric_value(
                            body, "vllm:gpu_cache_usage_perc")
                    if waiting is not None or running is not None or kv_usage is not None:
                        self.decode_nodes.update_metrics(
                            http_address,
                            waiting=waiting if waiting is not None else 0.0,
                            running=running if running is not None else 0.0,
                            kv_usage=kv_usage if kv_usage is not None else 0.0,
                        )
                except Exception:
                    # A stale metrics endpoint must never affect request routing.
                    continue

    def _decode_overloaded(self, http_address: str, node: NodeInfo) -> bool:
        if node.metrics_ts <= 0 or time.time() - node.metrics_ts > self._lb_stale_seconds:
            self._lb_state[http_address] = False
            return False
        previous = self._lb_state.get(http_address, False)
        trigger = node.waiting >= self._lb_high_watermark or node.kv_usage >= 0.90
        recovered = node.waiting <= self._lb_low_watermark and node.kv_usage < 0.85
        overloaded = (previous and not recovered) or (not previous and trigger)
        self._lb_state[http_address] = overloaded
        return overloaded

    def _decode_score(self, node: NodeInfo) -> float:
        # Waiting dominates. KV only contributes once it enters the reserved
        # pressure band above 85%; Phase2 remains the authoritative admit gate.
        kv_penalty = max(0.0, node.kv_usage - 0.85) * 20.0
        return node.waiting + kv_penalty

    def _decay_virtual_pending(self) -> None:
        now = time.monotonic()
        elapsed = max(0.0, now - self._lb_virtual_updated)
        self._lb_virtual_updated = now
        if elapsed <= 0.0:
            return
        # One virtual request is retired per poll period. This keeps the
        # local burst guard short-lived while the real waiting gauge remains
        # authoritative over longer intervals.
        amount = elapsed / self._lb_poll_seconds
        for http in list(self._lb_virtual_pending):
            value = self._lb_virtual_pending[http] - amount
            if value <= 0.0:
                self._lb_virtual_pending.pop(http, None)
            else:
                self._lb_virtual_pending[http] = value

    def _choose_decode(self, decode_list: list[tuple[str, NodeInfo]], token: int):
        if not self._lb_enabled:
            return decode_list[token % len(decode_list)]
        self._decay_virtual_pending()
        states = {
            http: self._decode_overloaded(http, info)
            for http, info in decode_list
        }
        healthy = [item for item in decode_list if not states[item[0]]]
        candidates = healthy or decode_list
        scored = [
            (self._decode_score(info)
             + self._lb_virtual_pending.get(http, 0.0),
             idx, http, info)
            for idx, (http, info) in enumerate(candidates)
        ]
        min_score = min(item[0] for item in scored)
        near_min = [item for item in scored
                    if item[0] <= min_score + self._lb_balance_delta]
        score, _, http, info = min(
            near_min,
            key=lambda item: (token + item[1]) % len(candidates))
        self._lb_virtual_pending[http] = (
            self._lb_virtual_pending.get(http, 0.0) + 1.0)
        for state_http, overloaded in states.items():
            previous = self._lb_logged_state.get(state_http)
            if previous != overloaded:
                self._lb_logged_state[state_http] = overloaded
                state_info = next(
                    info for item_http, info in decode_list
                    if item_http == state_http)
                state_score = self._decode_score(state_info)
                print(
                    f"DECODE-LB state http={state_http} overloaded={int(overloaded)} "
                    f"waiting={state_info.waiting:.0f} running={state_info.running:.0f} "
                    f"kv={state_info.kv_usage:.3f} score={state_score:.2f}",
                    flush=True,
                )
        return http, info

    def send_arrival_hint(self, payload: dict[str, Any],
                          prefill_index: int, recv_ts: float) -> None:
        if self._hint_ctx is None:
            return
        xargs = dict(payload.get("vllm_xargs") or {})
        job_id = str(xargs.get("job_id") or payload.get("traj_id") or "")
        agent_round = int(xargs.get("trace_replay_assistant_round",
                                    xargs.get("agent_round", 0)) or 0)
        if not job_id or agent_round < 0:
            return
        try:
            sock = self._hint_sockets.get(prefill_index)
            if sock is None:
                host = os.environ.get("LICHT_V3_PROXY_HINT_HOST", "127.0.0.1")
                base = int(os.environ.get(
                    "LICHT_V3_PROXY_HINT_BASE_PORT", "25002"))
                sock = self._hint_ctx.socket(zmq.PUSH)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.SNDHWM, 4096)
                sock.connect(f"tcp://{host}:{base + prefill_index * 2}")
                self._hint_sockets[prefill_index] = sock
            event = {
                "kind": "arrival_hint", "job_id": job_id,
                "traj_id": str(payload.get("traj_id") or job_id),
                "agent_round": agent_round,
                "proxy_recv_ts": float(recv_ts),
            }
            if os.environ.get(
                    "LICHT_V3_PREFILL_TOKENIZED_HINT", "0") != "1":
                # Compatibility fallback when the prefill API does not send
                # its already-tokenized EngineCoreRequest to the sidecar.
                event["chat_payload"] = {
                    key: payload[key] for key in (
                        "messages", "tools", "documents", "chat_template",
                        "chat_template_kwargs", "add_generation_prompt",
                        "continue_final_message", "add_special_tokens")
                    if key in payload
                }
            sock.send_pyobj(event, flags=zmq.NOBLOCK)
        except Exception:
            pass

    def prefill_inflight_inc(self, http_address: str) -> None:
        with self._prefill_inflight_lock:
            self._prefill_inflight[http_address] = (
                self._prefill_inflight.get(http_address, 0) + 1)

    def prefill_inflight_dec(self, http_address: str) -> None:
        with self._prefill_inflight_lock:
            value = self._prefill_inflight.get(http_address, 0) - 1
            self._prefill_inflight[http_address] = max(0, value)

    def _estimate_prompt_tokens(self, payload: "dict[str, Any] | None") -> int:
        """Estimate this request's UNCACHED prefill length in tokens.

        Total prompt chars minus the same job's previous-round total
        (prefix-cache resident). Round 0 (or unknown job) falls back to the
        full total.  Used for LAPS-SP length-aware lane routing so multi-turn
        requests whose history is cached are not misclassified as long.
        """
        if not isinstance(payload, dict):
            return 0
        chars = 0
        messages = payload.get("messages")
        if isinstance(messages, list):
            for message in messages:
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, str):
                    chars += len(content)
                elif isinstance(content, list):
                    for part in content:
                        if (isinstance(part, dict)
                                and isinstance(part.get("text"), str)):
                            chars += len(part["text"])
        prompt = payload.get("prompt")
        if isinstance(prompt, str):
            chars += len(prompt)
        xargs = payload.get("vllm_xargs") or {}
        job_id = (xargs.get("job_id") or payload.get("traj_id"))
        agent_round = int(
            xargs.get("trace_replay_assistant_round",
                      xargs.get("agent_round", 0)) or 0)
        uncached_chars = chars
        if job_id is not None:
            key = str(job_id)
            with self._job_cum_lock:
                prev = self._job_cum_chars.get(key, 0)
                if agent_round > 0 and prev > 0:
                    uncached_chars = max(chars - prev, 0)
                # Record the largest total seen so later rounds subtract the
                # right prefix even if rounds are observed out of order.
                self._job_cum_chars[key] = max(prev, chars)
        return int(uncached_chars / self._split_chars_per_token)

    def _choose_prefill(self, prefill_list, token: int,
                        request_data: "dict[str, Any] | None") -> int:
        policy = self._prefill_route_policy
        if len(prefill_list) <= 1 or policy == "rr":
            return token % len(prefill_list)
        if policy == "jsq":
            with self._prefill_inflight_lock:
                counts = [
                    (self._prefill_inflight.get(http, 0), idx)
                    for idx, (http, _) in enumerate(prefill_list)
                ]
            min_count = min(count for count, _ in counts)
            tied = [idx for count, idx in counts if count == min_count]
            return tied[token % len(tied)]
        if policy == "split":
            # Stable lanes by http address order: lowest = short lane,
            # highest = long lane (prefill workers launch in port order).
            order = sorted(range(len(prefill_list)),
                           key=lambda i: prefill_list[i][0])
            est_tokens = self._estimate_prompt_tokens(request_data)
            is_long = est_tokens >= self._split_threshold_tokens
            p_idx = order[-1] if is_long else order[0]
            if self._split_dynamic:
                other_idx = order[0] if is_long else order[-1]
                with self._prefill_inflight_lock:
                    own = self._prefill_inflight.get(
                        prefill_list[p_idx][0], 0)
                    other = self._prefill_inflight.get(
                        prefill_list[other_idx][0], 0)
                if own > 0 and other == 0:
                    p_idx = other_idx
            return p_idx
        return token % len(prefill_list)

    def next_pair(self, request_data: "dict[str, Any] | None" = None
                  ) -> tuple[str, str, str, str, int, int]:
        prefill_list = self.prefill_nodes.snapshot()
        decode_list = self.decode_nodes.snapshot()

        if not prefill_list:
            raise RuntimeError("No active prefill nodes")
        if not decode_list:
            raise RuntimeError("No active decode nodes")

        with self._rr_lock:
            token = self._rr_counter
            self._rr_counter += 1

        p_idx = self._choose_prefill(prefill_list, token, request_data)
        p_http, p_info = prefill_list[p_idx]
        d_http, d_info = self._choose_decode(decode_list, token)
        return (p_http, p_info.zmq_address, d_http, d_info.zmq_address,
                token, p_idx)

    def next_standalone(self) -> tuple[str, int]:
        if not self.standalone_upstreams:
            raise RuntimeError("No standalone upstreams configured")
        with self._rr_lock:
            token = self._rr_counter
            self._rr_counter += 1
        return self.standalone_upstreams[token % len(
            self.standalone_upstreams)], token


def random_uuid() -> str:
    return uuid.uuid4().hex


async def forward_request(url: str, data: dict[str, Any], request_id: str):
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}",
        "X-Request-Id": request_id,
    }
    async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
        async with session.post(url=url, json=data, headers=headers) as response:
            if response.status != 200:
                content = await response.text()
                raise RuntimeError(
                    f"Upstream request failed, status={response.status}, body={content}"
                )
            async for chunk_bytes in response.content.iter_chunked(1024):
                yield chunk_bytes


async def fetch_buffered(url: str, data: dict[str, Any], request_id: str) -> bytes:
    """Fetch a non-streaming upstream response and close it before returning.

    The trace client sends ``stream=false``. Buffering that path avoids keeping
    a Quart response generator and its aiohttp session alive after the upstream
    engine has already finished the request.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}",
        "X-Request-Id": request_id,
    }
    async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
        async with session.post(url=url, json=data, headers=headers) as response:
            body = await response.read()
            if response.status != 200:
                raise RuntimeError(
                    f"Upstream request failed, status={response.status}, "
                    f"body={body.decode('utf-8', errors='replace')}"
                )
            return body


def listen_for_register(proxy: DisaggProxy, hostname: str, port: int) -> None:
    context = zmq.Context()
    router_socket = context.socket(zmq.ROUTER)
    router_socket.bind(f"tcp://{hostname}:{port}")

    poller = zmq.Poller()
    poller.register(router_socket, zmq.POLLIN)

    print(f"Discovery listener started at tcp://{hostname}:{port}")
    while True:
        socks = dict(poller.poll())
        if router_socket not in socks:
            continue

        remote_address, message = router_socket.recv_multipart()
        try:
            data = msgpack.loads(message)
            role = data.get("type")
            http_address = data.get("http_address")
            zmq_address = data.get("zmq_address")
            if not role or not http_address or not zmq_address:
                raise ValueError("missing required register fields")

            if role == "P":
                is_new = proxy.prefill_nodes.upsert(http_address, zmq_address)
            elif role == "D":
                is_new = proxy.decode_nodes.upsert(http_address, zmq_address)
            else:
                raise ValueError(f"unknown role type={role}")

            if is_new:
                print(
                    "Add node "
                    f"[role={role}, HTTP:{http_address}, ZMQ:{zmq_address}, "
                    f"from={remote_address!r}]"
                )
        except Exception as exc:
            print(f"Invalid register packet from {remote_address!r}: {exc}")


def create_app(proxy: DisaggProxy) -> Quart:
    app = Quart(__name__)

    @app.get("/health")
    async def health() -> Response:
        if proxy.standalone_upstreams:
            return jsonify({
                "mode": "standalone",
                "standalone_replicas": len(proxy.standalone_upstreams),
            })
        return jsonify(
            {
                "mode": "pd",
                "prefill_active": len(proxy.prefill_nodes.snapshot()),
                "decode_active": len(proxy.decode_nodes.snapshot()),
            }
        )

    @app.route("/v1/completions", methods=["POST"])
    @app.route("/v1/chat/completions", methods=["POST"])
    async def handle_request():
        try:
            proxy_req_recv_ts = time.time()
            original_request_data = await request.get_json()
            if not isinstance(original_request_data, dict):
                return jsonify({"error": "Request body must be JSON object"}), 400

            if proxy.standalone_upstreams:
                upstream, token = proxy.next_standalone()
                proxy_request_id = random_uuid()
                standalone_request = dict(original_request_data)
                xargs = dict(standalone_request.get("vllm_xargs") or {})
                xargs["proxy_request_id"] = proxy_request_id
                standalone_request["vllm_xargs"] = xargs
                if standalone_request.get("stream", False):
                    body = forward_request(
                        f"http://{upstream}{request.path}", standalone_request,
                        proxy_request_id)
                else:
                    body = await fetch_buffered(
                        f"http://{upstream}{request.path}", standalone_request,
                        proxy_request_id)
                response = await make_response(body)
                response.timeout = None
                response.headers["X-Disagg-Request-Id"] = proxy_request_id
                response.headers["X-Baseline-Upstream"] = upstream
                response.headers["X-Disagg-Route-Token"] = str(token)
                response.headers["X-Disagg-Proxy-Req-Recv-Ts"] = (
                    f"{proxy_req_recv_ts:.9f}")
                return response

            prefill_request = dict(original_request_data)
            prefill_request["max_tokens"] = 1
            if "max_completion_tokens" in prefill_request:
                prefill_request["max_completion_tokens"] = 1

            p_http, p_zmq, d_http, d_zmq, token, p_idx = proxy.next_pair(
                original_request_data)
            proxy_request_id = random_uuid()
            if proxy.kv_send_type == "GET":
                # The legacy pull connector discovers both peers from the
                # request id. Keep this wire format compatible with the
                # original P2pNcclConnector proxy.
                wire_request_id = (
                    f"___prefill_addr_{p_zmq}___decode_addr_"
                    f"{d_zmq}_{proxy_request_id}"
                )
            else:
                wire_request_id = proxy_request_id
            proxy.send_arrival_hint(original_request_data, p_idx,
                                    proxy_req_recv_ts)

            def _inject_proxy_xargs(payload: dict[str, Any]) -> None:
                xargs = dict(payload.get("vllm_xargs") or {})
                xargs["proxy_request_id"] = proxy_request_id
                payload["vllm_xargs"] = xargs

            _inject_proxy_xargs(prefill_request)

            decode_request = dict(original_request_data)
            _inject_proxy_xargs(decode_request)
            if proxy.kv_send_type != "GET":
                kv_transfer_params: dict[str, Any] = dict(
                    original_request_data.get("kv_transfer_params") or {})
                kv_transfer_params.update({
                    "kv_transfer_mode": "BLOCK_MIGRATE",
                    "prefill_zmq_address": p_zmq,
                    "decode_zmq_address": d_zmq,
                })
                prefill_request["kv_transfer_params"] = kv_transfer_params
                decode_request["kv_transfer_params"] = kv_transfer_params

            print(
                f"Request token={token}, route [HTTP:{p_http}, ZMQ:{p_zmq}] -> "
                f"[HTTP:{d_http}, ZMQ:{d_zmq}], send_type={proxy.kv_send_type}"
            )

            prefill_forward_start_ts = time.time()
            # Prefill is always a non-streaming max_tokens=1 request. Read and
            # close the upstream body explicitly before starting decode.
            proxy.prefill_inflight_inc(p_http)
            try:
                await fetch_buffered(
                    f"http://{p_http}{request.path}", prefill_request,
                    wire_request_id,
                )
            finally:
                proxy.prefill_inflight_dec(p_http)
            prefill_forward_done_ts = time.time()

            decode_forward_start_ts = time.time()
            if decode_request.get("stream", False):
                body = forward_request(
                    f"http://{d_http}{request.path}", decode_request,
                    wire_request_id,
                )
            else:
                body = await fetch_buffered(
                    f"http://{d_http}{request.path}", decode_request,
                    wire_request_id,
                )
            response = await make_response(body)
            response.timeout = None
            response.headers["X-Disagg-Prefill-HTTP"] = p_http
            response.headers["X-Disagg-Decode-HTTP"] = d_http
            response.headers["X-Disagg-Request-Id"] = proxy_request_id
            response.headers["X-Disagg-Route-Token"] = str(token)
            response.headers["X-Disagg-Proxy-Req-Recv-Ts"] = (
                f"{proxy_req_recv_ts:.9f}")
            response.headers["X-Disagg-Proxy-Prefill-Start-Ts"] = (
                f"{prefill_forward_start_ts:.9f}")
            response.headers["X-Disagg-Proxy-Prefill-Done-Ts"] = (
                f"{prefill_forward_done_ts:.9f}")
            response.headers["X-Disagg-Proxy-Decode-Start-Ts"] = (
                f"{decode_forward_start_ts:.9f}")
            return response
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Internal proxy error: {exc}"}), 500

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Production-ready disaggregated proxy for P2P NCCL XpYd"
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--discovery-host", default="0.0.0.0")
    parser.add_argument("--discovery-port", type=int, default=30001)
    parser.add_argument("--api-port", type=int, default=10001)
    parser.add_argument("--ping-seconds", type=int, default=DEFAULT_PING_SECONDS)
    parser.add_argument("--kv-send-type", default="BLOCK_MIGRATE")
    parser.add_argument(
        "--standalone-upstreams", default="",
        help="Comma-separated host:port vLLM replicas; bypasses PD routing")
    parser.add_argument("--wait-prefill-seconds", type=int, default=60)
    parser.add_argument("--wait-decode-seconds", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.discovery_port == 0 or args.api_port == 0:
        raise ValueError("Ports cannot be 0")

    if not args.discovery_host:
        args.discovery_host = socket.gethostname()

    standalone_upstreams = [
        value.strip() for value in args.standalone_upstreams.split(",")
        if value.strip()
    ]
    proxy = DisaggProxy(ping_seconds=args.ping_seconds,
                        kv_send_type=args.kv_send_type,
                        standalone_upstreams=standalone_upstreams)

    if not standalone_upstreams:
        listener_thread = threading.Thread(
            target=listen_for_register,
            args=(proxy, args.discovery_host, args.discovery_port),
            daemon=True,
        )
        listener_thread.start()

    app = create_app(proxy)

    if not standalone_upstreams:
        prefill_ready = proxy.prefill_nodes.wait_until_ready(
            args.wait_prefill_seconds)
        decode_ready = proxy.decode_nodes.wait_until_ready(
            args.wait_decode_seconds)
        if not prefill_ready or not decode_ready:
            print(
                "Proxy started before all roles became ready. "
                "It will still accept traffic once nodes register."
            )

    app.run(host=args.host, port=args.api_port)


if __name__ == "__main__":
    main()
