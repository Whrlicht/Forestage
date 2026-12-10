# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import logging
import math
import os
import queue
import sys
import threading
import time
import traceback
import typing
from typing import Any, Optional

import msgpack
import torch
import zmq

from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_fast_release import (
    put_fast_release)

from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.hccl_wrapper import (
    P2pHcclLibrary)
from vllm.utils import get_ip
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
    hcclComm_t, hcclUniqueId)
from vllm_ascend.utils import current_stream

logger = logging.getLogger(__name__)
_LICHT_KV_CHECK = os.environ.get("LICHT_KV_CHECK") == "1"
_LICHT_P2P_DIAGNOSTICS = os.environ.get("LICHT_P2P_DIAGNOSTICS") == "1"
# Existing per-transfer INFO sites use this internal name.  They now follow
# the dedicated diagnostics switch instead of the production slow-probe flag.
_LICHT_PROBE = _LICHT_P2P_DIAGNOSTICS
_LICHT_HCCL_PROFILE = (_LICHT_P2P_DIAGNOSTICS
                       or os.environ.get("LICHT_HCCL_PROFILE") == "1")
_LICHT_STALL_PROBE = os.environ.get("LICHT_STALL_PROBE") == "1"
_LICHT_STALL_TIMEOUT_S = float(
    os.environ.get("LICHT_STALL_TIMEOUT_S", "10"))


class P2pHcclEngine:
    """HCCL data-plane engine for P/D KV transfer on Ascend.

    This mirrors the NCCL engine's control-plane shape: workers exchange an
    HCCL root info through ZMQ, then create a 2-rank HCCL communicator for
    point-to-point tensor transfer.
    """

    def __init__(self,
                 local_rank: int,
                 config: KVTransferConfig,
                 hostname: str = "",
                 port_offset: int = 0,
                 library_path: Optional[str] = None) -> None:
        self.config = config
        self.rank = port_offset
        self.local_rank = local_rank
        self.device = torch.device(f"npu:{self.local_rank}")
        # Diagnostic-only isolation for producer runs that perform no data
        # transfer: determine whether loading/registering libhccl itself
        # perturbs the model runtime. Any HCCL operation requires this on.
        self.hccl = (P2pHcclLibrary(library_path)
                     if os.environ.get("LICHT_HCCL_INIT_LIBRARY", "1") == "1"
                     else None)

        if not hostname:
            hostname = get_ip()
        port = int(self.config.kv_port) + port_offset
        if port == 0:
            raise ValueError("Port cannot be 0")
        self._hostname = hostname
        self._port = port
        self.zmq_address = f"{self._hostname}:{self._port}"
        self.http_address = (
            f"{self._hostname}:"
            f"{self.config.kv_connector_extra_config['http_port']}")

        proxy_ip = self.config.get_from_extra_config("proxy_ip", "")
        proxy_port = self.config.get_from_extra_config("proxy_port", "")
        self.proxy_address = "" if not proxy_ip or not proxy_port else (
            proxy_ip + ":" + proxy_port)

        self.context = zmq.Context()
        self.router_socket = self.context.socket(zmq.ROUTER)
        self.router_socket.bind(f"tcp://{self.zmq_address}")

        self.poller = zmq.Poller()
        self.poller.register(self.router_socket, zmq.POLLIN)

        self.socks: dict[str, Any] = {}
        self.comms: dict[str, tuple[hcclComm_t, int]] = {}
        self._rpc_lock = threading.Lock()
        self._connect_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.kv_caches: dict[str, torch.Tensor] = {}
        self.bridge_queue: dict[str, list[int]] = {}
        # A bridge is retained until the producer has accepted migration
        # setup.  This makes BRIDGE_POP a retry-safe read rather than a
        # destructive queue operation.
        self._migration_setup: dict[str, tuple[tuple, bool]] = {}
        self._cancelled_bridge_ids: set[str] = set()
        self._popped_bridge_ids: set[str] = set()
        self._outbound_pending_req_ids: set[str] = set()
        self.completed_recving_req_ids: set[str] = set()
        self.completed_release_req_ids: set[str] = set()
        self._delay_free_ts: dict[str, dict[str, float]] = {}
        self.request_completion_timeout_s = float(
            self.config.get_from_extra_config(
                "request_completion_timeout_s", 120.0))
        self._bridge_deadlines: dict[str, float] = {}
        self._pending_release_deadlines: dict[str, float] = {}
        self.recv_store: dict[str, torch.Tensor] = {}
        self.recv_store_cv = threading.Condition()
        self.send_store: dict[str, torch.Tensor] = {}
        self.send_store_cv = threading.Condition()
        self._layout_logged = False
        self._block_map = os.environ.get("LICHT_HCCL_BLOCK_MAP", "slot")
        self._fused_migration = (os.environ.get(
            "LICHT_HCCL_FUSED_MIGRATION", "1") == "1" and not _LICHT_KV_CHECK)
        self._fused_staging_max_bytes = int(
            os.environ.get("LICHT_HCCL_FUSED_STAGING_MB", "512")) * 1024**2
        self._pipeline_chunk_bytes = int(
            os.environ.get("LICHT_HCCL_PIPELINE_MB", "128")) * 1024**2
        self._pipeline_min_bytes = int(
            os.environ.get("LICHT_HCCL_PIPELINE_MIN_MB", "256")) * 1024**2
        self._pipeline_enabled = os.environ.get(
            "LICHT_HCCL_PIPELINE", "0") == "1"
        self.async_recv_enabled = os.environ.get(
            "LICHT_HCCL_ASYNC_RECV", "0") == "1"
        self._fused_staging: dict[str, torch.Tensor] = {}
        # Keep KV transport off the model's default stream.  In particular,
        # ATB attention is not safe when a background HCCL thread injects work
        # into that stream between model launches.
        # Diagnostic switch used to isolate Ascend stream-initialization
        # interference from the connector's pure Python/control-plane hooks.
        # A transfer must never be attempted while this is disabled.
        if os.environ.get("LICHT_HCCL_INIT_STREAMS", "1") == "1":
            self._send_stream = torch.npu.Stream(device=self.local_rank)
            self._recv_stream = torch.npu.Stream(device=self.local_rank)
            # s53 2P deadlock fix: one recv stream PER PEER. A single shared
            # recv stream totally orders recvs across producers, but two
            # producers send in independent orders -> head-of-stream waits on
            # one peer block the other peer forever (cross-pair circular
            # wait; the exact stable deadlock seen in 2P6D). Per-peer streams
            # make each recv order match only its own sender. 1P keeps the
            # legacy stream (first peer maps to self._recv_stream).
            self._recv_streams = {}
            self._recv_streams_lock = threading.Lock()
            self._gather_stream = torch.npu.Stream(device=self.local_rank)
            self._scatter_stream = torch.npu.Stream(device=self.local_rank)
        else:
            self._send_stream = None
            self._recv_stream = None
            self._recv_streams = {}
            self._recv_streams_lock = threading.Lock()
            self._gather_stream = None
            self._scatter_stream = None
        # HCCL point-to-point operations on one communicator have an ordering
        # contract.  A sender thread per request raced both that contract and
        # the model's default stream on Ascend.
        self._send_queues: dict[str, queue.Queue] = {}
        self._send_queue_lock = threading.Lock()
        self._recv_queues: dict[str, queue.Queue] = {}
        self._recv_queue_lock = threading.Lock()
        self._recv_inflight: set[str] = set()
        self._recv_completion_event = threading.Event()
        # Track async HCCL work independently of EngineCore. A native HCCL
        # call can block the queue worker forever, so in-function end logs are
        # insufficient for diagnosis.
        self._stall_tasks: dict[str, dict[str, Any]] = {}
        self._stall_tasks_lock = threading.Lock()
        self._release_callback_queue: queue.Queue = queue.Queue()
        self._release_thread = None
        self.event_driven_control_enabled = (
            os.environ.get("LICHT_HCCL_EVENT_DRIVEN_CONTROL", "1") == "1")
        self._control_lock = threading.Lock()
        self._control_event = threading.Event()
        # req -> (source blocks or None, destination blocks, peer,
        #         valid external tokens, logical block size)
        self._control_pending: dict[
            str, tuple[Optional[list[int]], list[int], str, int, int]] = {}
        self._bridge_ready_ids: set[str] = set()
        self._control_thread = None
        self._bridge_reprobe_s = max(
            0.01,
            float(os.environ.get("LICHT_HCCL_BRIDGE_REPROBE_MS", "100"))
            / 1000.0)
        self._bridge_notify_queue: queue.Queue = queue.Queue()
        self._bridge_notify_thread = None
        self._bridge_timeout_thread = None
        self._recv_locks: dict[str, threading.Lock] = {}
        self._recv_locks_lock = threading.Lock()

        init_threads = os.environ.get("LICHT_HCCL_INIT_THREADS", "1") == "1"
        self._listener_thread = None
        if init_threads:
            self._listener_thread = threading.Thread(
                target=self.listen_for_requests, daemon=True)
            self._listener_thread.start()
            if _LICHT_STALL_PROBE:
                threading.Thread(target=self._run_stall_watchdog,
                                 daemon=True,
                                 name="HcclStallWatchdog").start()
            # RELEASE must not wait for the model-runner's next get_finished
            # call.  This worker owns its ZMQ sockets (ZMQ sockets are
            # thread-affine) and is woken only by recv completion.
            self._release_thread = threading.Thread(
                target=self._run_release_queue, daemon=True)
            self._release_thread.start()
            if self.event_driven_control_enabled and config.is_kv_consumer:
                self._control_thread = threading.Thread(
                    target=self._run_control_loop, daemon=True)
                self._control_thread.start()
            if self.event_driven_control_enabled and config.is_kv_producer:
                self._bridge_notify_thread = threading.Thread(
                    target=self._run_bridge_notify_loop, daemon=True)
                self._bridge_notify_thread.start()
                self._bridge_timeout_thread = threading.Thread(
                    target=self._run_bridge_timeout_loop, daemon=True)
                self._bridge_timeout_thread.start()

        if _LICHT_P2P_DIAGNOSTICS:
            logger.info(
                "HCCL-STREAMS init rank=%s device=%s send=%s recv=%s gather=%s "
                "scatter=%s current=%s event_control=%s threads=%s",
                self.local_rank, self.device,
                getattr(self._send_stream, "stream_id", None),
                getattr(self._recv_stream, "stream_id", None),
                getattr(self._gather_stream, "stream_id", None),
                getattr(self._scatter_stream, "stream_id", None),
                getattr(current_stream(), "stream_id", None),
                self.event_driven_control_enabled, init_threads)

        preconnect_address = self.config.get_from_extra_config(
            "preconnect_address", "")
        if init_threads and preconnect_address and self.config.is_kv_consumer:
            threading.Thread(target=self._preconnect,
                             args=(preconnect_address,), daemon=True).start()

        self._ping_thread = None
        if init_threads and port_offset == 0 and self.proxy_address:
            self._ping_thread = threading.Thread(target=self.ping, daemon=True)
            self._ping_thread.start()

        logger.info(
            "P2pHcclEngine init, rank:%d, local_rank:%d, http_address:%s, "
            "zmq_address:%s, proxy_address:%s",
            self.rank, self.local_rank, self.http_address, self.zmq_address,
            self.proxy_address)

    @staticmethod
    def _unique_id_from_bytes(data: bytes) -> hcclUniqueId:
        unique_id = hcclUniqueId()
        if len(data) != ctypes.sizeof(unique_id):
            raise ValueError("Invalid HCCL root info size: "
                             f"{len(data)} != {ctypes.sizeof(unique_id)}")
        ctypes.memmove(ctypes.byref(unique_id), data, ctypes.sizeof(unique_id))
        return unique_id

    def create_connect(self, remote_address: typing.Optional[str] = None):
        with self._connect_lock:
            return self._create_connect(remote_address)

    def _create_connect(self, remote_address: typing.Optional[str] = None):
        assert remote_address is not None
        if remote_address not in self.socks:
            sock = self.context.socket(zmq.DEALER)
            sock.setsockopt_string(zmq.IDENTITY, self.zmq_address)
            sock.connect(f"tcp://{remote_address}")
            self.socks[remote_address] = sock

            with torch.npu.device(self.device):
                unique_id = self.hccl.hcclGetUniqueId()
                data = {"cmd": "NEW", "unique_id": bytes(unique_id.internal)}
                sock.send(msgpack.dumps(data))
                rank = 0
                comm = self.hccl.hcclCommInitRank(2, unique_id, rank)
                self.comms[remote_address] = (comm, rank)
                logger.info("HCCL comm init success, %s -> %s, rank=%s",
                            self.zmq_address, remote_address, rank)

        return self.socks[remote_address], self.comms[remote_address]

    def _preconnect(self, remote_address: str) -> None:
        # s53 2P fix: accept a comma-separated list and preconnect to EVERY
        # prefill serially. With multiple prefills the old single-address form
        # left half the P<->D comm pairs to lazy-init under full traffic;
        # concurrent hcclCommInitRank + in-flight sends in the prefill process
        # race inside libhccl -> "terminate called without an active
        # exception" (SIGABRT) or a device-task black hole. Boot-time serial
        # preconnect closes the race window (this is why 1P3D was stable).
        for address in [a.strip() for a in remote_address.split(",")
                        if a.strip()]:
            deadline = time.time() + 300.0
            done = False
            while time.time() < deadline:
                try:
                    started = time.perf_counter()
                    self.create_connect(address)
                    logger.info("HCCL preconnect ready remote=%s ms=%.1f",
                                address,
                                (time.perf_counter() - started) * 1000.0)
                    done = True
                    break
                except Exception as exc:
                    logger.debug("HCCL preconnect retry remote=%s: %s",
                                 address, exc)
                    time.sleep(0.5)
            if not done:
                logger.warning("HCCL preconnect timed out remote=%s", address)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self.kv_caches = kv_caches
        if (_LICHT_PROBE or _LICHT_KV_CHECK) and not self._layout_logged:
            self._layout_logged = True
            for i, (layer_name, kv_cache) in enumerate(kv_caches.items()):
                if i >= 2:
                    break
                try:
                    block_dim = self._infer_block_dim(kv_cache)
                except Exception:
                    block_dim = -1
                logger.info(
                    "HCCL KV layout layer=%s shape=%s stride=%s dtype=%s "
                    "device=%s block_dim=%d block_map=%s", layer_name,
                    tuple(kv_cache.shape), tuple(kv_cache.stride()),
                    kv_cache.dtype, kv_cache.device, block_dim,
                    self._block_map)

    def stage_bridge_request(
            self, request_id: str, context_block_ids: list[int],
            remote_decode_address: Optional[str] = None) -> None:
        cancelled = False
        with self.state_lock:
            if request_id in self._cancelled_bridge_ids:
                self._cancelled_bridge_ids.discard(request_id)
                cancelled = True
            else:
                self.bridge_queue[request_id] = context_block_ids
                self._outbound_pending_req_ids.add(request_id)
                self._bridge_deadlines[request_id] = (
                    time.monotonic() + self.request_completion_timeout_s)
        self._delay_free_ts.setdefault(request_id, {})[
            "bridge_staged_ts"] = time.time()
        if cancelled:
            timestamps = self._delay_free_ts.setdefault(request_id, {})
            timestamps["bridge_cancelled_ts"] = time.time()
            put_fast_release(request_id, timestamps.copy())
            return
        if (self._bridge_notify_thread is not None
                and remote_decode_address):
            self._bridge_notify_queue.put(
                (request_id, remote_decode_address))

    def was_bridge_staged(self, request_id: str) -> bool:
        ts = self._delay_free_ts.get(request_id)
        return ts is not None and "bridge_staged_ts" in ts

    def pop_bridge_request(self,
                           request_id: str,
                           remote_address: str,
                           timeout_s: Optional[float] = None
                           ) -> Optional[list[int]]:
        if timeout_s is None:
            timeout_s = 0.0

        deadline = time.time() + timeout_s
        while True:
            payload = self._rpc(remote_address, {
                "cmd": "BRIDGE_POP",
                "request_id": request_id,
            })
            if payload.get("ret") == 0:
                self._delay_free_ts.setdefault(request_id, {})[
                    "bridge_popped_ts"] = time.time()
                return [int(x) for x in payload.get("context_block_ids", [])]
            if timeout_s <= 0 or time.time() >= deadline:
                return None
            time.sleep(0.001)

    def pop_bridge_requests(self, request_ids: list[str],
                            remote_address: str) -> dict[str, list[int]]:
        if not request_ids:
            return {}
        payload = self._rpc(remote_address, {
            "cmd": "BRIDGE_POP_BATCH",
            "request_ids": request_ids,
        })
        ready = payload.get("ready", {})
        now = time.time()
        result: dict[str, list[int]] = {}
        for request_id, block_ids in ready.items():
            self._delay_free_ts.setdefault(request_id, {})[
                "bridge_popped_ts"] = now
            result[str(request_id)] = [int(x) for x in block_ids]
        return result

    @staticmethod
    def _get_private_rpc_socket(context: zmq.Context,
                                sockets: dict[str, zmq.Socket],
                                remote_address: str, identity: str
                                ) -> zmq.Socket:
        sock = sockets.get(remote_address)
        if sock is None:
            sock = context.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            timeout_ms = int(os.environ.get(
                "LICHT_HCCL_CONTROL_RPC_TIMEOUT_MS", "10000"))
            sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
            sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
            sock.setsockopt_string(zmq.IDENTITY, identity)
            sock.connect(f"tcp://{remote_address}")
            sockets[remote_address] = sock
        return sock

    @staticmethod
    def _private_rpc(sock: zmq.Socket,
                     payload: dict[str, Any]) -> dict[str, Any]:
        sock.send(msgpack.dumps(payload))
        return msgpack.loads(sock.recv())

    def _run_bridge_notify_loop(self) -> None:
        """Push bridge readiness to decode without polling or model steps."""
        context = zmq.Context()
        sockets: dict[str, zmq.Socket] = {}
        while True:
            first = self._bridge_notify_queue.get()
            items = [first]
            # Bridge publication is a tight loop after one prefill forward.
            # Give that loop 2 ms to fill this queue, then notify once per
            # decode peer instead of doing N serialized ZMQ round trips.
            deadline = time.monotonic() + 0.002
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    items.append(self._bridge_notify_queue.get(
                        timeout=remaining))
                except queue.Empty:
                    break
            groups: dict[str, list[str]] = {}
            for request_id, remote_address in items:
                groups.setdefault(remote_address, []).append(request_id)
            failed: list[tuple[str, str]] = []
            for remote_address, request_ids in groups.items():
                try:
                    notify_started = time.perf_counter()
                    sock = self._get_private_rpc_socket(
                        context, sockets, remote_address,
                        f"{self.zmq_address}#bridge-ready")
                    response = self._private_rpc(sock, {
                        "cmd": "BRIDGE_READY_BATCH",
                        "request_ids": request_ids,
                    })
                    if response.get("ret") != 0:
                        raise RuntimeError(
                            f"BRIDGE_READY_BATCH rejected: {response}")
                    if _LICHT_HCCL_PROFILE:
                        logger.info(
                            "HCCL BRIDGE_READY_BATCH sent nreq=%d rpc_ms=%.2f "
                            "remote=%s", len(request_ids),
                            (time.perf_counter() - notify_started) * 1000.0,
                            remote_address)
                except Exception:
                    logger.exception(
                        "HCCL BRIDGE_READY_BATCH failed nreq=%d remote=%s; "
                        "retrying", len(request_ids), remote_address)
                    sock = sockets.pop(remote_address, None)
                    if sock is not None:
                        sock.close(linger=0)
                    failed.extend((request_id, remote_address)
                                  for request_id in request_ids)
            for _ in items:
                self._bridge_notify_queue.task_done()
            if failed:
                time.sleep(0.05)
                for item in failed:
                    self._bridge_notify_queue.put(item)

    def _run_bridge_timeout_loop(self) -> None:
        """Release bridges whose migration setup was never committed.

        BRIDGE_POP is a non-destructive read.  Only a successful migration
        setup moves a request to the popped/send-owned state; until then the
        watchdog can safely reclaim an abandoned source bridge.
        """
        while True:
            time.sleep(1.0)
            expired = self._expire_orphan_bridges(time.monotonic())
            if expired:
                logger.warning(
                    "HCCL orphan bridge timeout nreq=%d after %.0fs "
                    "sample=%s; source blocks may be released",
                    len(expired), self.request_completion_timeout_s,
                    expired[:8])
            for request_id in expired:
                timestamps = self._delay_free_ts.setdefault(request_id, {})
                timestamps["bridge_timeout_ts"] = time.time()
                timestamps["bridge_timeout"] = True
                put_fast_release(request_id, timestamps.copy())
            release_expired = self._expire_release_waits(time.monotonic())
            if release_expired:
                logger.warning(
                    "HCCL RELEASE timeout nreq=%d after %.0fs sample=%s; "
                    "completed source sends may be released",
                    len(release_expired), self.request_completion_timeout_s,
                    release_expired[:8])
            for request_id in release_expired:
                timestamps = self._delay_free_ts.setdefault(request_id, {})
                timestamps["release_timeout_ts"] = time.time()
                timestamps["release_timeout"] = True
                put_fast_release(request_id, timestamps.copy())

    def _expire_orphan_bridges(self, now: float) -> list[str]:
        expired: list[str] = []
        with self.state_lock:
            for request_id, deadline in list(self._bridge_deadlines.items()):
                if request_id not in self.bridge_queue:
                    self._bridge_deadlines.pop(request_id, None)
                elif now >= deadline:
                    self.bridge_queue.pop(request_id, None)
                    self._bridge_deadlines.pop(request_id, None)
                    self._outbound_pending_req_ids.discard(request_id)
                    expired.append(request_id)
        return expired

    def _commit_bridge_requests(
            self, request_ids: list[str],
            expected_blocks: Optional[dict[str, list[int]]] = None) -> bool:
        """Atomically validate and commit migration source ownership."""
        with self.state_lock:
            if expected_blocks is not None:
                for request_id in request_ids:
                    staged = self.bridge_queue.get(request_id)
                    expected = expected_blocks.get(request_id)
                    # Decode may own fewer destination blocks than the full
                    # producer bridge and deliberately requests only the
                    # matching source prefix.  Validate that prefix without
                    # requiring equal list lengths.
                    if (not staged or not expected
                            or len(expected) > len(staged)
                            or staged[:len(expected)] != expected):
                        logger.warning(
                            "HCCL bridge commit rejected req=%s staged=%d "
                            "expected=%d prefix_match=%s",
                            request_id, len(staged or []),
                            len(expected or []), bool(
                                staged and expected
                                and len(expected) <= len(staged)
                                and staged[:len(expected)] == expected))
                        return False
            for request_id in request_ids:
                if request_id in self.bridge_queue:
                    self.bridge_queue.pop(request_id, None)
                self._bridge_deadlines.pop(request_id, None)
                self._popped_bridge_ids.add(request_id)
        return True

    def _expire_release_waits(self, now: float) -> list[str]:
        expired: list[str] = []
        with self.state_lock:
            for request_id, deadline in list(
                    self._pending_release_deadlines.items()):
                if request_id not in self._outbound_pending_req_ids:
                    self._pending_release_deadlines.pop(request_id, None)
                    self._migration_setup.pop(request_id, None)
                elif now >= deadline:
                    self._pending_release_deadlines.pop(request_id, None)
                    self._outbound_pending_req_ids.discard(request_id)
                    self._popped_bridge_ids.discard(request_id)
                    self._migration_setup.pop(request_id, None)
                    expired.append(request_id)
        return expired

    def _mark_send_complete(self, request_ids: list[str]) -> None:
        now = time.time()
        deadline = time.monotonic() + self.request_completion_timeout_s
        with self.state_lock:
            for request_id in request_ids:
                self._delay_free_ts.setdefault(request_id, {})[
                    "migration_send_complete_ts"] = now
                if request_id in self._outbound_pending_req_ids:
                    self._pending_release_deadlines[request_id] = deadline

    def _mark_send_failed(self, request_ids: list[str], error: str) -> None:
        now = time.time()
        releases: list[tuple[str, dict[str, Any]]] = []
        with self.state_lock:
            for request_id in request_ids:
                self._outbound_pending_req_ids.discard(request_id)
                self._popped_bridge_ids.discard(request_id)
                self._pending_release_deadlines.pop(request_id, None)
                self._migration_setup.pop(request_id, None)
                timestamps = self._delay_free_ts.setdefault(request_id, {})
                timestamps["migration_send_failed_ts"] = now
                timestamps["migration_send_error"] = error
                releases.append((request_id, timestamps.copy()))
        for request_id, timestamps in releases:
            put_fast_release(request_id, timestamps)

    def _cancel_bridge_requests(self, request_ids: set[str]) -> list[str]:
        """Producer-authoritative cancel for bridges not yet consumed."""
        accepted: list[str] = []
        release_now: list[str] = []
        with self.state_lock:
            for request_id in request_ids:
                if request_id in self._popped_bridge_ids:
                    continue
                if self.bridge_queue.pop(request_id, None) is not None:
                    self._bridge_deadlines.pop(request_id, None)
                    self._outbound_pending_req_ids.discard(request_id)
                    release_now.append(request_id)
                else:
                    self._cancelled_bridge_ids.add(request_id)
                accepted.append(request_id)
        now = time.time()
        for request_id in accepted:
            timestamps = self._delay_free_ts.setdefault(request_id, {})
            timestamps["bridge_cancelled_ts"] = now
            if request_id in release_now:
                put_fast_release(request_id, timestamps.copy())
        return accepted

    def submit_block_migrations_event_driven(
            self, migrations: list[tuple[str, list[int], str, int, int]]
    ) -> dict[str, bool]:
        """Register decode destinations; bridge readiness drives the pull.

        Tuple fields are request id, destination blocks, producer peer,
        valid external tokens and logical block size.  The first submission
        also performs one asynchronous probe, covering the race where the
        producer published before BRIDGE_READY was enabled/delivered.
        """
        results: dict[str, bool] = {}
        wake_control = False
        for request_id, destination, peer, valid, block_size in migrations:
            with self._control_lock:
                already_registered = (
                    request_id in self._control_pending
                    or request_id in self._recv_inflight
                    or request_id in self.completed_recving_req_ids)
            if already_registered:
                continue
            try:
                # Communicator construction remains on the model-runner
                # thread and occurs once per peer.  All subsequent bridge and
                # migration RPCs are owned by the control thread.
                self.create_connect(peer)
                with self._control_lock:
                    if (request_id not in self._control_pending
                            and request_id not in self._recv_inflight
                            and request_id not in
                            self.completed_recving_req_ids):
                        self._control_pending[request_id] = (
                            None, list(destination), peer, int(valid),
                            int(block_size))
                        self._bridge_ready_ids.add(request_id)
                        wake_control = True
                results[request_id] = True
            except Exception:
                logger.exception(
                    "HCCL event-control submit failed req=%s peer=%s",
                    request_id, peer)
                results[request_id] = False
        if wake_control:
            self._control_event.set()
        return results

    def discard_event_control_requests(self, request_ids: set[str]) -> None:
        """Drop readiness for requests deliberately routed through arena."""
        with self._control_lock:
            for request_id in request_ids:
                if request_id in self._recv_inflight:
                    continue
                self._control_pending.pop(request_id, None)
                self._bridge_ready_ids.discard(request_id)

    def cancel_unstarted_migrations(self, request_ids: set[str]) -> set[str]:
        """Cancel requests whose producer bridge has not been consumed."""
        groups: dict[str, list[str]] = {}
        with self._control_lock:
            for request_id in request_ids:
                entry = self._control_pending.get(request_id)
                if entry is not None and entry[0] is None:
                    groups.setdefault(entry[2], []).append(request_id)
        cancelled: set[str] = set()
        for peer, peer_request_ids in groups.items():
            try:
                response = self._rpc(peer, {
                    "cmd": "BRIDGE_CANCEL_BATCH",
                    "request_ids": peer_request_ids,
                })
                if response.get("ret") == 0:
                    cancelled.update(str(request_id) for request_id in
                                     response.get("cancelled", []))
            except Exception:
                logger.exception(
                    "HCCL bridge cancel failed nreq=%d peer=%s",
                    len(peer_request_ids), peer)
        if cancelled:
            with self._control_lock:
                for request_id in cancelled:
                    self._control_pending.pop(request_id, None)
                    self._bridge_ready_ids.discard(request_id)
        return cancelled

    def _run_control_loop(self) -> None:
        """Event-driven bridge pop + HCCL recv setup on a private socket."""
        context = zmq.Context()
        sockets: dict[str, zmq.Socket] = {}
        while True:
            # BRIDGE_READY is only a wakeup hint.  Periodic probes are needed
            # because a notification or its ACK can be lost independently of
            # the bridge itself.
            self._control_event.wait(timeout=self._bridge_reprobe_s)
            self._control_event.clear()
            with self._control_lock:
                candidate_ids = set(self._control_pending)
                candidates = {
                    request_id: self._control_pending[request_id]
                    for request_id in candidate_ids
                }
            if not candidates:
                continue

            peer_groups: dict[str, list[str]] = {}
            for request_id, (_, _, peer, _, _) in candidates.items():
                peer_groups.setdefault(peer, []).append(request_id)

            retry_needed = False
            for peer, request_ids in peer_groups.items():
                try:
                    sock = self._get_private_rpc_socket(
                        context, sockets, peer,
                        f"{self.zmq_address}#control")
                    # Only requests without retained source metadata need to
                    # consume the producer bridge entry.
                    need_pop = [
                        request_id for request_id in request_ids
                        if candidates[request_id][0] is None
                    ]
                    ready: dict[str, list[int]] = {}
                    if need_pop:
                        pop_started = time.perf_counter()
                        response = self._private_rpc(sock, {
                            "cmd": "BRIDGE_POP_BATCH",
                            "request_ids": need_pop,
                        })
                        if response.get("ret") != 0:
                            raise RuntimeError(
                                f"BRIDGE_POP_BATCH rejected: {response}")
                        ready = {
                            str(req): [int(x) for x in blocks]
                            for req, blocks in response.get(
                                "ready", {}).items()
                        }
                        if _LICHT_HCCL_PROFILE:
                            logger.info(
                                "HCCL CONTROL bridge-pop requested=%d ready=%d "
                                "rpc_ms=%.2f peer=%s", len(need_pop),
                                len(ready),
                                (time.perf_counter() - pop_started) * 1000.0,
                                peer)
                    with self._control_lock:
                        for request_id in need_pop:
                            entry = self._control_pending.get(request_id)
                            source = ready.get(request_id)
                            if entry is not None and source is not None:
                                self._control_pending[request_id] = (
                                    source, *entry[1:])
                            elif source is None:
                                # The publication may still be in flight. Do
                                # not discard the request: the loop retries
                                # it even if BRIDGE_READY was lost.
                                self._bridge_ready_ids.add(request_id)

                        prepared = [
                            (request_id, self._control_pending[request_id])
                            for request_id in request_ids
                            if (request_id in self._control_pending and
                                self._control_pending[request_id][0] is not None)
                        ]
                    if not prepared:
                        continue

                    # Preserve communicator ordering: one control worker and
                    # one recv queue per peer.  Split by logical block size.
                    size_groups: dict[int, list[tuple[str, tuple]]] = {}
                    for item in prepared:
                        size_groups.setdefault(item[1][4], []).append(item)
                    for block_size, group in size_groups.items():
                        max_bytes = int(os.environ.get(
                            "LICHT_HCCL_BATCH_MAX_MB", "448")) * 1024**2
                        logical_block_bytes = 16 * 1024**2
                        batches: list[list[tuple[str, tuple]]] = []
                        batch: list[tuple[str, tuple]] = []
                        batch_bytes = 0
                        for item in sorted(
                                group,
                                key=lambda value: len(value[1][0] or []),
                                reverse=True):
                            item_bytes = (len(item[1][0] or [])
                                          * logical_block_bytes)
                            if batch and batch_bytes + item_bytes > max_bytes:
                                batches.append(batch)
                                batch = []
                                batch_bytes = 0
                            batch.append(item)
                            batch_bytes += item_bytes
                        if batch:
                            batches.append(batch)

                        for migration_batch in batches:
                            rpc_migrations = []
                            destination_ids: list[int] = []
                            valid_ranges: list[tuple[list[int], int]] = []
                            launched_ids: list[str] = []
                            for request_id, (source, destination, _, valid,
                                             size) in migration_batch:
                                assert source is not None
                                count = min(len(source), len(destination))
                                if count <= 0:
                                    raise RuntimeError(
                                        "empty HCCL migration req="
                                        f"{request_id}")
                                source = source[:count]
                                destination = destination[:count]
                                rpc_migrations.append({
                                    "request_id": request_id,
                                    "context_block_ids": source,
                                    "logical_block_size": size,
                                })
                                destination_ids.extend(destination)
                                valid_ranges.append((destination, valid))
                                launched_ids.append(request_id)
                            setup_started = time.perf_counter()
                            response = self._private_rpc(sock, {
                                "cmd": "BLOCK_MIGRATE_BATCH",
                                "migrations": rpc_migrations,
                                "comm_address": self.zmq_address,
                            })
                            if (response.get("ret") != 0
                                    or not response.get("fused")):
                                raise RuntimeError(
                                    "HCCL control setup rejected: "
                                    f"{response}")
                            comm, rank = self.comms[peer]
                            queued_ts = time.time()
                            with self.state_lock:
                                self._recv_inflight.update(launched_ids)
                            for request_id in launched_ids:
                                self._delay_free_ts.setdefault(request_id, {})[
                                    "migration_queued_ts"] = queued_ts
                            self._get_recv_queue(peer).put((
                                launched_ids, comm, rank ^ 1,
                                response["layers"], destination_ids,
                                block_size, valid_ranges, time.monotonic()))
                            if _LICHT_HCCL_PROFILE:
                                logger.info(
                                    "HCCL CONTROL recv-queued nreq=%d blocks=%d "
                                    "setup_rpc_ms=%.2f peer=%s",
                                    len(launched_ids), len(destination_ids),
                                    (time.perf_counter() - setup_started)
                                    * 1000.0, peer)
                            with self._control_lock:
                                for request_id in launched_ids:
                                    self._control_pending.pop(request_id, None)
                                    self._bridge_ready_ids.discard(request_id)
                except Exception:
                    logger.exception(
                        "HCCL event-control failed nreq=%d peer=%s; retrying",
                        len(request_ids), peer)
                    sock = sockets.pop(peer, None)
                    if sock is not None:
                        sock.close(linger=0)
                    retry_needed = True
            if retry_needed:
                # Error recovery only; the normal path is fully event-driven.
                time.sleep(0.05)
                self._control_event.set()

    def set_arena_sink_handler(self, handler) -> None:
        self._arena_sink_handler = handler

    def send_arena_sink_request(self, request_id: str, job_id: str,
                                prompt_token_ids: list,
                                remote_address: str) -> bool:
        payload = self._rpc(remote_address, {
            "cmd": "ARENA_SINK",
            "request_id": request_id,
            "job_id": str(job_id),
            "token_ids": list(prompt_token_ids),
            "decode_zmq_address": self.zmq_address,
        })
        return payload.get("ret") == 0

    def send_arena_sink_requests(
            self, requests: list[tuple[str, str, list]],
            remote_address: str) -> set[str]:
        if not requests:
            return set()
        payload = self._rpc(remote_address, {
            "cmd": "ARENA_SINK_BATCH",
            "requests": [{
                "request_id": request_id,
                "job_id": str(job_id),
                "token_ids": list(token_ids),
            } for request_id, job_id, token_ids in requests],
            "decode_zmq_address": self.zmq_address,
        })
        return {
            str(request_id)
            for request_id in payload.get("accepted", [])
        }

    def _rpc(self, remote_address: str, payload: dict[str, Any]) -> dict[str,
                                                                         Any]:
        if remote_address not in self.socks:
            self.create_connect(remote_address)
        sock = self.socks[remote_address]
        with self._rpc_lock:
            sock.send(msgpack.dumps(payload))
            return msgpack.loads(sock.recv())

    def listen_for_requests(self):
        while True:
            socks = dict(self.poller.poll(timeout=20))
            if self.router_socket not in socks:
                continue

            remote_address, message = self.router_socket.recv_multipart()
            data = msgpack.loads(message)
            if data["cmd"] == "NEW":
                unique_id = self._unique_id_from_bytes(
                    bytes(data["unique_id"]))
                with torch.npu.device(self.device):
                    rank = 1
                    comm = self.hccl.hcclCommInitRank(2, unique_id, rank)
                    self.comms[remote_address.decode()] = (comm, rank)
                    logger.info("HCCL comm init success, %s <- %s, rank=%s",
                                self.zmq_address, remote_address.decode(),
                                rank)
            elif data["cmd"] == "BRIDGE_READY":
                request_id = str(data["request_id"])
                with self._control_lock:
                    self._bridge_ready_ids.add(request_id)
                self._control_event.set()
                self.router_socket.send_multipart(
                    [remote_address, msgpack.dumps({"ret": 0})])
            elif data["cmd"] == "BRIDGE_READY_BATCH":
                request_ids = {
                    str(request_id)
                    for request_id in data.get("request_ids", [])
                }
                with self._control_lock:
                    self._bridge_ready_ids.update(request_ids)
                self._control_event.set()
                self.router_socket.send_multipart(
                    [remote_address, msgpack.dumps({"ret": 0})])
            elif data["cmd"] == "BRIDGE_POP":
                request_id = data["request_id"]
                with self.state_lock:
                    # Non-destructive read.  The entry is committed by the
                    # BLOCK_MIGRATE handler only after setup succeeds.
                    context_block_ids = self.bridge_queue.get(request_id)
                if context_block_ids is None:
                    payload = {"ret": 1}
                    if _LICHT_PROBE:
                        logger.info(
                            "HCCL BRIDGE_POP miss req=%s queued=%s",
                            request_id, list(self.bridge_queue.keys())[:5])
                else:
                    payload = {
                        "ret": 0,
                        "context_block_ids": context_block_ids,
                    }
                    if _LICHT_PROBE:
                        logger.info("HCCL BRIDGE_POP hit req=%s blocks=%d",
                                    request_id, len(context_block_ids))
                self.router_socket.send_multipart(
                    [remote_address, msgpack.dumps(payload)])
            elif data["cmd"] == "BRIDGE_POP_BATCH":
                ready = {}
                with self.state_lock:
                    for request_id in data.get("request_ids", []):
                        context_block_ids = self.bridge_queue.get(request_id)
                        if context_block_ids is not None:
                            ready[request_id] = context_block_ids
                self.router_socket.send_multipart([
                    remote_address,
                    msgpack.dumps({"ret": 0, "ready": ready}),
                ])
            elif data["cmd"] == "BRIDGE_CANCEL_BATCH":
                request_ids = {
                    str(request_id)
                    for request_id in data.get("request_ids", [])
                }
                accepted = self._cancel_bridge_requests(request_ids)
                self.router_socket.send_multipart([
                    remote_address,
                    msgpack.dumps({
                        "ret": 0,
                        "cancelled": accepted,
                    })
                ])
            elif data["cmd"] == "BLOCK_MIGRATE":
                request_id = data["request_id"]
                context_block_ids = [int(x) for x in data["context_block_ids"]]
                logical_block_size = int(data.get("logical_block_size", 0))
                try:
                    with self.state_lock:
                        previous = self._migration_setup.get(request_id)
                    if previous is not None:
                        if _LICHT_PROBE:
                            logger.info("HCCL BLOCK_MIGRATE replay req=%s",
                                        request_id)
                        self.router_socket.send_multipart([
                            remote_address,
                            msgpack.dumps({"ret": 0,
                                           "layers": previous[0],
                                           "fused": previous[1]})
                        ])
                        continue
                    layers = self._build_block_migration_meta(
                        context_block_ids, logical_block_size)
                    fused = self._can_fuse_layers(layers)
                    if _LICHT_PROBE:
                        logger.info(
                            "HCCL BLOCK_MIGRATE setup req=%s logical_blocks=%d "
                            "layers=%d logical_block_size=%d remote=%s",
                            request_id, len(context_block_ids), len(layers),
                            logical_block_size, remote_address.decode())
                    # Start the sender before ACKing metadata.  The receiver
                    # posts HcclRecv immediately after this ACK; reversing
                    # this order made every migration wait for Python/ZMQ
                    # scheduling before the sender could enter HCCL.
                    if not self._commit_bridge_requests(
                            [request_id],
                            {request_id: context_block_ids}):
                        raise RuntimeError(
                            "bridge expired or changed before migration setup")
                    try:
                        self._enqueue_block_migration(
                            request_id, context_block_ids,
                            remote_address.decode(), layers,
                            logical_block_size, fused)
                    except Exception as enqueue_error:
                        self._mark_send_failed(
                            [request_id], str(enqueue_error))
                        raise
                    with self.state_lock:
                        self._migration_setup[request_id] = (tuple(layers), fused)
                    self.router_socket.send_multipart([
                        remote_address,
                        msgpack.dumps({
                            "ret": 0,
                            "layers": layers,
                            "fused": fused,
                        })
                    ])
                except Exception as e:
                    logger.exception("HCCL BLOCK_MIGRATE setup failed")
                    self.router_socket.send_multipart([
                        remote_address,
                        msgpack.dumps({
                            "ret": 1,
                            "error": str(e),
                        })
                    ])
            elif data["cmd"] == "BLOCK_MIGRATE_BATCH":
                # The scheduler commonly releases a group of requests in one
                # step.  One HCCL operation for that group avoids paying the
                # ~50ms P2P launch latency once per request.
                migrations = data["migrations"]
                try:
                    migration_ids = [str(m["request_id"]) for m in migrations]
                    with self.state_lock:
                        prior = [self._migration_setup.get(rid)
                                 for rid in migration_ids]
                    if all(item is not None for item in prior):
                        if _LICHT_PROBE:
                            logger.info(
                                "HCCL BLOCK_MIGRATE_BATCH replay nreq=%d",
                                len(migration_ids))
                        first_layers, first_fused = prior[0]
                        self.router_socket.send_multipart([
                            remote_address,
                            msgpack.dumps({"ret": 0,
                                           "layers": list(first_layers),
                                           "fused": first_fused})
                        ])
                        continue
                    if any(item is not None for item in prior):
                        raise RuntimeError("partial duplicate batch setup")
                    layers = None
                    source_physical_ids: list[int] = []
                    for migration in migrations:
                        logical_size = int(migration.get(
                            "logical_block_size", 0))
                        request_layers = self._build_block_migration_meta(
                            [int(x) for x in migration["context_block_ids"]],
                            logical_size)
                        if not self._can_fuse_layers(request_layers):
                            raise RuntimeError("batch migration requires fused layout")
                        if layers is None:
                            layers = request_layers
                        elif not self._same_fused_layout(layers, request_layers):
                            raise RuntimeError("batch migration layer layout mismatch")
                        first_cache = self.kv_caches[layers[0]["name"]]
                        block_dim = self._infer_block_dim(first_cache)
                        physical_ids, _ = self._expand_physical_block_ids(
                            first_cache, block_dim,
                            [int(x) for x in migration["context_block_ids"]],
                            logical_size)
                        source_physical_ids.extend(physical_ids)
                    assert layers is not None
                    comm_address = str(data.get(
                        "comm_address", remote_address.decode()))
                    expected_blocks = {
                        str(migration["request_id"]): [
                            int(x) for x in migration["context_block_ids"]
                        ]
                        for migration in migrations
                    }
                    if not self._commit_bridge_requests(
                            migration_ids, expected_blocks):
                        raise RuntimeError(
                            "bridge expired or changed before batch setup")
                    try:
                        self._enqueue_fused_physical_migration(
                            "batch:" + migrations[0]["request_id"],
                            comm_address, layers, source_physical_ids,
                            migration_ids)
                    except Exception as enqueue_error:
                        self._mark_send_failed(
                            migration_ids, str(enqueue_error))
                        raise
                    with self.state_lock:
                        for request_id in migration_ids:
                            self._migration_setup[request_id] = (tuple(layers), True)
                    self.router_socket.send_multipart([
                        remote_address,
                        msgpack.dumps({"ret": 0, "layers": layers,
                                       "fused": True})
                    ])
                except Exception as e:
                    logger.exception("HCCL BLOCK_MIGRATE_BATCH setup failed")
                    self.router_socket.send_multipart([
                        remote_address,
                        msgpack.dumps({"ret": 1, "error": str(e)})
                    ])
            elif data["cmd"] == "ARENA_SINK":
                handler = getattr(self, "_arena_sink_handler", None)
                ok = False
                if handler is not None:
                    try:
                        ok = bool(handler(
                            data["request_id"], str(data.get("job_id", "")),
                            list(data.get("token_ids", [])),
                            data.get("decode_zmq_address", "")))
                    except Exception as e:
                        logger.warning("ARENA_SINK handler failed req=%s: %s",
                                       data.get("request_id"), e)
                self.router_socket.send_multipart([
                    remote_address,
                    msgpack.dumps({"ret": 0 if ok else 1})
                ])
            elif data["cmd"] == "ARENA_SINK_BATCH":
                handler = getattr(self, "_arena_sink_handler", None)
                accepted: list[str] = []
                if handler is not None:
                    decode_address = data.get("decode_zmq_address", "")
                    for item in data.get("requests", []):
                        request_id = str(item.get("request_id", ""))
                        try:
                            ok = bool(handler(
                                request_id, str(item.get("job_id", "")),
                                list(item.get("token_ids", [])),
                                decode_address))
                            if ok:
                                accepted.append(request_id)
                        except Exception as exc:
                            logger.warning(
                                "ARENA_SINK_BATCH handler failed req=%s: %s",
                                request_id, exc)
                self.router_socket.send_multipart([
                    remote_address,
                    msgpack.dumps({"ret": 0, "accepted": accepted})
                ])
            elif data["cmd"] in {"RELEASE", "RELEASE_BATCH"}:
                if data["cmd"] == "RELEASE_BATCH":
                    release_items = data.get("requests", [])
                else:
                    release_items = [{
                        "request_id": data["request_id"],
                        "timestamps": data.get("timestamps"),
                    }]
                now = time.time()
                released: list[tuple[str, dict[str, float]]] = []
                with self.state_lock:
                    for item in release_items:
                        request_id = str(item["request_id"])
                        ts_entry = self._delay_free_ts.setdefault(
                            request_id, {})
                        ts_entry["release_received_ts"] = now
                        remote_ts = item.get("timestamps")
                        if remote_ts and isinstance(remote_ts, dict):
                            ts_entry.update(remote_ts)
                        self._outbound_pending_req_ids.discard(request_id)
                        self._popped_bridge_ids.discard(request_id)
                        self._pending_release_deadlines.pop(request_id, None)
                        self._migration_setup.pop(request_id, None)
                        released.append((request_id, ts_entry.copy()))
                for request_id, timestamps in released:
                    put_fast_release(request_id, timestamps)
                self.router_socket.send_multipart(
                    [remote_address,
                     msgpack.dumps({"ret": 0, "released": len(released)})])
            elif data["cmd"] == "PUT":
                tensor_id = data["tensor_id"]
                dtype = getattr(torch, data["dtype"])
                tensor = torch.empty(data["shape"],
                                     dtype=dtype,
                                     device=self.device)
                self.router_socket.send_multipart([remote_address, b"0"])
                comm, rank = self.comms[remote_address.decode()]
                self.recv(comm, tensor, rank ^ 1)
                with self.recv_store_cv:
                    self.recv_store[tensor_id] = tensor
                    self.recv_store_cv.notify()
            elif data["cmd"] == "GET":
                tensor_id = data["tensor_id"]
                with self.send_store_cv:
                    tensor = self.send_store.get(tensor_id)
                    if tensor is None:
                        payload = {"ret": 1}
                    else:
                        payload = {
                            "ret": 0,
                            "shape": list(tensor.shape),
                            "dtype": str(tensor.dtype).replace("torch.", ""),
                        }
                self.router_socket.send_multipart(
                    [remote_address, msgpack.dumps(payload)])
                if payload["ret"] == 0:
                    comm, rank = self.comms[remote_address.decode()]
                    self.send(comm, tensor.to(self.device), rank ^ 1)
            else:
                payload = self._handle_custom_rpc(data, remote_address)
                if payload is None:
                    payload = {
                        "ret": 1,
                        "error":
                        f"unsupported_hccl_engine_cmd:{data.get('cmd')}",
                    }
                self.router_socket.send_multipart(
                    [remote_address, msgpack.dumps(payload)])

    def _handle_custom_rpc(self, data: dict[str, Any],
                           remote_address: bytes) -> Optional[dict[str, Any]]:
        return None

    @staticmethod
    def _infer_block_dim(kv_cache: torch.Tensor) -> int:
        if kv_cache.dim() < 2:
            raise RuntimeError(
                f"Invalid KV cache shape for block migration: {kv_cache.shape}"
            )
        if kv_cache.shape[1] == 2:
            return 0
        if kv_cache.shape[0] == 2:
            return 1
        raise RuntimeError(
            "Unsupported KV cache layout for block migration, "
            f"shape={tuple(kv_cache.shape)}")

    def _build_block_migration_meta(
            self, context_block_ids: list[int],
            logical_block_size: int = 0) -> list[dict[str, Any]]:
        if not self.kv_caches:
            raise RuntimeError("KV caches are not registered")
        layers: list[dict[str, Any]] = []
        for layer_name, kv_cache in self.kv_caches.items():
            block_dim = self._infer_block_dim(kv_cache)
            physical_block_ids, physical_block_size = (
                self._expand_physical_block_ids(
                    kv_cache, block_dim, context_block_ids,
                    logical_block_size))
            num_blocks = len(physical_block_ids)
            shape = list(kv_cache.shape)
            shape[block_dim] = num_blocks
            layer_meta = {
                "name": layer_name,
                "shape": [int(x) for x in shape],
                "dtype": str(kv_cache.dtype).replace("torch.", ""),
                "block_dim": int(block_dim),
                "stride": [int(x) for x in kv_cache.stride()],
                "logical_block_size": int(logical_block_size),
                "physical_block_size": int(physical_block_size),
                "physical_num_blocks": int(num_blocks),
            }
            if _LICHT_KV_CHECK:
                tensor = self._gather_blocks(kv_cache, block_dim,
                                             physical_block_ids)
                layer_meta["signature"] = self._tensor_signature(tensor)
            layers.append(layer_meta)
        return layers

    @staticmethod
    def _infer_physical_block_size(kv_cache: torch.Tensor,
                                   block_dim: int) -> int:
        if kv_cache.shape[0] == 2:
            token_dim = 2 if block_dim == 1 else 1
        elif kv_cache.shape[1] == 2:
            token_dim = 2
        else:
            raise RuntimeError(
                "Unsupported KV cache layout for physical block inference, "
                f"shape={tuple(kv_cache.shape)}")
        if token_dim >= kv_cache.dim():
            raise RuntimeError(
                "Invalid KV cache token dimension for physical block "
                f"inference, shape={tuple(kv_cache.shape)}, "
                f"block_dim={block_dim}")
        return int(kv_cache.shape[token_dim])

    def _expand_physical_block_ids(self, kv_cache: torch.Tensor,
                                   block_dim: int,
                                   logical_block_ids: list[int],
                                   logical_block_size: int = 0
                                   ) -> tuple[list[int], int]:
        physical_block_size = self._infer_physical_block_size(kv_cache,
                                                              block_dim)
        if logical_block_size <= 0 or logical_block_size == physical_block_size:
            physical_block_ids = [int(x) for x in logical_block_ids]
            self._check_block_id_bounds(kv_cache, block_dim,
                                        physical_block_ids)
            return physical_block_ids, physical_block_size
        if logical_block_size % physical_block_size != 0:
            raise RuntimeError(
                "Cannot map logical KV blocks to physical KV blocks: "
                f"logical_block_size={logical_block_size}, "
                f"physical_block_size={physical_block_size}, "
                f"shape={tuple(kv_cache.shape)}")
        factor = logical_block_size // physical_block_size
        physical_block_ids: list[int] = []
        for block_id in logical_block_ids:
            logical_block_id = int(block_id)
            if self._block_map == "identity":
                physical_block_ids.append(logical_block_id)
                continue
            if self._block_map == "compact":
                base = (logical_block_id - 1) * factor
            else:
                # vLLM slot mapping is block_number * logical_block_size +
                # offset. Ascend stores the same slot range in smaller
                # physical KV blocks, so physical block ids scale by factor.
                base = logical_block_id * factor
            physical_block_ids.extend(base + offset for offset in range(factor))
        self._check_block_id_bounds(kv_cache, block_dim, physical_block_ids)
        return physical_block_ids, physical_block_size

    @staticmethod
    def _check_block_id_bounds(kv_cache: torch.Tensor, block_dim: int,
                               block_ids: list[int]) -> None:
        if not block_ids:
            return
        min_block = min(block_ids)
        max_block = max(block_ids)
        num_blocks = int(kv_cache.shape[block_dim])
        if min_block < 0 or max_block >= num_blocks:
            raise RuntimeError(
                "KV block id out of bounds: "
                f"ids=[{min_block}, {max_block}], "
                f"num_blocks={num_blocks}, shape={tuple(kv_cache.shape)}, "
                f"block_dim={block_dim}")

    @staticmethod
    def _gather_blocks(kv_cache: torch.Tensor, block_dim: int,
                       block_ids: list[int]) -> torch.Tensor:
        blocks = [
            kv_cache.select(block_dim, int(block_id))
            for block_id in block_ids
        ]
        return torch.stack(blocks, dim=block_dim).contiguous()

    def _can_fuse_layers(self, layers: list[dict[str, Any]]) -> bool:
        if not self._fused_migration or not layers:
            return False
        first = layers[0]
        shape = first["shape"]
        # The Ascend scatter/gather kernel receives the per-block payload as
        # the runtime P argument; it is not tied to Llama's eight KV heads.
        # Keep the FlashAttention cache layout requirement, but derive the
        # token/head dimensions from the registered cache metadata.
        return (int(first["block_dim"]) == 1 and len(shape) == 5
                and shape[0] == 2
                and all(int(dim) > 0 for dim in shape[2:])
                and all(layer["dtype"] == first["dtype"]
                        and layer["shape"][0] == 2
                        and layer["shape"][2:] == shape[2:]
                        and int(layer["block_dim"]) == 1
                        for layer in layers))

    @staticmethod
    def _fused_cache_layout(
            kv_caches: list[torch.Tensor]) -> tuple[tuple[int, ...], int]:
        """Return the runtime per-K/V block shape and element count."""
        if not kv_caches:
            raise RuntimeError("fused KV migration has no cache layers")
        first = kv_caches[0]
        if (first.dim() != 5 or int(first.shape[0]) != 2
                or not first.is_contiguous()):
            raise RuntimeError(
                "fused KV migration requires contiguous [2,N,*block] cache, "
                f"got shape={tuple(first.shape)} stride={tuple(first.stride())}")
        rest = tuple(int(dim) for dim in first.shape[2:])
        payload_elements = math.prod(rest)
        if payload_elements <= 0:
            raise RuntimeError(f"invalid fused KV block shape: {rest}")
        for cache in kv_caches[1:]:
            if (cache.dtype != first.dtype or cache.dim() != first.dim()
                    or int(cache.shape[0]) != 2
                    or tuple(int(dim) for dim in cache.shape[2:]) != rest
                    or not cache.is_contiguous()):
                raise RuntimeError(
                    "fused KV migration layer layout mismatch: "
                    f"first={tuple(first.shape)} current={tuple(cache.shape)}")
        return rest, payload_elements

    @staticmethod
    def _same_fused_layout(left: list[dict[str, Any]],
                           right: list[dict[str, Any]]) -> bool:
        """Ignore the variable block dimension when batching requests."""
        if len(left) != len(right):
            return False
        for lhs, rhs in zip(left, right):
            if (lhs["name"] != rhs["name"] or lhs["dtype"] != rhs["dtype"]
                    or int(lhs["block_dim"]) != int(rhs["block_dim"])
                    or len(lhs["shape"]) != len(rhs["shape"])):
                return False
            block_dim = int(lhs["block_dim"])
            if any(a != b for i, (a, b) in enumerate(
                               zip(lhs["shape"], rhs["shape"]))
                   if i != block_dim):
                return False
        return True

    @staticmethod
    def _scatter_blocks(kv_cache: torch.Tensor, block_dim: int,
                        block_ids: list[int],
                        recv_tensor: torch.Tensor) -> None:
        for src_idx, dst_block_id in enumerate(block_ids):
            kv_cache.select(block_dim, int(dst_block_id)).copy_(
                recv_tensor.select(block_dim, src_idx))

    @staticmethod
    def _zero_invalid_tail(kv_cache: torch.Tensor, block_dim: int,
                           block_ids: list[int], valid_tokens: int,
                           block_size: int = 0) -> None:
        if not block_ids:
            return
        if block_size <= 0:
            sample_block = kv_cache.select(block_dim, int(block_ids[-1]))
            if sample_block.dim() < 2:
                return
            block_size = int(sample_block.shape[1])
        if valid_tokens >= len(block_ids) * block_size:
            return
        valid_tokens = max(valid_tokens, 0)
        full_blocks = valid_tokens // block_size
        tail = valid_tokens % block_size

        first_clear_idx = full_blocks
        if tail > 0 and first_clear_idx < len(block_ids):
            trailing_block = kv_cache.select(block_dim,
                                             int(block_ids[first_clear_idx]))
            # KV cache block layout is [K/V row, block_size, ...] after
            # selecting the block for both supported layouts.
            if (trailing_block.dim() >= 2
                    and trailing_block.shape[1] >= block_size):
                trailing_block[:, tail:, ...].zero_()
            first_clear_idx += 1

        for block_id in block_ids[first_clear_idx:]:
            kv_cache.select(block_dim, int(block_id)).zero_()

    @staticmethod
    def _tensor_signature(tensor: torch.Tensor) -> dict[str, float | int]:
        flat = tensor.detach().float().reshape(-1)
        if flat.numel() == 0:
            return {
                "numel": 0,
                "sum": 0.0,
                "abs_sum": 0.0,
                "max_abs": 0.0,
                "first": 0.0,
            }
        abs_flat = flat.abs()
        return {
            "numel": int(flat.numel()),
            "sum": float(flat.sum().item()),
            "abs_sum": float(abs_flat.sum().item()),
            "max_abs": float(abs_flat.max().item()),
            "first": float(flat[0].item()),
        }

    @staticmethod
    def _signature_close(lhs: dict[str, Any], rhs: dict[str, Any]) -> bool:
        if int(lhs.get("numel", -1)) != int(rhs.get("numel", -2)):
            return False
        for key in ("sum", "abs_sum", "max_abs", "first"):
            a = float(lhs.get(key, 0.0))
            b = float(rhs.get(key, 0.0))
            tol = max(1e-2, 1e-5 * max(abs(a), abs(b), 1.0))
            if abs(a - b) > tol:
                return False
        return True

    @staticmethod
    def _format_signature(sig: dict[str, Any]) -> str:
        return (
            f"numel={int(sig.get('numel', -1))} "
            f"sum={float(sig.get('sum', 0.0)):.6g} "
            f"abs_sum={float(sig.get('abs_sum', 0.0)):.6g} "
            f"max_abs={float(sig.get('max_abs', 0.0)):.6g} "
            f"first={float(sig.get('first', 0.0)):.6g}")

    def _send_block_migration(self, request_id: str,
                              context_block_ids: list[int],
                              remote_address: str,
                              layers: list[dict[str, Any]],
                              logical_block_size: int = 0,
                              fused: bool = False) -> None:
        try:
            comm, rank = self.comms[remote_address]
            layer_order = [layer["name"] for layer in layers]
            if _LICHT_PROBE:
                logger.info(
                    "HCCL block migration send start req=%s logical_blocks=%d "
                    "layers=%d logical_block_size=%d remote=%s", request_id,
                    len(context_block_ids), len(layer_order),
                    logical_block_size, remote_address)
            if fused:
                timing = self._send_fused_blocks(comm, rank ^ 1, layer_order,
                                                 context_block_ids,
                                                 logical_block_size)
                if _LICHT_HCCL_PROFILE:
                    logger.info("HCCL-FUSED-PROFILE send req=%s bytes=%d "
                                "gather_ms=%.2f send_ms=%.2f", request_id,
                                timing[0], timing[1], timing[2])
            else:
                for layer_name in layer_order:
                    kv_cache = self.kv_caches[layer_name]
                    block_dim = self._infer_block_dim(kv_cache)
                    physical_block_ids, physical_block_size = (
                        self._expand_physical_block_ids(
                            kv_cache, block_dim, context_block_ids,
                            logical_block_size))
                    tensor = self._gather_blocks(kv_cache, block_dim,
                                                 physical_block_ids)
                    if _LICHT_PROBE or _LICHT_KV_CHECK:
                        logger.info(
                            "HCCL KV send layout req=%s layer=%s src_shape=%s "
                            "src_stride=%s gathered_shape=%s gathered_stride=%s "
                            "block_dim=%d logical_blocks=%s physical_blocks=%s "
                            "physical_block_size=%d", request_id, layer_name,
                            tuple(kv_cache.shape), tuple(kv_cache.stride()),
                            tuple(tensor.shape), tuple(tensor.stride()),
                            block_dim, context_block_ids[:8],
                            physical_block_ids[:12], physical_block_size)
                    if _LICHT_KV_CHECK:
                        sig = self._tensor_signature(tensor)
                        logger.info(
                            "HCCL KV send checksum req=%s layer=%s %s",
                            request_id, layer_name,
                            self._format_signature(sig))
                    self.send(comm, tensor, rank ^ 1)
            self._mark_send_complete([request_id])
            if _LICHT_PROBE:
                logger.info(
                    "HCCL block migration send done req=%s logical_blocks=%d "
                    "layers=%d remote=%s", request_id,
                    len(context_block_ids), len(layer_order), remote_address)
        except Exception:
            logger.exception("HCCL block migration send failed req=%s remote=%s",
                             request_id, remote_address)
            self._mark_send_failed([request_id], "block_migration_send_failed")

    def _send_fused_blocks(self, comm, dst: int, layer_order: list[str],
                           logical_block_ids: list[int],
                           logical_block_size: int) -> tuple[int, float, float]:
        from vllm.v1.core.sched.licht_v3.fused_scatter import get_gather
        kv_caches = [self.kv_caches[name] for name in layer_order]
        block_dim = self._infer_block_dim(kv_caches[0])
        physical_ids, _ = self._expand_physical_block_ids(
            kv_caches[0], block_dim, logical_block_ids, logical_block_size)
        return self._send_fused_physical_blocks(comm, dst, layer_order,
                                                physical_ids)

    def _send_fused_physical_blocks(self, comm, dst: int,
                                    layer_order: list[str],
                                    physical_ids: list[int]
                                    ) -> tuple[int, float, float]:
        from vllm.v1.core.sched.licht_v3.fused_scatter import get_gather
        kv_caches = [self.kv_caches[name] for name in layer_order]
        rest, payload_elements = self._fused_cache_layout(kv_caches)
        bytes_per_block = (len(kv_caches) * 2 * payload_elements
                           * kv_caches[0].element_size())
        if (self._pipeline_enabled
                and len(physical_ids) * bytes_per_block >= self._pipeline_min_bytes):
            return self._send_fused_pipeline(comm, dst, kv_caches,
                                             physical_ids, bytes_per_block)
        gather = get_gather("npu")
        if gather is None:
            raise RuntimeError("NPU fused KV gather is unavailable")
        blocks = torch.tensor(physical_ids, dtype=torch.int64,
                              device=self.device)
        shape = (len(physical_ids), len(kv_caches), 2) + rest
        staging = self._get_fused_staging("send", shape,
                                          kv_caches[0].dtype)
        started = time.perf_counter()
        with torch.npu.stream(self._send_stream):
            gather(staging, blocks, kv_caches, len(physical_ids),
                   len(kv_caches), 1, kv_caches[0].shape[1],
                   payload_elements)
        self._send_stream.synchronize()
        gather_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        self.send(comm, staging, dst, self._send_stream)
        return (staging.nbytes, gather_ms,
                (time.perf_counter() - started) * 1000.0)

    def _send_fused_pipeline(self, comm, dst: int,
                             kv_caches: list[torch.Tensor],
                             physical_ids: list[int],
                             bytes_per_block: int
                             ) -> tuple[int, float, float]:
        from vllm.v1.core.sched.licht_v3.fused_scatter import get_gather
        gather = get_gather("npu")
        if gather is None:
            raise RuntimeError("NPU fused KV gather is unavailable")
        chunk_blocks = max(1, self._pipeline_chunk_bytes // bytes_per_block)
        send_done: list[Optional[torch.npu.Event]] = [None, None]
        total_bytes = len(physical_ids) * bytes_per_block
        started = time.perf_counter()
        chunks = 0
        rest, payload_elements = self._fused_cache_layout(kv_caches)
        for offset in range(0, len(physical_ids), chunk_blocks):
            ids = physical_ids[offset:offset + chunk_blocks]
            slot = chunks & 1
            with torch.npu.stream(self._gather_stream):
                if send_done[slot] is not None:
                    self._gather_stream.wait_event(send_done[slot])
                blocks = torch.tensor(ids, dtype=torch.int64,
                                      device=self.device)
                staging = self._get_fused_staging(
                    f"send_pipeline_{slot}",
                    (len(ids), len(kv_caches), 2) + rest,
                    kv_caches[0].dtype)
                gather(staging, blocks, kv_caches, len(ids), len(kv_caches),
                       1, kv_caches[0].shape[1], payload_elements)
                ready = torch.npu.Event()
                ready.record(self._gather_stream)
            with torch.npu.stream(self._send_stream):
                self._send_stream.wait_event(ready)
                self.hccl.hcclSend(staging, dst, comm, self._send_stream)
                done = torch.npu.Event()
                done.record(self._send_stream)
                send_done[slot] = done
            chunks += 1
        self._send_stream.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if _LICHT_HCCL_PROFILE:
            logger.info("HCCL-PIPELINE send bytes=%d chunks=%d chunk_mb=%d "
                        "total_ms=%.2f", total_bytes, chunks,
                        self._pipeline_chunk_bytes // 1024**2, elapsed_ms)
        return total_bytes, 0.0, elapsed_ms

    def _get_fused_staging(self, direction: str, shape: tuple[int, ...],
                           dtype: torch.dtype) -> torch.Tensor:
        """Reuse small fused staging buffers; HCCL send/recv is synchronous."""
        numel = 1
        for dim in shape:
            numel *= dim
        required_bytes = numel * torch.empty((), dtype=dtype).element_size()
        cached = self._fused_staging.get(direction)
        if (cached is not None and cached.dtype == dtype
                and cached.numel() >= numel):
            return cached.reshape(-1)[:numel].view(shape)
        staging = torch.empty(shape, dtype=dtype, device=self.device)
        if required_bytes <= self._fused_staging_max_bytes:
            self._fused_staging[direction] = staging
        return staging

    def _enqueue_block_migration(self, request_id: str,
                                 context_block_ids: list[int],
                                 remote_address: str,
                                 layers: list[dict[str, Any]],
                                 logical_block_size: int,
                                 fused: bool) -> None:
        """Serialize migrations per peer/communicator in control-plane order."""
        with self._send_queue_lock:
            work_queue = self._send_queues.get(remote_address)
            if work_queue is None:
                work_queue = queue.Queue()
                self._send_queues[remote_address] = work_queue
                threading.Thread(target=self._run_send_queue,
                                 args=(remote_address, work_queue),
                                 daemon=True).start()
        self._stall_track("send", remote_address, [request_id], "queued")
        work_queue.put((request_id, context_block_ids, layers,
                        logical_block_size, fused, [request_id],
                        time.monotonic()))

    def _enqueue_fused_physical_migration(self, request_id: str,
                                          remote_address: str,
                                          layers: list[dict[str, Any]],
                                          physical_ids: list[int],
                                          completion_request_ids: Optional[
                                              list[str]] = None) -> None:
        with self._send_queue_lock:
            work_queue = self._send_queues.get(remote_address)
            if work_queue is None:
                work_queue = queue.Queue()
                self._send_queues[remote_address] = work_queue
                threading.Thread(target=self._run_send_queue,
                                 args=(remote_address, work_queue),
                                 daemon=True).start()
        completion_ids = completion_request_ids or [request_id]
        self._stall_track("send", remote_address, completion_ids, "queued")
        work_queue.put((request_id, None, layers, 0, physical_ids,
                        completion_ids,
                        time.monotonic()))

    def _run_send_queue(self, remote_address: str, work_queue: queue.Queue
                        ) -> None:
        while True:
            (request_id, block_ids, layers, logical_block_size, fused,
             completion_request_ids, enqueued_at) = work_queue.get()
            queue_wait_ms = (time.monotonic() - enqueued_at) * 1000.0
            try:
                self._stall_track("send", remote_address,
                                  completion_request_ids, "dequeued")
                with torch.npu.device(self.device):
                    if isinstance(fused, list):
                        comm, rank = self.comms[remote_address]
                        self._stall_track(
                            "send", remote_address, completion_request_ids,
                            "send_fused_physical_blocks")
                        timing = self._send_fused_physical_blocks(
                            comm, rank ^ 1,
                            [layer["name"] for layer in layers], fused)
                        if _LICHT_HCCL_PROFILE:
                            logger.info(
                                "HCCL-FUSED-PROFILE send-batch req=%s "
                                "bytes=%d queue_wait_ms=%.2f gather_ms=%.2f "
                                "send_ms=%.2f",
                                request_id, timing[0], queue_wait_ms,
                                timing[1], timing[2])
                        self._mark_send_complete(completion_request_ids)
                    else:
                        self._stall_track(
                            "send", remote_address, completion_request_ids,
                            "send_block_migration")
                        self._send_block_migration(request_id, block_ids,
                                                   remote_address, layers,
                                                   logical_block_size, fused)
            except Exception as exc:
                logger.exception(
                    "HCCL send queue task failed req=%s remote=%s",
                    request_id, remote_address)
                self._mark_send_failed(completion_request_ids, str(exc))
            finally:
                self._stall_done("send", remote_address,
                                 completion_request_ids)
                work_queue.task_done()

    def wait_for_outbound_idle(self, timeout_s: float) -> bool:
        """Wait for previously published bridges and HCCL sends to drain.

        This is called by the producer at the start of the next model step.
        Waiting there gives decode enough time to receive the previous prefill
        response and issue BRIDGE_POP, without deadlocking the response itself.
        """
        started = time.monotonic()
        deadline = started + max(timeout_s, 0.0)
        initial: Optional[tuple[int, int, int]] = None
        peak_bridges = peak_sends = peak_requests = 0
        bridge_clear_ms: Optional[float] = None
        send_first_ms: Optional[float] = None
        send_clear_ms: Optional[float] = None
        while True:
            with self.state_lock:
                pending_bridges = len(self.bridge_queue)
                pending_requests = len(self._outbound_pending_req_ids)
            with self._send_queue_lock:
                pending_sends = sum(
                    work_queue.unfinished_tasks
                    for work_queue in self._send_queues.values())
            elapsed_ms = (time.monotonic() - started) * 1000.0
            if initial is None:
                initial = (pending_bridges, pending_sends, pending_requests)
            peak_bridges = max(peak_bridges, pending_bridges)
            peak_sends = max(peak_sends, pending_sends)
            peak_requests = max(peak_requests, pending_requests)
            if pending_bridges == 0 and bridge_clear_ms is None:
                bridge_clear_ms = elapsed_ms
            if pending_sends > 0 and send_first_ms is None:
                send_first_ms = elapsed_ms
            if pending_sends > 0:
                # More bridge pops may enqueue work after an earlier temporary
                # clear; only the final 0 transition is the send milestone.
                send_clear_ms = None
            elif send_first_ms is not None and send_clear_ms is None:
                send_clear_ms = elapsed_ms
            if (pending_bridges == 0 and pending_sends == 0
                    and pending_requests == 0):
                self._last_outbound_wait_stats = {
                    "start_bridges": initial[0],
                    "start_sends": initial[1],
                    "start_requests": initial[2],
                    "peak_bridges": peak_bridges,
                    "peak_sends": peak_sends,
                    "peak_requests": peak_requests,
                    "bridge_clear_ms": bridge_clear_ms or 0.0,
                    "send_first_ms": send_first_ms or 0.0,
                    "send_clear_ms": send_clear_ms or 0.0,
                    "outbound_clear_ms": elapsed_ms,
                    "send_window_ms": (
                        (send_clear_ms or elapsed_ms) - send_first_ms
                        if send_first_ms is not None else 0.0),
                    "post_bridge_tail_ms": max(
                        0.0, elapsed_ms - (bridge_clear_ms or 0.0)),
                    "post_transfer_tail_ms": max(
                        0.0, elapsed_ms - max(
                            bridge_clear_ms or 0.0, send_clear_ms or 0.0)),
                    "end_bridges": 0,
                    "end_sends": 0,
                    "end_requests": 0,
                }
                return True
            if time.monotonic() >= deadline:
                self._last_outbound_wait_stats = {
                    "start_bridges": initial[0],
                    "start_sends": initial[1],
                    "start_requests": initial[2],
                    "peak_bridges": peak_bridges,
                    "peak_sends": peak_sends,
                    "peak_requests": peak_requests,
                    "bridge_clear_ms": bridge_clear_ms or 0.0,
                    "send_first_ms": send_first_ms or 0.0,
                    "send_clear_ms": send_clear_ms or 0.0,
                    "outbound_clear_ms": elapsed_ms,
                    "send_window_ms": (
                        (send_clear_ms or elapsed_ms) - send_first_ms
                        if send_first_ms is not None else 0.0),
                    "post_bridge_tail_ms": (
                        max(0.0, elapsed_ms - bridge_clear_ms)
                        if bridge_clear_ms is not None else 0.0),
                    "post_transfer_tail_ms": (
                        max(0.0, elapsed_ms - max(
                            bridge_clear_ms or 0.0, send_clear_ms or 0.0))
                        if (bridge_clear_ms is not None
                            and send_clear_ms is not None) else 0.0),
                    "end_bridges": pending_bridges,
                    "end_sends": pending_sends,
                    "end_requests": pending_requests,
                }
                logger.warning(
                    "HCCL transfer barrier timeout pending_bridges=%d "
                    "pending_sends=%d pending_requests=%d timeout_s=%.1f",
                    pending_bridges, pending_sends, pending_requests, timeout_s)
                return False
            time.sleep(0.002)

    def get_last_outbound_wait_stats(self) -> dict[str, float | int]:
        return dict(getattr(self, "_last_outbound_wait_stats", {}))

    @staticmethod
    def _stall_task_key(kind: str, remote_address: str,
                        request_ids: list[str]) -> str:
        return f"{kind}:{remote_address}:{','.join(request_ids)}"

    def _stall_track(self, kind: str, remote_address: str,
                     request_ids: list[str], stage: str) -> None:
        if not _LICHT_STALL_PROBE:
            return
        now = time.monotonic()
        key = self._stall_task_key(kind, remote_address, request_ids)
        with self._stall_tasks_lock:
            task = self._stall_tasks.setdefault(key, {
                "kind": kind,
                "peer": remote_address,
                "request_ids": list(request_ids),
                "started": now,
                "last_logged": 0.0,
            })
            task.update(stage=stage, stage_started=now,
                        thread_ident=threading.get_ident())

    def _stall_done(self, kind: str, remote_address: str,
                    request_ids: list[str]) -> None:
        if not _LICHT_STALL_PROBE:
            return
        key = self._stall_task_key(kind, remote_address, request_ids)
        with self._stall_tasks_lock:
            self._stall_tasks.pop(key, None)

    def _run_stall_watchdog(self) -> None:
        timeout = max(_LICHT_STALL_TIMEOUT_S, 0.1)
        while True:
            time.sleep(min(timeout, 1.0))
            now = time.monotonic()
            reports = []
            with self._stall_tasks_lock:
                for task in self._stall_tasks.values():
                    age = now - task["stage_started"]
                    if age >= timeout and now - task["last_logged"] >= timeout:
                        task["last_logged"] = now
                        reports.append(dict(task, stage_age=age))
            for task in reports:
                frame = sys._current_frames().get(task.get("thread_ident"))
                stack = ("".join(traceback.format_stack(frame)).rstrip()
                         if frame is not None else "<worker frame unavailable>")
                logger.warning(
                    "HCCL-STALL kind=%s peer=%s request_ids=%s stage=%s "
                    "stage_age_s=%.1f total_age_s=%.1f thread=%s\n"
                    "HCCL-STALL worker stack:\n%s",
                    task["kind"], task["peer"], task["request_ids"],
                    task["stage"], task["stage_age"],
                    now - task["started"], task.get("thread_ident"), stack)

    def _get_recv_queue(self, remote_address: str) -> queue.Queue:
        with self._recv_queue_lock:
            work_queue = self._recv_queues.get(remote_address)
            if work_queue is None:
                work_queue = queue.Queue()
                self._recv_queues[remote_address] = work_queue
                threading.Thread(target=self._run_recv_queue,
                                 args=(remote_address, work_queue),
                                 daemon=True).start()
            return work_queue

    def _run_recv_queue(self, remote_address: str,
                        work_queue: queue.Queue) -> None:
        while True:
            task = work_queue.get()
            request_ids = task[0]
            try:
                (_, comm, src, layers, destination_ids, block_size,
                 valid_ranges, *extra) = task
                queued_at = extra[0] if extra else time.monotonic()
                self._stall_track("recv", remote_address, request_ids,
                                  "dequeued")
                queue_wait_ms = (time.monotonic() - queued_at) * 1000.0
                worker_started = time.monotonic()
                launch_ts = time.time()
                for request_id in request_ids:
                    self._delay_free_ts.setdefault(request_id, {})[
                        "migration_launch_ts"] = launch_ts
                with torch.npu.device(self.device):
                    self._stall_track("recv", remote_address, request_ids,
                                      "recv_fused_blocks")
                    copied_layers, timing = self._recv_fused_blocks(
                        comm, src, layers, destination_ids, 0, block_size,
                        valid_ranges)
                now = time.time()
                with self.state_lock:
                    for request_id in request_ids:
                        self._delay_free_ts.setdefault(request_id, {})[
                            "migration_complete_ts"] = now
                        self.completed_recving_req_ids.add(request_id)
                        self._recv_inflight.discard(request_id)
                    self._recv_completion_event.set()
                for request_id in request_ids:
                    decode_timestamps = self._delay_free_ts.get(
                        request_id, {}).copy()
                    self._queue_release_callback(
                        request_id, remote_address, decode_timestamps)
                if _LICHT_HCCL_PROFILE:
                    logger.info(
                        "HCCL async recv done nreq=%d layers=%d bytes=%d "
                        "queue_wait_ms=%.2f worker_ms=%.2f recv_ms=%.2f "
                        "scatter_ms=%.2f remote=%s",
                        len(request_ids), copied_layers, timing[0],
                        queue_wait_ms,
                        (time.monotonic() - worker_started) * 1000.0,
                        timing[1], timing[2], remote_address)
            except Exception:
                with self.state_lock:
                    for request_id in request_ids:
                        self._recv_inflight.discard(request_id)
                logger.exception("HCCL async recv failed nreq=%d remote=%s",
                                 len(request_ids), remote_address)
            finally:
                self._stall_done("recv", remote_address, request_ids)
                work_queue.task_done()

    def _queue_release_callback(
            self, request_id: str, remote_address: str,
            decode_timestamps: Optional[dict[str, float]] = None) -> None:
        """Send RELEASE independently of model-step cadence."""
        if self._release_thread is None:
            self._send_release_callback(request_id, remote_address,
                                        decode_timestamps)
            return
        self._release_callback_queue.put(
            (request_id, remote_address, decode_timestamps or {}))

    def _run_release_queue(self) -> None:
        context = zmq.Context()
        sockets: dict[str, zmq.Socket] = {}
        try:
            while True:
                first = self._release_callback_queue.get()
                items = [first]
                # recv completion publishes a whole fused batch in a tight
                # loop. Coalesce it into one ZMQ round trip per producer.
                deadline = time.monotonic() + 0.002
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        items.append(self._release_callback_queue.get(
                            timeout=remaining))
                    except queue.Empty:
                        break
                groups: dict[str, list[tuple[str, dict[str, float]]]] = {}
                for request_id, remote_address, timestamps in items:
                    groups.setdefault(remote_address, []).append(
                        (request_id, timestamps))
                failed: list[tuple[str, str, dict[str, float]]] = []
                for remote_address, requests in groups.items():
                    try:
                        started = time.perf_counter()
                        sock = sockets.get(remote_address)
                        if sock is None:
                            sock = context.socket(zmq.DEALER)
                            sock.setsockopt(zmq.LINGER, 0)
                            sock.setsockopt(zmq.SNDTIMEO, 1000)
                            sock.setsockopt(zmq.RCVTIMEO, 1000)
                            sock.setsockopt_string(
                                zmq.IDENTITY,
                                f"{self.zmq_address}#release")
                            sock.connect(f"tcp://{remote_address}")
                            sockets[remote_address] = sock
                        payload = {
                            "cmd": "RELEASE_BATCH",
                            "requests": [{
                                "request_id": request_id,
                                "timestamps": timestamps,
                            } for request_id, timestamps in requests],
                        }
                        sock.send(msgpack.dumps(payload))
                        response = msgpack.loads(sock.recv())
                        if (response.get("ret") != 0
                                or response.get("released") != len(requests)):
                            raise RuntimeError(
                                f"RELEASE_BATCH rejected: {response}")
                        now = time.time()
                        for request_id, _ in requests:
                            self._delay_free_ts.setdefault(request_id, {})[
                                "release_callback_sent_ts"] = now
                        if _LICHT_HCCL_PROFILE:
                            logger.info(
                                "HCCL RELEASE_BATCH sent nreq=%d rpc_ms=%.2f "
                                "remote=%s", len(requests),
                                (time.perf_counter() - started) * 1000.0,
                                remote_address)
                    except Exception:
                        logger.exception(
                            "HCCL async RELEASE_BATCH failed nreq=%d "
                            "remote=%s; retrying", len(requests),
                            remote_address)
                        sock = sockets.pop(remote_address, None)
                        if sock is not None:
                            sock.close(linger=0)
                        failed.extend((request_id, remote_address, timestamps)
                                      for request_id, timestamps in requests)
                for _ in items:
                    self._release_callback_queue.task_done()
                if failed:
                    time.sleep(0.05)
                    for item in failed:
                        self._release_callback_queue.put(item)
        finally:  # pragma: no cover - daemon worker lives for process lifetime
            for sock in sockets.values():
                sock.close(linger=0)
            context.term()

    def launch_block_migration(self, request_id: str,
                               context_block_ids: list[int],
                               decoding_block_ids: list[int],
                               remote_address: str,
                               valid_external_tokens: int = 0,
                               logical_block_size: int = 0) -> bool:
        if not context_block_ids or not decoding_block_ids:
            with self.state_lock:
                self.completed_recving_req_ids.add(request_id)
            self._queue_release_callback(request_id, remote_address)
            return True

        if len(context_block_ids) == len(decoding_block_ids) + 1:
            context_block_ids = context_block_ids[:len(decoding_block_ids)]

        num_pairs = min(len(context_block_ids), len(decoding_block_ids))
        if num_pairs != len(context_block_ids) or num_pairs != len(
                decoding_block_ids):
            logger.warning(
                "HCCL BLOCK_MIGRATE mismatched block_ids, req=%s, src=%d, "
                "dst=%d, copy=%d", request_id, len(context_block_ids),
                len(decoding_block_ids), num_pairs)
        context_block_ids = context_block_ids[:num_pairs]
        decoding_block_ids = decoding_block_ids[:num_pairs]

        with self._recv_locks_lock:
            recv_lock = self._recv_locks.get(remote_address)
            if recv_lock is None:
                recv_lock = threading.Lock()
                self._recv_locks[remote_address] = recv_lock
        recv_lock.acquire()
        try:
            t0 = time.time()
            if _LICHT_PROBE:
                logger.info(
                    "HCCL block migration recv start req=%s logical_src=%d "
                    "logical_dst=%d logical_block_size=%d remote=%s", request_id,
                    len(context_block_ids), len(decoding_block_ids),
                    logical_block_size, remote_address)
            _, (comm, rank) = self.create_connect(remote_address)
            payload = self._rpc(remote_address, {
                "cmd": "BLOCK_MIGRATE",
                "request_id": request_id,
                "context_block_ids": context_block_ids,
                "logical_block_size": int(logical_block_size),
            })
            if payload.get("ret") != 0:
                logger.warning("HCCL BLOCK_MIGRATE rejected req=%s: %s",
                               request_id, payload)
                return False

            if payload.get("fused", False):
                copied_layers, recv_timing = self._recv_fused_blocks(
                    comm, rank ^ 1, payload["layers"], decoding_block_ids,
                    valid_external_tokens, logical_block_size)
                if _LICHT_HCCL_PROFILE:
                    logger.info("HCCL-FUSED-PROFILE recv req=%s bytes=%d "
                                "recv_ms=%.2f scatter_ms=%.2f", request_id,
                                recv_timing[0], recv_timing[1], recv_timing[2])
                current_stream().synchronize()
                self._delay_free_ts.setdefault(request_id, {})[
                    "migration_complete_ts"] = time.time()
                with self.state_lock:
                    self.completed_recving_req_ids.add(request_id)
                self._queue_release_callback(
                    request_id, remote_address,
                    self._delay_free_ts.get(request_id, {}).copy())
                if _LICHT_PROBE:
                    logger.info(
                        "HCCL fused migration recv done req=%s logical_blocks=%d "
                        "layers=%d ms=%.1f remote=%s", request_id, num_pairs,
                        copied_layers, (time.time() - t0) * 1000.0,
                        remote_address)
                return True

            first_error: Optional[str] = None
            copied_layers = 0
            for layer in payload.get("layers", []):
                layer_name = layer["name"]
                dtype = getattr(torch, layer["dtype"])
                recv_tensor = torch.empty(layer["shape"],
                                          dtype=dtype,
                                          device=self.device)
                self.recv(comm, recv_tensor, rank ^ 1)

                kv_cache = self.kv_caches.get(layer_name)
                if kv_cache is None:
                    if first_error is None:
                        first_error = (
                            f"local KV cache missing for layer {layer_name}")
                    continue

                remote_dtype = str(layer.get("dtype", ""))
                local_dtype = str(kv_cache.dtype).replace("torch.", "")
                if remote_dtype and remote_dtype != local_dtype:
                    if first_error is None:
                        first_error = (
                            "remote/local KV dtype mismatch for layer "
                            f"{layer_name}: remote={remote_dtype}, "
                            f"local={local_dtype}")
                    continue

                block_dim = self._infer_block_dim(kv_cache)
                physical_decoding_block_ids, physical_block_size = (
                    self._expand_physical_block_ids(
                        kv_cache, block_dim, decoding_block_ids,
                        logical_block_size))
                if int(layer.get("block_dim", block_dim)) != block_dim:
                    if first_error is None:
                        first_error = (
                            "remote/local KV block_dim mismatch for layer "
                            f"{layer_name}: remote={layer.get('block_dim')}, "
                            f"local={block_dim}")
                    continue
                expected_shape = list(kv_cache.shape)
                expected_shape[block_dim] = len(physical_decoding_block_ids)
                if list(recv_tensor.shape) != expected_shape:
                    if first_error is None:
                        first_error = (
                            "remote/local KV shape mismatch for layer "
                            f"{layer_name}: remote={list(recv_tensor.shape)}, "
                            f"expected={expected_shape}")
                    continue

                remote_sig = layer.get("signature")
                recv_sig: Optional[dict[str, Any]] = None
                if _LICHT_KV_CHECK and isinstance(remote_sig, dict):
                    recv_sig = self._tensor_signature(recv_tensor)
                    logger.info(
                        "HCCL KV recv checksum req=%s layer=%s %s",
                        request_id, layer_name,
                        self._format_signature(recv_sig))
                    if not self._signature_close(remote_sig, recv_sig):
                        if first_error is None:
                            first_error = (
                                "HCCL KV recv checksum mismatch for layer "
                                f"{layer_name}: remote="
                                f"{self._format_signature(remote_sig)}, "
                                f"recv={self._format_signature(recv_sig)}")
                        continue

                self._scatter_blocks(kv_cache, block_dim,
                                     physical_decoding_block_ids, recv_tensor)
                if _LICHT_PROBE or _LICHT_KV_CHECK:
                    logger.info(
                        "HCCL KV recv layout req=%s layer=%s dst_shape=%s "
                        "dst_stride=%s recv_shape=%s recv_stride=%s "
                        "block_dim=%d logical_dst=%s physical_dst=%s "
                        "physical_block_size=%d valid_external=%d",
                        request_id, layer_name,
                        tuple(kv_cache.shape), tuple(kv_cache.stride()),
                        tuple(recv_tensor.shape), tuple(recv_tensor.stride()),
                        block_dim, decoding_block_ids[:8],
                        physical_decoding_block_ids[:12],
                        physical_block_size, valid_external_tokens)
                if _LICHT_KV_CHECK:
                    written = self._gather_blocks(kv_cache, block_dim,
                                                  physical_decoding_block_ids)
                    written_sig = self._tensor_signature(written)
                    if recv_sig is None:
                        recv_sig = self._tensor_signature(recv_tensor)
                    logger.info(
                        "HCCL KV write checksum req=%s layer=%s %s",
                        request_id, layer_name,
                        self._format_signature(written_sig))
                    if not self._signature_close(recv_sig, written_sig):
                        if first_error is None:
                            first_error = (
                                "HCCL KV write checksum mismatch for layer "
                                f"{layer_name}: recv="
                                f"{self._format_signature(recv_sig)}, "
                                f"written="
                                f"{self._format_signature(written_sig)}")
                        continue
                self._zero_invalid_tail(kv_cache, block_dim,
                                        physical_decoding_block_ids,
                                        valid_external_tokens,
                                        physical_block_size)
                copied_layers += 1

            if first_error is not None:
                raise RuntimeError(first_error)
            if copied_layers == 0:
                raise RuntimeError("No HCCL KV layers were copied")

            current_stream().synchronize()
            self._delay_free_ts.setdefault(request_id, {})[
                "migration_complete_ts"] = time.time()
            with self.state_lock:
                self.completed_recving_req_ids.add(request_id)
            self._queue_release_callback(
                request_id, remote_address,
                self._delay_free_ts.get(request_id, {}).copy())
            if _LICHT_PROBE:
                logger.info(
                    "HCCL block migration recv done req=%s logical_blocks=%d "
                    "layers=%d ms=%.1f remote=%s", request_id, num_pairs,
                    copied_layers, (time.time() - t0) * 1000.0,
                    remote_address)
            return True
        except Exception:
            logger.exception("HCCL block migration failed req=%s remote=%s",
                             request_id, remote_address)
            return False
        finally:
            recv_lock.release()

    def launch_block_migrations(
            self, migrations: list[tuple[str, list[int], list[int], str, int,
                                         int]]) -> dict[str, bool]:
        """Move a scheduler batch with one fused HCCL message per peer.

        Tuple fields are request id, producer blocks, decode blocks, peer,
        valid external tokens, and logical block size.  The caller only uses
        this after all bridge entries have been popped, so no request can be
        skipped after the producer has consumed its bridge entry.
        """
        if len(migrations) < 2:
            req, src, dst, peer, valid, block_size = migrations[0]
            return {req: self.launch_block_migration(req, src, dst, peer,
                                                      valid, block_size)}
        peer = migrations[0][3]
        block_size = migrations[0][5]
        if any(item[3] != peer or item[5] != block_size for item in migrations):
            return {req: self.launch_block_migration(req, src, dst, remote,
                                                      valid, size)
                    for req, src, dst, remote, valid, size in migrations}
        with self._recv_locks_lock:
            recv_lock = self._recv_locks.setdefault(peer, threading.Lock())
        with recv_lock:
            try:
                _, (comm, rank) = self.create_connect(peer)
                source_ids: list[int] = []
                destination_ids: list[int] = []
                valid_ranges: list[tuple[list[int], int]] = []
                for _, source, destination, _, valid, _ in migrations:
                    count = min(len(source), len(destination))
                    if count <= 0:
                        raise RuntimeError("empty migration in HCCL batch")
                    source_ids.extend(source[:count])
                    destination_ids.extend(destination[:count])
                    valid_ranges.append((destination[:count], valid))
                payload = self._rpc(peer, {
                    "cmd": "BLOCK_MIGRATE_BATCH",
                    "migrations": [{
                        "request_id": req,
                        "context_block_ids": source[:min(len(source), len(dst))],
                        "logical_block_size": size,
                    } for req, source, dst, _, _, size in migrations],
                })
                if payload.get("ret") != 0 or not payload.get("fused"):
                    raise RuntimeError(f"HCCL batch rejected: {payload}")
                copied_layers, timing = self._recv_fused_blocks(
                    comm, rank ^ 1, payload["layers"], destination_ids, 0,
                    block_size, valid_ranges)
                if _LICHT_HCCL_PROFILE:
                    logger.info("HCCL-FUSED-PROFILE recv-batch nreq=%d "
                                "bytes=%d recv_ms=%.2f scatter_ms=%.2f",
                                len(migrations), timing[0], timing[1], timing[2])
                current_stream().synchronize()
                for req, _, _, _, _, _ in migrations:
                    self._delay_free_ts.setdefault(req, {})[
                        "migration_complete_ts"] = time.time()
                    with self.state_lock:
                        self.completed_recving_req_ids.add(req)
                    self._queue_release_callback(
                        req, peer, self._delay_free_ts.get(req, {}).copy())
                if _LICHT_PROBE:
                    logger.info("HCCL fused batch migration recv done nreq=%d "
                                "layers=%d", len(migrations), copied_layers)
                return {req: True for req, *_ in migrations}
            except Exception:
                logger.exception("HCCL batch migration failed nreq=%d peer=%s",
                                 len(migrations), peer)
                return {req: False for req, *_ in migrations}

    def launch_block_migrations_async(
            self, migrations: list[tuple[str, list[int], list[int], str, int,
                                         int]]) -> dict[str, bool]:
        """Post control-plane metadata now and receive KV on a peer queue.

        Requests remain WAITING_FOR_REMOTE_KVS until the queue worker adds them
        to completed_recving_req_ids.  Only the HCCL recv/scatter work moves to
        the background; ZMQ stays on the model-runner thread because sockets
        must not be shared across threads.
        """
        if not migrations:
            return {}
        peer = migrations[0][3]
        block_size = migrations[0][5]
        if any(item[3] != peer or item[5] != block_size
               for item in migrations):
            results: dict[str, bool] = {}
            for migration in migrations:
                results.update(self.launch_block_migrations_async([migration]))
            return results

        request_ids = [item[0] for item in migrations]
        with self.state_lock:
            already_queued = {
                request_id for request_id in request_ids
                if (request_id in self._recv_inflight
                    or request_id in self.completed_recving_req_ids)
            }
        pending = [item for item in migrations if item[0] not in already_queued]
        results = {request_id: True for request_id in already_queued}
        if not pending:
            return results

        try:
            _, (comm, rank) = self.create_connect(peer)
            destination_ids: list[int] = []
            valid_ranges: list[tuple[list[int], int]] = []
            rpc_migrations = []
            for req, source, destination, _, valid, size in pending:
                count = min(len(source), len(destination))
                if count <= 0:
                    raise RuntimeError("empty migration in HCCL async batch")
                source = source[:count]
                destination = destination[:count]
                destination_ids.extend(destination)
                valid_ranges.append((destination, valid))
                rpc_migrations.append({
                    "request_id": req,
                    "context_block_ids": source,
                    "logical_block_size": size,
                })
            payload = self._rpc(peer, {
                "cmd": "BLOCK_MIGRATE_BATCH",
                "migrations": rpc_migrations,
            })
            if payload.get("ret") != 0 or not payload.get("fused"):
                raise RuntimeError(f"HCCL async batch rejected: {payload}")
            pending_ids = [item[0] for item in pending]
            queued_ts = time.time()
            for request_id in pending_ids:
                self._delay_free_ts.setdefault(request_id, {})[
                    "migration_queued_ts"] = queued_ts
            with self.state_lock:
                self._recv_inflight.update(pending_ids)
            self._stall_track("recv", peer, pending_ids, "queued")
            self._get_recv_queue(peer).put((
                pending_ids, comm, rank ^ 1, payload["layers"],
                destination_ids, block_size, valid_ranges,
                time.monotonic()))
            results.update({request_id: True for request_id in pending_ids})
            if _LICHT_PROBE:
                logger.info(
                    "HCCL async recv queued nreq=%d blocks=%d remote=%s",
                    len(pending_ids), len(destination_ids), peer)
        except Exception:
            logger.exception("HCCL async recv setup failed nreq=%d peer=%s",
                             len(pending), peer)
            results.update({item[0]: False for item in pending})
        return results

    def _peer_key(self, comm) -> int:
        key = getattr(comm, "value", None)
        return int(key) if key is not None else id(comm)

    def _recv_stream_for(self, comm):
        if self._recv_stream is None:
            return None
        key = self._peer_key(comm)
        with self._recv_streams_lock:
            stream = self._recv_streams.get(key)
            if stream is None:
                if not self._recv_streams:
                    stream = self._recv_stream
                else:
                    import torch
                    stream = torch.npu.Stream(device=self.local_rank)
                    logger.info(
                        "HCCL per-peer recv stream created peer_key=%x "
                        "stream_id=%s", key,
                        getattr(stream, "stream_id", None))
                self._recv_streams[key] = stream
        return stream

    def _recv_fused_blocks(self, comm, src: int, layers: list[dict[str, Any]],
                           logical_block_ids: list[int], valid_tokens: int,
                           logical_block_size: int,
                           valid_ranges: Optional[list[tuple[list[int], int]]] = None
                           ) -> tuple[int, tuple[int, float, float]]:
        from vllm.v1.core.sched.licht_v3.fused_scatter import get_scatter
        if not self._can_fuse_layers(layers):
            raise RuntimeError("received fused KV migration with incompatible layout")
        layer_order = [layer["name"] for layer in layers]
        kv_caches = [self.kv_caches[name] for name in layer_order]
        rest, payload_elements = self._fused_cache_layout(kv_caches)
        block_dim = self._infer_block_dim(kv_caches[0])
        physical_ids, physical_block_size = self._expand_physical_block_ids(
            kv_caches[0], block_dim, logical_block_ids, logical_block_size)
        bytes_per_block = (len(kv_caches) * 2 * payload_elements
                           * kv_caches[0].element_size())
        if (self._pipeline_enabled
                and len(physical_ids) * bytes_per_block >= self._pipeline_min_bytes):
            timing = self._recv_fused_pipeline(comm, src, kv_caches,
                                               physical_ids,
                                               bytes_per_block)
            recv_ms, scatter_ms = timing[1], timing[2]
            staging = None
        else:
            timing = None
        scatter = get_scatter("npu")
        if scatter is None:
            raise RuntimeError("NPU fused KV scatter is unavailable")
        if timing is None:
            recv_stream = self._recv_stream_for(comm)
            staging = self._get_fused_staging(
                f"recv_{self._peer_key(comm):x}",
                (len(physical_ids), len(kv_caches), 2) + rest,
                kv_caches[0].dtype)
            started = time.perf_counter()
            self.recv(comm, staging, src, recv_stream)
            recv_ms = (time.perf_counter() - started) * 1000.0
            blocks = torch.tensor(physical_ids, dtype=torch.int64,
                                  device=self.device)
            started = time.perf_counter()
            with torch.npu.stream(recv_stream):
                scatter(staging, blocks, kv_caches, len(physical_ids),
                        len(kv_caches), 1, kv_caches[0].shape[1],
                        payload_elements)
            recv_stream.synchronize()
            scatter_ms = (time.perf_counter() - started) * 1000.0
        if valid_ranges is None:
            valid_ranges = [(logical_block_ids, valid_tokens)]
        # Keep tail sanitization off the model's default stream.  The old
        # path issued these writes on current_stream(), forcing the async recv
        # worker to synchronize unrelated decode forwards after every batch.
        with torch.npu.stream(self._scatter_stream):
            for logical_ids, valid in valid_ranges:
                ids, size = self._expand_physical_block_ids(
                    kv_caches[0], block_dim, logical_ids, logical_block_size)
                for kv_cache in kv_caches:
                    self._zero_invalid_tail(kv_cache, block_dim, ids, valid,
                                            size)
        self._scatter_stream.synchronize()
        total_bytes = len(physical_ids) * bytes_per_block
        return len(kv_caches), (total_bytes, recv_ms, scatter_ms)

    def _recv_fused_pipeline(self, comm, src: int,
                             kv_caches: list[torch.Tensor],
                             physical_ids: list[int],
                             bytes_per_block: int
                             ) -> tuple[int, float, float]:
        from vllm.v1.core.sched.licht_v3.fused_scatter import get_scatter
        scatter = get_scatter("npu")
        if scatter is None:
            raise RuntimeError("NPU fused KV scatter is unavailable")
        chunk_blocks = max(1, self._pipeline_chunk_bytes // bytes_per_block)
        scatter_done: list[Optional[torch.npu.Event]] = [None, None]
        started = time.perf_counter()
        chunks = 0
        recv_stream = self._recv_stream_for(comm)
        peer_tag = f"{self._peer_key(comm):x}"
        rest, payload_elements = self._fused_cache_layout(kv_caches)
        for offset in range(0, len(physical_ids), chunk_blocks):
            ids = physical_ids[offset:offset + chunk_blocks]
            slot = chunks & 1
            with torch.npu.stream(recv_stream):
                if scatter_done[slot] is not None:
                    recv_stream.wait_event(scatter_done[slot])
                staging = self._get_fused_staging(
                    f"recv_pipeline_{slot}_{peer_tag}",
                    (len(ids), len(kv_caches), 2) + rest,
                    kv_caches[0].dtype)
                self.hccl.hcclRecv(staging, src, comm, recv_stream)
                ready = torch.npu.Event()
                ready.record(recv_stream)
            # s53 2P fix: scatter on the SAME per-peer recv stream. The old
            # shared scatter stream re-serialized both peers (peer A scatter
            # queued behind peer B scatter, which waits B recv, which waits
            # B sender...) and re-closed the cross-pair deadlock cycle.
            with torch.npu.stream(recv_stream):
                blocks = torch.tensor(ids, dtype=torch.int64,
                                      device=self.device)
                scatter(staging, blocks, kv_caches, len(ids), len(kv_caches),
                        1, kv_caches[0].shape[1], payload_elements)
                done = torch.npu.Event()
                done.record(recv_stream)
                scatter_done[slot] = done
            chunks += 1
        recv_stream.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        total_bytes = len(physical_ids) * bytes_per_block
        if _LICHT_HCCL_PROFILE:
            logger.info("HCCL-PIPELINE recv bytes=%d chunks=%d chunk_mb=%d "
                        "total_ms=%.2f", total_bytes, chunks,
                        self._pipeline_chunk_bytes // 1024**2, elapsed_ms)
        return total_bytes, elapsed_ms, 0.0

    def send_tensor(
        self,
        tensor_id: str,
        tensor: torch.Tensor,
        remote_address: typing.Optional[str] = None,
    ) -> bool:
        if remote_address is None:
            with self.recv_store_cv:
                self.recv_store[tensor_id] = tensor
                self.recv_store_cv.notify()
            return True

        self.create_connect(remote_address)
        sock = self.socks[remote_address]
        comm, rank = self.comms[remote_address]
        payload = {
            "cmd": "PUT",
            "tensor_id": tensor_id,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
        }
        with self._rpc_lock:
            sock.send(msgpack.dumps(payload))
            ack = sock.recv()
        if ack != b"0":
            logger.warning("HCCL PUT rejected tensor_id=%s remote=%s",
                           tensor_id, remote_address)
            return False
        self.send(comm, tensor.to(self.device), rank ^ 1)
        return True

    def recv_tensor(
        self,
        tensor_id: str,
        remote_address: typing.Optional[str] = None,
    ) -> Optional[torch.Tensor]:
        if remote_address is None:
            with self.recv_store_cv:
                return self.recv_store.pop(tensor_id, None)

        self.create_connect(remote_address)
        sock = self.socks[remote_address]
        comm, rank = self.comms[remote_address]
        deadline = time.time() + float(
            self.config.get_from_extra_config("get_retry_timeout_s", 30.0))
        interval = max(
            float(
                self.config.get_from_extra_config("get_retry_interval_s",
                                                  0.002)), 1e-4)
        while True:
            with self._rpc_lock:
                sock.send(msgpack.dumps({
                    "cmd": "GET",
                    "tensor_id": tensor_id,
                }))
                payload = msgpack.loads(sock.recv())
            if payload.get("ret") == 0:
                tensor = torch.empty(payload["shape"],
                                     dtype=getattr(torch, payload["dtype"]),
                                     device=self.device)
                self.recv(comm, tensor, rank ^ 1)
                return tensor
            if time.time() >= deadline:
                logger.warning("HCCL GET timeout tensor_id=%s remote=%s",
                               tensor_id, remote_address)
                return None
            time.sleep(interval)

    def _send_release_callback(self, request_id: str,
                               remote_address: str,
                               extra_ts: Optional[dict[str, float]] = None
                               ) -> None:
        payload: dict[str, Any] = {
            "cmd": "RELEASE",
            "request_id": request_id,
        }
        if extra_ts:
            payload["timestamps"] = extra_ts
        resp = self._rpc(remote_address, payload)
        if resp.get("ret") != 0:
            logger.warning("HCCL RELEASE failed req=%s remote=%s resp=%s",
                           request_id, remote_address, resp)

    def wait_for_sent(self) -> None:
        return

    def wait_for_background_kv_event(self, timeout_s: float = 0.05) -> None:
        """Sleep an empty model step until async KV receive makes progress."""
        with self.state_lock:
            if self.completed_recving_req_ids:
                return
        self._recv_completion_event.wait(timeout=max(0.0, timeout_s))

    def get_finished(
            self, finished_req_ids: set[str], no_compile_layers
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        config = getattr(self, "config", None)
        if (finished_req_ids and config is not None
                and getattr(config, "is_kv_consumer", False)):
            self.cancel_unstarted_migrations(finished_req_ids)
        with self.state_lock:
            finished_sending = set(self.completed_release_req_ids)
            finished_recving = set(self.completed_recving_req_ids)
            self.completed_release_req_ids.clear()
            self.completed_recving_req_ids.clear()
            self._recv_completion_event.clear()
        return finished_sending or None, finished_recving or None

    def pop_delay_free_timestamps(
            self, req_ids: set[str]) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for req_id in req_ids:
            ts = self._delay_free_ts.pop(req_id, None)
            if ts:
                result[req_id] = ts
        return result

    def send(self, comm, tensor: torch.Tensor, dst: int, stream=None):
        assert tensor.device == self.device, (
            f"this HCCL communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}")
        if stream is None:
            stream = current_stream()

        with torch.npu.stream(stream):
            self.hccl.hcclSend(tensor, dst, comm, stream)
        stream.synchronize()

    def recv(self, comm, tensor: torch.Tensor, src: int, stream=None):
        assert tensor.device == self.device, (
            f"this HCCL communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}")
        if stream is None:
            stream = current_stream()

        with torch.npu.stream(stream):
            self.hccl.hcclRecv(tensor, src, comm, stream)
        stream.synchronize()

    def ping(self):
        sock = self.context.socket(zmq.DEALER)
        sock.setsockopt_string(zmq.IDENTITY, self.zmq_address)
        sock.connect(f"tcp://{self.proxy_address}")
        data = {
            "type": "P" if self.config.is_kv_producer else "D",
            "http_address": self.http_address,
            "zmq_address": self.zmq_address,
        }
        while True:
            sock.send(msgpack.dumps(data))
            time.sleep(3)
