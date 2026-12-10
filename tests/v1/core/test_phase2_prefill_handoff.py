# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus


class _Connector:
    _phase2_admission_gate = True
    _phase2_gate_threshold = 0.90

    def __init__(self) -> None:
        self.routed = []

    def mark_arena_sink(self, request) -> bool:
        self.routed.append(request.request_id)
        return True


def _request(request_id: str, tokens: int, status=RequestStatus.WAITING,
             computed: int = 0):
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=list(range(tokens)),
        status=status,
        num_computed_tokens=computed,
    )


def test_phase2_routes_only_fresh_handoffs_over_projection_gate() -> None:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.block_size = 10
    scheduler.connector = _Connector()
    scheduler.kv_cache_manager = SimpleNamespace(
        usage=0.89,
        block_pool=SimpleNamespace(num_gpu_blocks=100),
    )
    scheduler.waiting = [
        # One block reaches exactly 0.90 and remains on direct HCCL.
        _request("fits", 10),
        # Two blocks project to 0.91 and route through the arena.
        _request("route", 20),
        # An in-flight HCCL receive must never be redirected.
        _request("inflight", 100, RequestStatus.WAITING_FOR_REMOTE_KVS),
        # Existing computed blocks also mean the path is already committed.
        _request("computed", 100, computed=10),
    ]

    assert scheduler._route_phase2_prefill_handoffs() == 1
    assert scheduler.connector.routed == ["route"]


def test_phase2_gate_disabled_is_noop() -> None:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.block_size = 10
    scheduler.connector = _Connector()
    scheduler.connector._phase2_admission_gate = False
    scheduler.kv_cache_manager = SimpleNamespace(
        usage=1.0,
        block_pool=SimpleNamespace(num_gpu_blocks=100),
    )
    scheduler.waiting = [_request("request", 100)]

    assert scheduler._route_phase2_prefill_handoffs() == 0
    assert scheduler.connector.routed == []


def test_phase2_projection_accumulates_direct_hccl_requests() -> None:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.block_size = 10
    scheduler.connector = _Connector()
    scheduler.kv_cache_manager = SimpleNamespace(
        usage=0.70,
        block_pool=SimpleNamespace(num_gpu_blocks=100),
    )
    scheduler.waiting = [
        _request("direct-1", 10),
        _request("direct-2", 10),
        _request("route", 190),
    ]

    # The first two direct requests raise the projected occupancy from .70
    # to .72. The final 19-block request therefore crosses .90 and sinks.
    assert scheduler._route_phase2_prefill_handoffs() == 1
    assert scheduler.connector.routed == ["route"]


def test_phase2_never_routes_on_prefill_producer() -> None:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.block_size = 10
    scheduler.connector = _Connector()
    scheduler.connector.is_producer = True
    scheduler.kv_cache_manager = SimpleNamespace(
        usage=1.0,
        block_pool=SimpleNamespace(num_gpu_blocks=100),
    )
    scheduler.waiting = [_request("request", 100)]

    assert scheduler._route_phase2_prefill_handoffs() == 0


def test_phase2_admission_gate_is_decode_only() -> None:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.connector = _Connector()

    scheduler.connector.is_producer = False
    assert scheduler._phase2_admission_gate_enabled()

    scheduler.connector.is_producer = True
    assert not scheduler._phase2_admission_gate_enabled()
