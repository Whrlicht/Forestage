# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler


def _request(request_id: str, tokens: int, arrival: float,
             computed: int = 0):
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=tokens,
        num_computed_tokens=computed,
        arrival_time=arrival,
    )


def _scheduler(waiting, future_free, *, running=(), block_size=128,
               total_blocks=1320, hits=None):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.waiting = list(waiting)
    scheduler.running = list(running)
    scheduler.block_size = block_size
    scheduler._total_kv_blocks = total_blocks
    scheduler._licht_v2_future_free = list(future_free)
    scheduler._sched_hit_pred = dict(hits or {})
    return scheduler


def _enable(monkeypatch, theta="0.3"):
    monkeypatch.setenv("LICHT_SCHED_SCHEME", "longcap_fcfs")
    monkeypatch.setenv("LICHT_LONG_RESV", "1")
    monkeypatch.setenv("LICHT_LONG_C", "5120")
    monkeypatch.setenv("LICHT_LONG_THETA", theta)


def test_fit_now_creates_t0_reservation(monkeypatch):
    _enable(monkeypatch)
    head = _request("head", 45370, 1.0)
    scheduler = _scheduler([head], [1320] * 4)

    scheduler._licht_v2_refresh_long_reservation()

    assert scheduler._resv2_id == "head"
    assert scheduler._resv2_blk == 355
    assert scheduler._resv2_T == 0
    assert scheduler._resv2_active


def test_t0_reservation_rejects_short_that_steals_head_slot(monkeypatch):
    _enable(monkeypatch)
    head = _request("head", 45370, 1.0)
    scheduler = _scheduler([head], [1320] * 4)
    scheduler._licht_v2_refresh_long_reservation()

    small_backfill = _request("short", 128000, 2.0, computed=127000)
    assert scheduler._licht_v2_reservation_rejects(
        small_backfill, 127000, Rj=1, thr=5120)
    assert not scheduler._licht_v2_reservation_rejects(
        head, 0, Rj=10, thr=5120)


def test_t0_reservation_reproduces_step_441_short_wave(monkeypatch):
    _enable(monkeypatch)
    head = _request("head", 45370, 1.0)
    scheduler = _scheduler([head], [1320] * 4)
    scheduler._licht_v2_refresh_long_reservation()

    # Full footprints of the 20 short requests admitted by production step 441.
    footprints = [202, 127, 59, 80, 57, 174, 95, 64, 31, 39,
                  62, 104, 64, 35, 28, 13, 66, 11, 8, 1]
    admitted = 0
    for index, blocks in enumerate(footprints):
        request = _request(
            f"short-{index}", blocks * scheduler.block_size, 2.0 + index,
            computed=blocks * scheduler.block_size - 1)
        if scheduler._licht_v2_reservation_rejects(
                request, request.num_computed_tokens, Rj=1, thr=5120):
            continue
        admitted += blocks
        scheduler._licht_v2_future_free[0] -= blocks

    assert admitted <= 1320 - 355
    assert scheduler._licht_v2_future_free[0] >= 355
    assert not scheduler._licht_v2_reservation_rejects(
        head, 0, Rj=10, thr=5120)

    younger_long = _request("younger-long", 6000, 99.0)
    assert scheduler._licht_v2_reservation_rejects(
        younger_long, 0, Rj=10, thr=5120)


def test_reservation_uses_hit_aware_real_remaining(monkeypatch):
    _enable(monkeypatch)
    old_large_prompt = _request("actual-short", 10000, 1.0)
    true_long = _request("true-long", 6000, 2.0)
    scheduler = _scheduler(
        [old_large_prompt, true_long], [1000] * 3,
        hits={"actual-short": 9000, "true-long": 0})

    scheduler._licht_v2_refresh_long_reservation()

    assert scheduler._resv2_id == "true-long"


def test_reservation_identity_persists_while_target_step_changes(monkeypatch):
    _enable(monkeypatch)
    head = _request("head", 12800, 1.0)
    scheduler = _scheduler([head], [200, 200, 200])
    scheduler._licht_v2_refresh_long_reservation()
    created_at = scheduler._resv2_created_at
    assert scheduler._resv2_T == 0

    scheduler._licht_v2_future_free = [50, 80, 100]
    scheduler._licht_v2_refresh_long_reservation()

    assert scheduler._resv2_id == "head"
    assert scheduler._resv2_created_at == created_at
    assert scheduler._resv2_T == 2
    assert scheduler._resv2_active


def test_theta_pauses_but_does_not_forget_head(monkeypatch):
    _enable(monkeypatch)
    running_long = _request("running", 38400, 0.0)
    head = _request("head", 12800, 1.0)
    scheduler = _scheduler(
        [head], [1000] * 3, running=[running_long], total_blocks=1000)

    scheduler._licht_v2_refresh_long_reservation()
    assert scheduler._resv2_id == "head"
    assert not scheduler._resv2_active
    assert scheduler._resv2_T == -1

    scheduler.running = []
    scheduler._licht_v2_refresh_long_reservation()
    assert scheduler._resv2_id == "head"
    assert scheduler._resv2_active
    assert scheduler._resv2_T == 0


def test_successful_head_admit_clear_helper(monkeypatch):
    _enable(monkeypatch)
    head = _request("head", 6000, 1.0)
    scheduler = _scheduler([head], [1000])
    scheduler._licht_v2_refresh_long_reservation()

    scheduler._licht_v2_clear_long_reservation("admitted")

    assert scheduler._resv2_id is None
    assert scheduler._resv2_blk == 0
    assert scheduler._resv2_T == -1
    assert not scheduler._resv2_active


def _full_c_scheduler(*, free, running=(), ledger=None, block_ids=None):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.block_size = 128
    scheduler.running = list(running)
    scheduler.licht_v2_full_c_reservations = dict(ledger or {})
    block_ids = block_ids or {}
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: free),
        get_block_ids=lambda request_id: block_ids.get(request_id, [[]]),
    )
    return scheduler


def test_full_c_reserves_only_suffix_after_local_hbm_prefix():
    request = _request("candidate", 10240, 1.0)
    scheduler = _full_c_scheduler(free=16)

    # 80 prompt blocks - 64 referenced local-prefix blocks = 16 C blocks.
    assert scheduler._licht_v2_full_c_can_admit(request, 8192, 0)
    scheduler.kv_cache_manager.block_pool.get_num_free_blocks = lambda: 15
    assert not scheduler._licht_v2_full_c_can_admit(request, 8192, 0)


def test_full_c_reserves_external_prefix_and_only_unwritten_running_suffix():
    running = _request("running", 10240, 0.0)
    candidate = _request("candidate", 10240, 1.0)
    scheduler = _full_c_scheduler(
        free=32,
        running=[running],
        # running keeps 64 referenced local blocks; 8 suffix blocks are
        # already materialized, so only 8 of its original 16 C blocks remain.
        ledger={"running": (80, 64)},
        block_ids={"running": [list(range(72))]},
    )

    # An external prefix is not local HBM yet: reserve its complete L+C.
    assert not scheduler._licht_v2_full_c_can_admit(candidate, 0, 0)
    # A local 8k prefix reserves only C, leaving 8 running + 16 candidate.
    assert scheduler._licht_v2_full_c_can_admit(candidate, 8192, 0)
