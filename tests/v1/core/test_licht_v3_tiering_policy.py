from vllm.v1.core.sched.licht_v3.tiering_policy import (
    ShadowTieringPolicy, TierAction, TierContext, TierPrediction,
    staging_capacity_bytes)


def _prediction(**overrides):
    values = dict(source_step=10, first_eligible_step=11, admit_offset=1,
                  predicted_need_ts=101.0, horizon_complete=False)
    values.update(overrides)
    return TierPrediction(**values)


def _context(**overrides):
    values = dict(experiment_enabled=True, fingerprint="abc", generation=2,
                  current_tier="cpu", now_ts=100.0, transfer_time_s=0.2,
                  prefix_bytes=1024, staging_free_bytes=2048,
                  observed_precision=0.995, observed_positive_samples=1200)
    values.update(overrides)
    return TierContext(**values)


def test_direct_requires_all_safety_gates():
    policy = ShadowTieringPolicy()
    assert policy.decide(_prediction(), _context()).action == \
        TierAction.DIRECT_TO_PREFILL
    assert policy.decide(
        _prediction(), _context(observed_precision=0.98)).action == \
        TierAction.KEEP
    assert policy.decide(
        _prediction(), _context(staging_free_bytes=100)).action == \
        TierAction.KEEP


def test_ssd_promotion_requires_complete_horizon():
    policy = ShadowTieringPolicy()
    context = _context(current_tier="ssd")
    assert policy.decide(_prediction(admit_offset=3), context).reason == \
        "incomplete_horizon"
    assert policy.decide(
        _prediction(admit_offset=3, horizon_complete=True), context).action == \
        TierAction.PROMOTE_SSD_TO_CPU
    assert policy.decide(
        _prediction(admit_offset=4, horizon_complete=True), context).action == \
        TierAction.KEEP
    assert ShadowTieringPolicy(ssd_promote_horizon=5).decide(
        _prediction(admit_offset=4, horizon_complete=True), context).action == \
        TierAction.PROMOTE_SSD_TO_CPU


def test_staging_cap_never_crosses_combined_095():
    total = 100_000
    assert staging_capacity_bytes(total, 0.90, 0.05) == 5_000
    assert staging_capacity_bytes(total, 0.93, 0.05) == 2_000
    assert staging_capacity_bytes(total, 0.96, 0.05) == 0
