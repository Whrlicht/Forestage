# SPDX-License-Identifier: Apache-2.0
"""Fail-closed policy for experimental shadow-driven KV movement."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum


class TierAction(str, Enum):
    KEEP = "KEEP"
    DIRECT_TO_PREFILL = "DIRECT_TO_PREFILL"
    PROMOTE_SSD_TO_CPU = "PROMOTE_SSD_TO_CPU"
    CANCEL = "CANCEL"


@dataclass(frozen=True)
class TierPrediction:
    source_step: int
    first_eligible_step: int
    admit_offset: int | None
    predicted_need_ts: float
    tool_p95_s: float | None = None
    horizon_complete: bool = False


@dataclass(frozen=True)
class TierContext:
    experiment_enabled: bool
    fingerprint: str
    generation: int
    current_tier: str
    now_ts: float
    transfer_time_s: float
    prefix_bytes: int
    staging_free_bytes: int
    observed_precision: float
    observed_positive_samples: int


@dataclass(frozen=True)
class TierDecision:
    action: TierAction
    reason: str


class ShadowTieringPolicy:
    """Pure decision gate; it performs no I/O and never blocks an engine."""

    def __init__(self, *, min_precision: float = 0.99,
                 min_positive_samples: int = 1000,
                 deadline_guard_s: float = 0.05,
                 ssd_promote_horizon: int = 3):
        self.min_precision = min_precision
        self.min_positive_samples = min_positive_samples
        self.deadline_guard_s = deadline_guard_s
        self.ssd_promote_horizon = min(max(int(ssd_promote_horizon), 1), 5)

    def decide(self, prediction: TierPrediction,
               context: TierContext) -> TierDecision:
        if not context.experiment_enabled:
            return TierDecision(TierAction.KEEP, "experiment_disabled")
        if not context.fingerprint or context.generation < 0:
            return TierDecision(TierAction.KEEP, "unverified_fingerprint")
        if context.prefix_bytes <= 0:
            return TierDecision(TierAction.KEEP, "empty_prefix")

        # SSD promotion is lower risk but still requires a real multi-step
        # replay result.  The current one-step implementation cannot set it.
        if (context.current_tier == "ssd"
                and prediction.admit_offset is not None
                and prediction.admit_offset <= self.ssd_promote_horizon):
            if not prediction.horizon_complete:
                return TierDecision(TierAction.KEEP, "incomplete_horizon")
            return TierDecision(TierAction.PROMOTE_SSD_TO_CPU,
                                "admit_within_ssd_promote_horizon")

        if prediction.admit_offset != 1:
            return TierDecision(TierAction.KEEP, "not_next_eligible_step")
        if context.observed_positive_samples < self.min_positive_samples:
            return TierDecision(TierAction.KEEP, "insufficient_samples")
        if context.observed_precision < self.min_precision:
            return TierDecision(TierAction.KEEP, "precision_below_gate")
        if context.prefix_bytes > context.staging_free_bytes:
            return TierDecision(TierAction.KEEP, "staging_capacity")
        ready_ts = (context.now_ts + context.transfer_time_s
                    + self.deadline_guard_s)
        if ready_ts > prediction.predicted_need_ts:
            return TierDecision(TierAction.KEEP, "transfer_misses_deadline")
        return TierDecision(TierAction.DIRECT_TO_PREFILL,
                            "high_confidence_next_eligible_step")


def staging_capacity_bytes(total_device_bytes: int,
                           formal_utilization: float = 0.90,
                           staging_fraction: float = 0.05) -> int:
    """Return a hard staging cap while enforcing the combined 0.95 ceiling."""
    total = max(int(total_device_bytes), 0)
    formal = min(max(float(formal_utilization), 0.0), 1.0)
    requested = min(max(float(staging_fraction), 0.0), 1.0)
    headroom = Decimal("0.95") - Decimal(str(formal))
    allowed = max(min(headroom, Decimal(str(requested))), Decimal("0"))
    return int(Decimal(total) * allowed)
