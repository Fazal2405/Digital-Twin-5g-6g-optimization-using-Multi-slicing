"""Service-aware reward for the proposed multi-slice allocation policy."""

from __future__ import annotations

from dataclasses import dataclass

from src.multislice.environment import SliceAllocation, StepResult
from src.multislice.slices import DEFAULT_SLICES, SliceType


@dataclass(frozen=True)
class RewardConfig:
    """Weights for balancing service quality and network-wide efficiency."""

    embb_throughput_weight: float = 1.0
    embb_latency_penalty_weight: float = 0.20
    urllc_reliability_weight: float = 3.0
    urllc_deadline_penalty_weight: float = 3.0
    mmtc_connectivity_weight: float = 1.5
    fairness_weight: float = 1.0
    utilization_weight: float = 0.50
    allocation_change_penalty_weight: float = 0.10

    def __post_init__(self) -> None:
        if any(value < 0.0 for value in self.__dict__.values()):
            raise ValueError("Reward weights must be non-negative.")


@dataclass(frozen=True)
class RewardBreakdown:
    """Interpretable components that sum to the scalar learning reward."""

    total: float
    embb: float
    urllc: float
    mmtc: float
    fairness: float
    utilization: float
    allocation_change_penalty: float


class ServiceAwareReward:
    """Score an environment outcome using the project service objectives."""

    def __init__(self, config: RewardConfig = RewardConfig()):
        self.config = config
        self._specifications = {spec.slice_type: spec for spec in DEFAULT_SLICES}

    def calculate(
        self,
        result: StepResult,
        total_bandwidth_mhz: float,
        total_power_watts: float,
        previous_allocations: dict[SliceType, SliceAllocation] | None = None,
        current_allocations: dict[SliceType, SliceAllocation] | None = None,
    ) -> RewardBreakdown:
        """Return reward components for a completed environment step."""

        if total_bandwidth_mhz <= 0.0 or total_power_watts <= 0.0:
            raise ValueError("Total bandwidth and power must be positive.")

        embb_result = result.slice_results[SliceType.EMBB]
        embb_spec = self._specifications[SliceType.EMBB]
        assert embb_spec.throughput_target_mbps is not None
        assert embb_spec.latency_target_ms is not None
        throughput_fraction = min(
            embb_result.throughput_mbps / embb_spec.throughput_target_mbps, 1.0
        )
        latency_fraction = min(
            embb_result.mean_latency_ms / embb_spec.latency_target_ms, 1.0
        )
        embb = (
            self.config.embb_throughput_weight * throughput_fraction
            - self.config.embb_latency_penalty_weight * latency_fraction
        )

        urllc_result = result.slice_results[SliceType.URLLC]
        generated = urllc_result.generated_packets
        delivery_fraction = min(
            urllc_result.delivered_packets / generated, 1.0
        ) if generated else 0.0
        urllc = (
            self.config.urllc_reliability_weight
            * (urllc_result.reliability or 0.0)
            * delivery_fraction
            - self.config.urllc_deadline_penalty_weight
            * (urllc_result.deadline_violation_rate or 0.0)
        )

        mmtc_result = result.slice_results[SliceType.MMTC]
        mmtc = (
            self.config.mmtc_connectivity_weight
            * (mmtc_result.connectivity_success_rate or 0.0)
        )
        fairness = self.config.fairness_weight * result.fairness
        utilization = self.config.utilization_weight * (
            result.bandwidth_utilization + result.power_utilization
        ) / 2.0
        allocation_penalty = self._allocation_change_penalty(
            previous_allocations,
            current_allocations,
            total_bandwidth_mhz,
            total_power_watts,
        )
        total = embb + urllc + mmtc + fairness + utilization - allocation_penalty
        return RewardBreakdown(
            total=total,
            embb=embb,
            urllc=urllc,
            mmtc=mmtc,
            fairness=fairness,
            utilization=utilization,
            allocation_change_penalty=allocation_penalty,
        )

    def _allocation_change_penalty(
        self,
        previous: dict[SliceType, SliceAllocation] | None,
        current: dict[SliceType, SliceAllocation] | None,
        total_bandwidth_mhz: float,
        total_power_watts: float,
    ) -> float:
        if previous is None or current is None:
            return 0.0
        if set(previous) != set(SliceType) or set(current) != set(SliceType):
            raise ValueError("Allocations must contain exactly all slice types.")

        changes = [
            abs(current[slice_type].bandwidth_mhz - previous[slice_type].bandwidth_mhz)
            / total_bandwidth_mhz
            for slice_type in SliceType
        ] + [
            abs(current[slice_type].power_watts - previous[slice_type].power_watts)
            / total_power_watts
            for slice_type in SliceType
        ]
        return self.config.allocation_change_penalty_weight * sum(changes) / len(changes)
