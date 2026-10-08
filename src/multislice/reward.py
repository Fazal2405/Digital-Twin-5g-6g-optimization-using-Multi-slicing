from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RewardWeights:
    """Weights controlling the service-aware reward."""

    throughput: float = 1.0
    latency: float = 1.0
    deadline_violation: float = 3.0
    reliability: float = 3.0
    connectivity: float = 1.5
    utilization: float = 1.0
    fairness: float = 1.0
    allocation_stability: float = 0.1

    def __post_init__(self) -> None:
        values = (
            self.throughput,
            self.latency,
            self.deadline_violation,
            self.reliability,
            self.connectivity,
            self.utilization,
            self.fairness,
            self.allocation_stability,
        )

        if any(value < 0.0 for value in values):
            raise ValueError("Reward weights cannot be negative.")


class ServiceAwareReward:
    """
    Computes a reward for the multi-slice resource-allocation problem.

    The reward is intentionally separated from the environment so that it can
    be tested and tuned independently.
    """

    def __init__(
        self,
        weights: RewardWeights | None = None,
        embb_throughput_target_mbps: float = 20.0,
        embb_latency_target_ms: float = 100.0,
        urllc_latency_target_ms: float = 10.0,
        mmtc_access_delay_target_ms: float = 100.0,
    ) -> None:
        self.weights = weights or RewardWeights()
        self.embb_throughput_target_mbps = embb_throughput_target_mbps
        self.embb_latency_target_ms = embb_latency_target_ms
        self.urllc_latency_target_ms = urllc_latency_target_ms
        self.mmtc_access_delay_target_ms = mmtc_access_delay_target_ms

        targets = (
            embb_throughput_target_mbps,
            embb_latency_target_ms,
            urllc_latency_target_ms,
            mmtc_access_delay_target_ms,
        )

        if any(target <= 0.0 for target in targets):
            raise ValueError("Reward targets must be positive.")

    def compute(
        self,
        metrics: Mapping[str, Mapping[str, float]],
        action: Sequence[float],
        previous_action: Sequence[float],
    ) -> float:
        """Return one finite scalar reward."""

        self._validate_metrics(metrics)
        self._validate_action(action)
        self._validate_action(previous_action)

        embb = metrics["embb"]
        urllc = metrics["urllc"]
        mmtc = metrics["mmtc"]
        network = metrics["network"]

        throughput_score = min(
            embb["throughput_mbps"] / self.embb_throughput_target_mbps,
            1.0,
        )

        latency_penalty = (
            embb["latency_ms"] / self.embb_latency_target_ms
            + urllc["latency_ms"] / self.urllc_latency_target_ms
            + mmtc["access_delay_ms"] / self.mmtc_access_delay_target_ms
        ) / 3.0

        deadline_penalty = self._clamp01(
            urllc["deadline_violation_rate"]
        )

        reliability_penalty = 1.0 - self._clamp01(
            urllc["reliability"]
        )

        connectivity_penalty = 1.0 - self._clamp01(
            mmtc["connectivity"]
        )

        utilization_score = (
            self._clamp01(network["bandwidth_utilization"])
            + self._clamp01(network["power_utilization"])
        ) / 2.0

        fairness_score = self._clamp01(network["fairness"])

        allocation_change_penalty = sum(
            abs(current - previous)
            for current, previous in zip(action, previous_action)
        ) / len(action)

        reward = (
            self.weights.throughput * throughput_score
            - self.weights.latency * latency_penalty
            - self.weights.deadline_violation * deadline_penalty
            - self.weights.reliability * reliability_penalty
            - self.weights.connectivity * connectivity_penalty
            + self.weights.utilization * utilization_score
            + self.weights.fairness * fairness_score
            - self.weights.allocation_stability * allocation_change_penalty
        )

        if not isfinite(reward):
            raise ValueError("Reward calculation produced a non-finite value.")

        return float(reward)

    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, value))

    @staticmethod
    def _validate_action(action: Sequence[float]) -> None:
        if len(action) != 6:
            raise ValueError("Actions must contain exactly six values.")

        if any(not isfinite(float(value)) for value in action):
            raise ValueError("Actions must contain only finite values.")

    @staticmethod
    def _validate_metrics(
        metrics: Mapping[str, Mapping[str, float]],
    ) -> None:
        required_metrics = {
            "embb": (
                "throughput_mbps",
                "latency_ms",
            ),
            "urllc": (
                "latency_ms",
                "deadline_violation_rate",
                "reliability",
            ),
            "mmtc": (
                "access_delay_ms",
                "connectivity",
            ),
            "network": (
                "bandwidth_utilization",
                "power_utilization",
                "fairness",
            ),
        }

        for group, names in required_metrics.items():
            if group not in metrics:
                raise ValueError(f"Missing metrics group: {group}")

            for name in names:
                if name not in metrics[group]:
                    raise ValueError(
                        f"Missing metric: {group}.{name}"
                    )

                if not isfinite(float(metrics[group][name])):
                    raise ValueError(
                        f"Metric must be finite: {group}.{name}"
                    )