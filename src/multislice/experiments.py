"""Reproducible episode execution and CSV-ready result aggregation."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.multislice.environment import EnvironmentConfig, MultiSliceEnvironment
from src.multislice.slices import SliceType
from src.multislice.traffic import TrafficConfig


class AllocationPolicy(Protocol):
    """Any method that can choose a valid allocation for an environment step."""

    def allocate(self, environment_config: EnvironmentConfig) -> Mapping:
        """Return one bandwidth-and-power allocation per slice."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Inputs shared by every method in one fair-comparison experiment."""

    environment: EnvironmentConfig = EnvironmentConfig()
    traffic: TrafficConfig = TrafficConfig()
    seeds: tuple[int, ...] = (42, 43, 44)

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ValueError("At least one random seed is required.")


@dataclass
class _SliceAccumulator:
    generated_packets: int = 0
    delivered_packets: int = 0
    delivered_bytes: int = 0
    latency_sum_ms: float = 0.0
    deadline_violations: float = 0.0
    final_queue_packets: int = 0


@dataclass(frozen=True)
class SliceExperimentSummary:
    """Episode-total result for one slice and one random seed."""

    slice_type: SliceType
    generated_packets: int
    delivered_packets: int
    delivered_bytes: int
    mean_latency_ms: float
    deadline_violation_rate: float | None
    reliability: float | None
    final_queue_packets: int

    @property
    def delivery_ratio(self) -> float:
        return (
            self.delivered_packets / self.generated_packets
            if self.generated_packets
            else 0.0
        )


@dataclass(frozen=True)
class EpisodeSummary:
    """All slice and network outcomes for a single method and seed."""

    method: str
    seed: int
    slice_summaries: Mapping[SliceType, SliceExperimentSummary]
    mean_fairness: float
    mean_bandwidth_utilization: float
    mean_power_utilization: float

    def to_records(self) -> list[dict[str, object]]:
        """Flatten results into stable rows suitable for CSV export."""

        records: list[dict[str, object]] = []
        for slice_type in SliceType:
            summary = self.slice_summaries[slice_type]
            records.append(
                {
                    "method": self.method,
                    "seed": self.seed,
                    "scope": slice_type.value,
                    "generated_packets": summary.generated_packets,
                    "delivered_packets": summary.delivered_packets,
                    "delivery_ratio": summary.delivery_ratio,
                    "delivered_bytes": summary.delivered_bytes,
                    "mean_latency_ms": summary.mean_latency_ms,
                    "deadline_violation_rate": summary.deadline_violation_rate,
                    "reliability": summary.reliability,
                    "final_queue_packets": summary.final_queue_packets,
                    "mean_fairness": self.mean_fairness,
                    "mean_bandwidth_utilization": self.mean_bandwidth_utilization,
                    "mean_power_utilization": self.mean_power_utilization,
                }
            )
        return records


def run_episode(
    policy: AllocationPolicy,
    method: str,
    seed: int,
    config: ExperimentConfig,
) -> EpisodeSummary:
    """Run one fully reproducible episode with a named allocation policy."""

    environment = MultiSliceEnvironment(
        config=config.environment, traffic_config=config.traffic, seed=seed
    )
    accumulators = {slice_type: _SliceAccumulator() for slice_type in SliceType}
    fairness_values: list[float] = []
    bandwidth_values: list[float] = []
    power_values: list[float] = []

    while not environment.done:
        result = environment.step(policy.allocate(environment.config))
        fairness_values.append(result.fairness)
        bandwidth_values.append(result.bandwidth_utilization)
        power_values.append(result.power_utilization)
        for slice_type, slice_result in result.slice_results.items():
            accumulator = accumulators[slice_type]
            accumulator.generated_packets += slice_result.generated_packets
            accumulator.delivered_packets += slice_result.delivered_packets
            accumulator.delivered_bytes += slice_result.delivered_bytes
            accumulator.latency_sum_ms += (
                slice_result.mean_latency_ms * slice_result.delivered_packets
            )
            if slice_result.deadline_violation_rate is not None:
                accumulator.deadline_violations += (
                    slice_result.deadline_violation_rate
                    * slice_result.delivered_packets
                )
            accumulator.final_queue_packets = slice_result.queued_packets

    slice_summaries = {
        slice_type: _make_slice_summary(slice_type, accumulator)
        for slice_type, accumulator in accumulators.items()
    }
    return EpisodeSummary(
        method=method,
        seed=seed,
        slice_summaries=slice_summaries,
        mean_fairness=sum(fairness_values) / len(fairness_values),
        mean_bandwidth_utilization=sum(bandwidth_values) / len(bandwidth_values),
        mean_power_utilization=sum(power_values) / len(power_values),
    )


def run_experiment(
    policy: AllocationPolicy,
    method: str,
    config: ExperimentConfig,
) -> list[EpisodeSummary]:
    """Run a method once for every configured seed."""

    return [run_episode(policy, method, seed, config) for seed in config.seeds]


def run_ddpg_episode(
    agent: object,
    method: str,
    seed: int,
    config: ExperimentConfig,
    sync_interval_steps: int = 5,
) -> EpisodeSummary:
    """Evaluate a trained DDPG agent without exploration on one fixed seed."""

    from src.multislice.digital_twin import DigitalTwinConfig, SliceAwareDigitalTwin

    environment = MultiSliceEnvironment(
        config=config.environment, traffic_config=config.traffic, seed=seed
    )
    twin = SliceAwareDigitalTwin(DigitalTwinConfig(sync_interval_steps))
    twin.reset(environment.observation())
    state = twin.last_synchronized_observation.vector
    accumulators = {slice_type: _SliceAccumulator() for slice_type in SliceType}
    fairness_values: list[float] = []
    bandwidth_values: list[float] = []
    power_values: list[float] = []

    while not environment.done:
        action = agent.select_action(state, explore=False)
        allocations = agent.action_to_allocations(action, environment.config)
        result = environment.step(allocations)
        fairness_values.append(result.fairness)
        bandwidth_values.append(result.bandwidth_utilization)
        power_values.append(result.power_utilization)
        _accumulate_result(accumulators, result)
        twin.update(
            physical_observation=environment.observation(),
            generated_packets={
                slice_type: slice_result.generated_packets
                for slice_type, slice_result in result.slice_results.items()
            },
            step=environment.current_step,
        )
        state = twin.last_synchronized_observation.vector

    return _build_episode_summary(
        method, seed, accumulators, fairness_values, bandwidth_values, power_values
    )


def run_ddpg_experiment(
    agent: object,
    method: str,
    config: ExperimentConfig,
    sync_interval_steps: int = 5,
) -> list[EpisodeSummary]:
    """Evaluate a trained DDPG agent on every configured seed."""

    return [
        run_ddpg_episode(agent, method, seed, config, sync_interval_steps)
        for seed in config.seeds
    ]


def write_results_csv(summaries: Sequence[EpisodeSummary], output_path: Path) -> None:
    """Write one row per seed and slice, preserving raw repeated-run results."""

    fieldnames = [
        "method",
        "seed",
        "scope",
        "generated_packets",
        "delivered_packets",
        "delivery_ratio",
        "delivered_bytes",
        "mean_latency_ms",
        "deadline_violation_rate",
        "reliability",
        "final_queue_packets",
        "mean_fairness",
        "mean_bandwidth_utilization",
        "mean_power_utilization",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerows(summary.to_records())


def _make_slice_summary(
    slice_type: SliceType, accumulator: _SliceAccumulator
) -> SliceExperimentSummary:
    delivered = accumulator.delivered_packets
    mean_latency = accumulator.latency_sum_ms / delivered if delivered else 0.0
    violation_rate = None
    reliability = None
    if slice_type is SliceType.URLLC:
        violation_rate = accumulator.deadline_violations / delivered if delivered else 0.0
        reliability = 1.0 - violation_rate
    return SliceExperimentSummary(
        slice_type=slice_type,
        generated_packets=accumulator.generated_packets,
        delivered_packets=delivered,
        delivered_bytes=accumulator.delivered_bytes,
        mean_latency_ms=mean_latency,
        deadline_violation_rate=violation_rate,
        reliability=reliability,
        final_queue_packets=accumulator.final_queue_packets,
    )


def _accumulate_result(
    accumulators: Mapping[SliceType, _SliceAccumulator], result: object
) -> None:
    """Add one environment step's per-slice measurements to accumulators."""

    for slice_type, slice_result in result.slice_results.items():
        accumulator = accumulators[slice_type]
        accumulator.generated_packets += slice_result.generated_packets
        accumulator.delivered_packets += slice_result.delivered_packets
        accumulator.delivered_bytes += slice_result.delivered_bytes
        accumulator.latency_sum_ms += (
            slice_result.mean_latency_ms * slice_result.delivered_packets
        )
        if slice_result.deadline_violation_rate is not None:
            accumulator.deadline_violations += (
                slice_result.deadline_violation_rate * slice_result.delivered_packets
            )
        accumulator.final_queue_packets = slice_result.queued_packets


def _build_episode_summary(
    method: str,
    seed: int,
    accumulators: Mapping[SliceType, _SliceAccumulator],
    fairness_values: Sequence[float],
    bandwidth_values: Sequence[float],
    power_values: Sequence[float],
) -> EpisodeSummary:
    return EpisodeSummary(
        method=method,
        seed=seed,
        slice_summaries={
            slice_type: _make_slice_summary(slice_type, accumulator)
            for slice_type, accumulator in accumulators.items()
        },
        mean_fairness=sum(fairness_values) / len(fairness_values),
        mean_bandwidth_utilization=sum(bandwidth_values) / len(bandwidth_values),
        mean_power_utilization=sum(power_values) / len(power_values),
    )
