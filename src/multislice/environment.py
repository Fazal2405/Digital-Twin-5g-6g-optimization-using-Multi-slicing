"""A deterministic packet-queue environment for multi-slice NTN research.

This first environment intentionally uses a fixed channel abstraction. It
validates the slice logic, queues, budgets, and service metrics before the
mobility, fading, Digital Twin, and learning components are introduced.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import log2

from src.multislice.metrics import (
    connectivity_success_rate,
    deadline_violation_rate,
    jain_fairness,
    jitter_ms,
    mean_latency_ms,
    reliability,
    resource_utilization,
    throughput_mbps,
)
from src.multislice.slices import (
    DEFAULT_SLICES,
    SliceSpec,
    SliceType,
    allocate_user_counts,
    validate_slice_mix,
)
from src.multislice.state import StateBuilder, StateObservation
from src.multislice.traffic import TrafficConfig, TrafficGenerator


@dataclass(frozen=True)
class EnvironmentConfig:
    """Physical budget and execution settings for a simulation episode."""

    num_users: int = 50
    episode_steps: int = 100
    total_bandwidth_mhz: float = 20.0
    total_power_watts: float = 100.0
    step_duration_s: float = 0.005
    reference_snr_linear: float = 100.0

    def __post_init__(self) -> None:
        if self.num_users <= 0:
            raise ValueError("num_users must be positive.")
        if self.episode_steps <= 0:
            raise ValueError("episode_steps must be positive.")
        if self.total_bandwidth_mhz <= 0.0:
            raise ValueError("total_bandwidth_mhz must be positive.")
        if self.total_power_watts <= 0.0:
            raise ValueError("total_power_watts must be positive.")
        if self.step_duration_s <= 0.0:
            raise ValueError("step_duration_s must be positive.")
        if self.reference_snr_linear <= 0.0:
            raise ValueError("reference_snr_linear must be positive.")


@dataclass(frozen=True)
class SliceAllocation:
    """Bandwidth and power reserved for a single service slice."""

    bandwidth_mhz: float
    power_watts: float

    def __post_init__(self) -> None:
        if self.bandwidth_mhz < 0.0:
            raise ValueError("bandwidth_mhz must be non-negative.")
        if self.power_watts < 0.0:
            raise ValueError("power_watts must be non-negative.")


@dataclass(frozen=True)
class Packet:
    """A queued packet whose arrival step determines its eventual latency."""

    user_id: int
    slice_type: SliceType
    arrival_step: int
    size_bytes: int


@dataclass(frozen=True)
class SliceStepResult:
    """Service and QoS outcome for one slice during a simulation step."""

    slice_type: SliceType
    generated_packets: int
    delivered_packets: int
    queued_packets: int
    delivered_bytes: int
    throughput_mbps: float
    mean_latency_ms: float
    jitter_ms: float
    deadline_violation_rate: float | None
    reliability: float | None
    connectivity_success_rate: float | None


@dataclass(frozen=True)
class StepResult:
    """Complete outcome after one allocation decision."""

    step: int
    slice_results: Mapping[SliceType, SliceStepResult]
    bandwidth_utilization: float
    power_utilization: float
    fairness: float
    done: bool


class MultiSliceEnvironment:
    """Simulate per-slice packet queues under a constrained allocation action."""

    def __init__(
        self,
        config: EnvironmentConfig = EnvironmentConfig(),
        slices: Sequence[SliceSpec] = DEFAULT_SLICES,
        traffic_config: TrafficConfig = TrafficConfig(),
        seed: int | None = None,
    ) -> None:
        validate_slice_mix(slices)
        self.config = config
        self.slices = tuple(slices)
        self._specifications = {spec.slice_type: spec for spec in self.slices}
        self._traffic = TrafficGenerator(
            slices=self.slices, config=traffic_config, seed=seed
        )
        self._seed = seed
        self.user_slices: dict[int, SliceType] = {}
        self._queues: dict[SliceType, list[Packet]] = {}
        self._previous_allocations: dict[SliceType, SliceAllocation] = {}
        self.current_step = 0
        self.done = False
        self.reset()

    def reset(self, seed: int | None = None) -> Mapping[int, SliceType]:
        """Clear queues and return the deterministic mapping from user to slice."""

        self._traffic.reset(self._seed if seed is None else seed)
        counts = allocate_user_counts(self.config.num_users, self.slices)
        self.user_slices = {}
        user_id = 0
        for specification in self.slices:
            for _ in range(counts[specification.slice_type]):
                self.user_slices[user_id] = specification.slice_type
                user_id += 1

        self._queues = {spec.slice_type: [] for spec in self.slices}
        self._previous_allocations = {
            spec.slice_type: SliceAllocation(0.0, 0.0) for spec in self.slices
        }
        self.current_step = 0
        self.done = False
        return dict(self.user_slices)

    def observation(self) -> StateObservation:
        """Return normalized queues and previous allocations for a policy."""

        return StateBuilder().build(
            current_step=self.current_step,
            episode_steps=self.config.episode_steps,
            user_slices=self.user_slices,
            queue_packets={
                slice_type: len(queue) for slice_type, queue in self._queues.items()
            },
            queue_bytes={
                slice_type: sum(packet.size_bytes for packet in queue)
                for slice_type, queue in self._queues.items()
            },
            previous_bandwidth_mhz={
                slice_type: allocation.bandwidth_mhz
                for slice_type, allocation in self._previous_allocations.items()
            },
            previous_power_watts={
                slice_type: allocation.power_watts
                for slice_type, allocation in self._previous_allocations.items()
            },
            total_bandwidth_mhz=self.config.total_bandwidth_mhz,
            total_power_watts=self.config.total_power_watts,
        )

    def step(self, allocations: Mapping[SliceType, SliceAllocation]) -> StepResult:
        """Apply one allocation and return generated, served, and queued traffic."""

        if self.done:
            raise RuntimeError("Episode is finished; call reset() before stepping again.")
        self._validate_allocations(allocations)

        demands = self._traffic.generate_step(self.user_slices, self.current_step)
        generated = {spec.slice_type: 0 for spec in self.slices}
        attempted_mmtc_devices: set[int] = set()
        for demand in demands:
            generated[demand.slice_type] += demand.packet_count
            if demand.slice_type is SliceType.MMTC and demand.packet_count:
                attempted_mmtc_devices.add(demand.user_id)
            self._queues[demand.slice_type].extend(
                Packet(
                    user_id=demand.user_id,
                    slice_type=demand.slice_type,
                    arrival_step=self.current_step,
                    size_bytes=demand.packet_size_bytes,
                )
                for _ in range(demand.packet_count)
            )

        slice_results: dict[SliceType, SliceStepResult] = {}
        delivered_by_user = {user_id: 0 for user_id in self.user_slices}
        for specification in self.slices:
            slice_type = specification.slice_type
            delivered, latencies = self._serve_slice(
                slice_type, allocations[slice_type]
            )
            for packet in delivered:
                delivered_by_user[packet.user_id] += packet.size_bytes

            mmtc_successes = {
                packet.user_id
                for packet in delivered
                if packet.slice_type is SliceType.MMTC
                and packet.arrival_step == self.current_step
                and packet.user_id in attempted_mmtc_devices
            }
            slice_results[slice_type] = self._make_slice_result(
                specification=specification,
                generated_packets=generated[slice_type],
                delivered=delivered,
                latencies_ms=latencies,
                mmtc_successful_devices=len(mmtc_successes),
                mmtc_attempted_devices=len(attempted_mmtc_devices),
            )

        self._previous_allocations = dict(allocations)
        self.current_step += 1
        self.done = self.current_step >= self.config.episode_steps
        total_bandwidth = sum(item.bandwidth_mhz for item in allocations.values())
        total_power = sum(item.power_watts for item in allocations.values())
        return StepResult(
            step=self.current_step - 1,
            slice_results=slice_results,
            bandwidth_utilization=resource_utilization(
                total_bandwidth, self.config.total_bandwidth_mhz
            ),
            power_utilization=resource_utilization(
                total_power, self.config.total_power_watts
            ),
            fairness=jain_fairness(list(delivered_by_user.values())),
            done=self.done,
        )

    def _validate_allocations(
        self, allocations: Mapping[SliceType, SliceAllocation]
    ) -> None:
        required_types = set(self._specifications)
        supplied_types = set(allocations)
        if supplied_types != required_types:
            raise ValueError("Allocations must provide exactly one entry per slice.")

        total_bandwidth = sum(item.bandwidth_mhz for item in allocations.values())
        total_power = sum(item.power_watts for item in allocations.values())
        if total_bandwidth > self.config.total_bandwidth_mhz + 1e-9:
            raise ValueError("Allocated bandwidth exceeds the total bandwidth budget.")
        if total_power > self.config.total_power_watts + 1e-9:
            raise ValueError("Allocated power exceeds the total power budget.")

    def _serve_slice(
        self, slice_type: SliceType, allocation: SliceAllocation
    ) -> tuple[list[Packet], list[float]]:
        service_bytes = self._service_capacity_bytes(allocation)
        delivered: list[Packet] = []
        latencies_ms: list[float] = []
        queue = self._queues[slice_type]

        while queue and queue[0].size_bytes <= service_bytes:
            packet = queue.pop(0)
            service_bytes -= packet.size_bytes
            delivered.append(packet)
            latency_steps = self.current_step - packet.arrival_step + 1
            latencies_ms.append(latency_steps * self.config.step_duration_s * 1_000.0)
        return delivered, latencies_ms

    def _service_capacity_bytes(self, allocation: SliceAllocation) -> int:
        if allocation.bandwidth_mhz == 0.0 or allocation.power_watts == 0.0:
            return 0
        normalized_power = allocation.power_watts / self.config.total_power_watts
        spectral_efficiency = log2(
            1.0 + normalized_power * self.config.reference_snr_linear
        )
        return int(
            allocation.bandwidth_mhz
            * 1_000_000.0
            * spectral_efficiency
            * self.config.step_duration_s
            / 8.0
        )

    def _make_slice_result(
        self,
        specification: SliceSpec,
        generated_packets: int,
        delivered: Sequence[Packet],
        latencies_ms: Sequence[float],
        mmtc_successful_devices: int,
        mmtc_attempted_devices: int,
    ) -> SliceStepResult:
        slice_type = specification.slice_type
        delivered_bytes = sum(packet.size_bytes for packet in delivered)
        deadline_rate = None
        reliability_value = None
        connectivity_rate = None
        if slice_type is SliceType.URLLC:
            assert specification.latency_target_ms is not None
            deadline_rate = deadline_violation_rate(
                latencies_ms, specification.latency_target_ms
            )
            reliability_value = reliability(
                latencies_ms, specification.latency_target_ms
            )
        if slice_type is SliceType.MMTC:
            connectivity_rate = connectivity_success_rate(
                mmtc_successful_devices, mmtc_attempted_devices
            )

        return SliceStepResult(
            slice_type=slice_type,
            generated_packets=generated_packets,
            delivered_packets=len(delivered),
            queued_packets=len(self._queues[slice_type]),
            delivered_bytes=delivered_bytes,
            throughput_mbps=throughput_mbps(
                delivered_bytes, self.config.step_duration_s
            ),
            mean_latency_ms=mean_latency_ms(latencies_ms),
            jitter_ms=jitter_ms(latencies_ms),
            deadline_violation_rate=deadline_rate,
            reliability=reliability_value,
            connectivity_success_rate=connectivity_rate,
        )
