"""Normalized observations supplied to a future slice-aware learning agent."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from src.multislice.slices import SliceType


@dataclass(frozen=True)
class StateConfig:
    """Upper bounds used to normalize queue features into the range [0, 1]."""

    max_queue_packets_per_slice: int = 10_000
    max_queue_bytes_per_slice: int = 10_000_000

    def __post_init__(self) -> None:
        if self.max_queue_packets_per_slice <= 0:
            raise ValueError("max_queue_packets_per_slice must be positive.")
        if self.max_queue_bytes_per_slice <= 0:
            raise ValueError("max_queue_bytes_per_slice must be positive.")


@dataclass(frozen=True)
class SliceState:
    """Normalized state features for one network slice."""

    queue_packet_fraction: float
    queue_byte_fraction: float
    user_fraction: float
    previous_bandwidth_fraction: float
    previous_power_fraction: float

    def as_vector(self) -> tuple[float, float, float, float, float]:
        return (
            self.queue_packet_fraction,
            self.queue_byte_fraction,
            self.user_fraction,
            self.previous_bandwidth_fraction,
            self.previous_power_fraction,
        )


@dataclass(frozen=True)
class StateObservation:
    """Full, normalized state used by a policy at one decision point."""

    progress: float
    slice_states: Mapping[SliceType, SliceState]

    @property
    def vector(self) -> tuple[float, ...]:
        """Return a stable 16-element vector ordered eMBB, URLLC, then mMTC."""

        features: list[float] = [self.progress]
        for slice_type in SliceType:
            features.extend(self.slice_states[slice_type].as_vector())
        return tuple(features)


class StateBuilder:
    """Build validated, bounded policy observations from environment data."""

    def __init__(self, config: StateConfig = StateConfig()):
        self.config = config

    def build(
        self,
        current_step: int,
        episode_steps: int,
        user_slices: Mapping[int, SliceType],
        queue_packets: Mapping[SliceType, int],
        queue_bytes: Mapping[SliceType, int],
        previous_bandwidth_mhz: Mapping[SliceType, float],
        previous_power_watts: Mapping[SliceType, float],
        total_bandwidth_mhz: float,
        total_power_watts: float,
    ) -> StateObservation:
        """Build a normalized observation from one environment decision point."""

        if current_step < 0 or episode_steps <= 0:
            raise ValueError("current_step must be non-negative and episode_steps positive.")
        if current_step > episode_steps:
            raise ValueError("current_step cannot exceed episode_steps.")
        if not user_slices:
            raise ValueError("At least one user assignment is required.")
        if total_bandwidth_mhz <= 0.0 or total_power_watts <= 0.0:
            raise ValueError("Total bandwidth and power must be positive.")

        required = set(SliceType)
        feature_mappings = (
            queue_packets,
            queue_bytes,
            previous_bandwidth_mhz,
            previous_power_watts,
        )
        if any(set(mapping) != required for mapping in feature_mappings):
            raise ValueError("Every state mapping must contain exactly all slice types.")

        total_users = len(user_slices)
        slice_states: dict[SliceType, SliceState] = {}
        for slice_type in SliceType:
            packet_count = queue_packets[slice_type]
            byte_count = queue_bytes[slice_type]
            bandwidth = previous_bandwidth_mhz[slice_type]
            power = previous_power_watts[slice_type]
            if min(packet_count, byte_count, bandwidth, power) < 0:
                raise ValueError("Queue and allocation values must be non-negative.")

            user_count = sum(
                assigned_slice is slice_type
                for assigned_slice in user_slices.values()
            )
            slice_states[slice_type] = SliceState(
                queue_packet_fraction=min(
                    packet_count / self.config.max_queue_packets_per_slice, 1.0
                ),
                queue_byte_fraction=min(
                    byte_count / self.config.max_queue_bytes_per_slice, 1.0
                ),
                user_fraction=user_count / total_users,
                previous_bandwidth_fraction=min(
                    bandwidth / total_bandwidth_mhz, 1.0
                ),
                previous_power_fraction=min(power / total_power_watts, 1.0),
            )

        return StateObservation(
            progress=current_step / episode_steps,
            slice_states=slice_states,
        )
