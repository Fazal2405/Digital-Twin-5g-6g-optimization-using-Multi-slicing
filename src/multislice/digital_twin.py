"""Synchronized state mirror and traffic predictor for the multi-slice NTN."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from src.multislice.slices import SliceType
from src.multislice.state import StateObservation


@dataclass(frozen=True)
class DigitalTwinConfig:
    """Synchronization and demand-forecast settings for the Digital Twin."""

    sync_interval_steps: int = 5
    demand_smoothing: float = 0.50

    def __post_init__(self) -> None:
        if self.sync_interval_steps <= 0:
            raise ValueError("sync_interval_steps must be positive.")
        if not 0.0 < self.demand_smoothing <= 1.0:
            raise ValueError("demand_smoothing must be in the interval (0, 1].")


@dataclass(frozen=True)
class TwinUpdate:
    """Twin status after processing one physical-environment result."""

    step: int
    synchronized: bool
    synchronization_error: float
    predicted_demand_packets: Mapping[SliceType, float]


class SliceAwareDigitalTwin:
    """Maintain a periodically synchronized mirror with demand forecasts.

    The twin receives a physical observation after each simulator step. It
    keeps its older state between synchronization points, which lets the
    experiment measure how a longer synchronization interval affects error.
    Demand forecasting uses exponential smoothing as a transparent initial
    predictor; it can later be replaced by a learned forecasting model.
    """

    def __init__(self, config: DigitalTwinConfig = DigitalTwinConfig()):
        self.config = config
        self._last_synchronized: StateObservation | None = None
        self._last_sync_step: int | None = None
        self._predicted_demand = {slice_type: 0.0 for slice_type in SliceType}

    @property
    def last_synchronized_observation(self) -> StateObservation:
        """Return the latest synchronized state, or fail before reset."""

        if self._last_synchronized is None:
            raise RuntimeError("Digital Twin has not been reset or synchronized.")
        return self._last_synchronized

    @property
    def predicted_demand_packets(self) -> Mapping[SliceType, float]:
        """Return the forecast number of packets per slice for the next step."""

        return dict(self._predicted_demand)

    def reset(self, observation: StateObservation, step: int = 0) -> None:
        """Synchronize the twin to the initial physical state of an episode."""

        if step < 0:
            raise ValueError("step must be non-negative.")
        self._last_synchronized = observation
        self._last_sync_step = step
        self._predicted_demand = {slice_type: 0.0 for slice_type in SliceType}

    def should_synchronize(self, step: int) -> bool:
        """Return whether the configured periodic synchronization is due."""

        if step < 0:
            raise ValueError("step must be non-negative.")
        if self._last_sync_step is None:
            return True
        return step - self._last_sync_step >= self.config.sync_interval_steps

    def update(
        self,
        physical_observation: StateObservation,
        generated_packets: Mapping[SliceType, int],
        step: int,
    ) -> TwinUpdate:
        """Update demand forecasts and periodically synchronize twin state."""

        if step < 0:
            raise ValueError("step must be non-negative.")
        if set(generated_packets) != set(SliceType):
            raise ValueError("generated_packets must contain exactly all slice types.")
        if any(value < 0 for value in generated_packets.values()):
            raise ValueError("generated packet counts must be non-negative.")

        for slice_type in SliceType:
            observed = float(generated_packets[slice_type])
            previous = self._predicted_demand[slice_type]
            self._predicted_demand[slice_type] = (
                self.config.demand_smoothing * observed
                + (1.0 - self.config.demand_smoothing) * previous
            )

        synchronized = self.should_synchronize(step)
        if synchronized:
            self._last_synchronized = physical_observation
            self._last_sync_step = step

        return TwinUpdate(
            step=step,
            synchronized=synchronized,
            synchronization_error=self.synchronization_error(physical_observation),
            predicted_demand_packets=self.predicted_demand_packets,
        )

    def synchronization_error(self, physical_observation: StateObservation) -> float:
        """Mean queue-feature difference between physical state and twin state."""

        twin_observation = self.last_synchronized_observation
        differences = [
            abs(
                physical_observation.slice_states[slice_type].queue_packet_fraction
                - twin_observation.slice_states[slice_type].queue_packet_fraction
            )
            for slice_type in SliceType
        ] + [
            abs(
                physical_observation.slice_states[slice_type].queue_byte_fraction
                - twin_observation.slice_states[slice_type].queue_byte_fraction
            )
            for slice_type in SliceType
        ]
        return sum(differences) / len(differences)
