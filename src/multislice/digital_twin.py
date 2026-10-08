from dataclasses import dataclass
from math import isfinite
from typing import Dict, Mapping, Tuple

import numpy as np

from .predictor import EMATrafficPredictor
from .slices import SliceType


SLICE_ORDER: Tuple[SliceType, ...] = (
    SliceType.EMBB,
    SliceType.URLLC,
    SliceType.MMTC,
)


@dataclass(frozen=True)
class SlicePhysicalState:
    """Current physical-network state for one slice."""

    traffic_demand: float
    channel_quality: float
    queue_length: float
    active_users: float
    previous_bandwidth_share: float = 0.0
    previous_power_share: float = 0.0


@dataclass(frozen=True)
class PhysicalState:
    """Physical-network state observed by the Digital Twin."""

    slices: Mapping[SliceType, SlicePhysicalState]
    fbs_x: float
    fbs_y: float
    fbs_speed: float
    synchronization_error: float = 0.0


@dataclass(frozen=True)
class TwinState:
    """State stored inside the Digital Twin after synchronization."""

    slices: Mapping[SliceType, SlicePhysicalState]
    predicted_demand: Mapping[SliceType, float]
    fbs_x: float
    fbs_y: float
    fbs_speed: float
    synchronization_error: float


class DigitalTwin:
    """
    Digital Twin for the multi-slice NTN environment.

    Version 1 uses an EMA traffic predictor and creates a fixed 22-value
    observation for the reinforcement-learning agent.
    """

    def __init__(
        self,
        predictor: EMATrafficPredictor | None = None,
        traffic_scale: float = 1000.0,
        queue_scale: float = 1000.0,
        active_users_scale: float = 50.0,
        position_scale: float = 1000.0,
        speed_scale: float = 20.0,
    ) -> None:
        self.predictor = predictor or EMATrafficPredictor(alpha=0.5)

        scales = (
            traffic_scale,
            queue_scale,
            active_users_scale,
            position_scale,
            speed_scale,
        )

        if any(scale <= 0.0 for scale in scales):
            raise ValueError("All Digital Twin normalization scales must be positive.")

        self.traffic_scale = traffic_scale
        self.queue_scale = queue_scale
        self.active_users_scale = active_users_scale
        self.position_scale = position_scale
        self.speed_scale = speed_scale

        self._twin_state: TwinState | None = None

    def reset(self) -> None:
        """Clear the stored Digital Twin state and traffic predictions."""

        self.predictor.reset()
        self._twin_state = None

    def synchronize(self, physical_state: PhysicalState) -> TwinState:
        """
        Synchronize the Digital Twin with the current physical-network state.
        """

        self._validate_physical_state(physical_state)

        observed_demand = {
            slice_type: slice_state.traffic_demand
            for slice_type, slice_state in physical_state.slices.items()
        }

        predicted_demand = self.predictor.update(observed_demand)

        self._twin_state = TwinState(
            slices=dict(physical_state.slices),
            predicted_demand=predicted_demand,
            fbs_x=physical_state.fbs_x,
            fbs_y=physical_state.fbs_y,
            fbs_speed=physical_state.fbs_speed,
            synchronization_error=physical_state.synchronization_error,
        )

        return self._twin_state

    def observe(self, physical_state: PhysicalState) -> TwinState:
        """Observe and synchronize the current physical-network state."""

        return self.synchronize(physical_state)

    def build_observation(
        self,
        twin_state: TwinState | None = None,
    ) -> np.ndarray:
        """
        Convert a TwinState into the fixed 22-value agent observation.
        """

        state = twin_state or self._twin_state

        if state is None:
            raise ValueError(
                "The Digital Twin must synchronize before building an observation."
            )

        values = []

        for slice_type in SLICE_ORDER:
            slice_state = state.slices[slice_type]
            predicted_demand = state.predicted_demand[slice_type]

            values.extend(
                [
                    self._clip01(predicted_demand / self.traffic_scale),
                    self._clip01(slice_state.channel_quality),
                    self._clip01(slice_state.queue_length / self.queue_scale),
                    self._clip01(slice_state.previous_bandwidth_share),
                    self._clip01(slice_state.previous_power_share),
                    self._clip01(
                        slice_state.active_users / self.active_users_scale
                    ),
                ]
            )

        values.extend(
            [
                self._clip01(state.fbs_x / self.position_scale),
                self._clip01(state.fbs_y / self.position_scale),
                self._clip01(state.fbs_speed / self.speed_scale),
                self._clip01(state.synchronization_error),
            ]
        )

        observation = np.asarray(values, dtype=np.float32)

        if observation.shape != (22,):
            raise ValueError(
                f"Expected observation shape (22,), got {observation.shape}."
            )

        return observation

    @staticmethod
    def _clip01(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @staticmethod
    def _validate_physical_state(
        physical_state: PhysicalState,
    ) -> None:
        for slice_type in SLICE_ORDER:
            if slice_type not in physical_state.slices:
                raise ValueError(
                    f"Missing physical state for slice: {slice_type.value}"
                )

            slice_state = physical_state.slices[slice_type]

            values = (
                slice_state.traffic_demand,
                slice_state.channel_quality,
                slice_state.queue_length,
                slice_state.active_users,
                slice_state.previous_bandwidth_share,
                slice_state.previous_power_share,
            )

            if any(not isfinite(float(value)) for value in values):
                raise ValueError("Slice state values must be finite.")

            if any(float(value) < 0.0 for value in values):
                raise ValueError("Slice state values cannot be negative.")

        global_values = (
            physical_state.fbs_x,
            physical_state.fbs_y,
            physical_state.fbs_speed,
            physical_state.synchronization_error,
        )

        if any(not isfinite(float(value)) for value in global_values):
            raise ValueError("Global physical state values must be finite.")

        if any(float(value) < 0.0 for value in global_values):
            raise ValueError("Global physical state values cannot be negative.")