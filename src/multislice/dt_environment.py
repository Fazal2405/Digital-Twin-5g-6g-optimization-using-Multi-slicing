from __future__ import annotations

from typing import Sequence

import numpy as np

from .digital_twin import (
    DigitalTwin,
    PhysicalState,
    SlicePhysicalState,
)
from .environment import (
    MultiSliceEnvironment,
    SLICE_ORDER,
)


class DigitalTwinEnvironment:
    """Environment wrapper that provides Digital Twin observations."""

    def __init__(
        self,
        environment: MultiSliceEnvironment,
        digital_twin: DigitalTwin | None = None,
    ) -> None:
        self.environment = environment
        config = environment.config

        self.digital_twin = digital_twin or DigitalTwin(
            traffic_scale=10.0,
            queue_scale=0.1,
            active_users_scale=float(config.num_users),
            position_scale=config.area_size_m,
            speed_scale=config.max_fbs_speed_mps,
        )

    @property
    def action_size(self) -> int:
        return self.environment.action_size

    def reset(self, seed: int = 42) -> tuple[np.ndarray, dict]:
        self.digital_twin.reset()

        _, info = self.environment.reset(seed=seed)

        observation = self._build_digital_twin_observation()
        info = self._replace_observation(info, observation)

        return observation, info

    def step(
        self,
        action: Sequence[float],
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        (
            _,
            reward,
            terminated,
            truncated,
            info,
        ) = self.environment.step(action)

        observation = self._build_digital_twin_observation()
        info = self._replace_observation(info, observation)

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    def _build_digital_twin_observation(self) -> np.ndarray:
        physical_state = self._build_physical_state()

        twin_state = self.digital_twin.synchronize(
            physical_state
        )

        return self.digital_twin.build_observation(
            twin_state
        )

    def _build_physical_state(self) -> PhysicalState:
        environment = self.environment
        physical_slices = {}

        for slice_type in SLICE_ORDER:
            indices = [
                index
                for index, user in enumerate(environment.users)
                if user.slice_type == slice_type
            ]

            slice_index = SLICE_ORDER.index(slice_type)

            previous_bandwidth_share = (
                environment.previous_action[slice_index]
            )

            previous_power_share = (
                environment.previous_action[slice_index + 3]
            )

            if not indices:
                physical_slices[slice_type] = (
                    SlicePhysicalState(
                        traffic_demand=0.0,
                        channel_quality=0.0,
                        queue_length=0.0,
                        active_users=0.0,
                        previous_bandwidth_share=(
                            previous_bandwidth_share
                        ),
                        previous_power_share=(
                            previous_power_share
                        ),
                    )
                )

                continue

            traffic_demand = sum(
                environment.offered_mbps[index]
                for index in indices
            ) / len(indices)

            channel_quality = sum(
                environment.channel_gains[index]
                / (
                    environment.channel_gains[index]
                    + 1e-8
                )
                for index in indices
            ) / len(indices)

            queue_length = sum(
                environment.queues_mbit[index]
                for index in indices
            ) / len(indices)

            active_users = sum(
                environment.offered_mbps[index] > 0.0
                for index in indices
            )

            physical_slices[slice_type] = (
                SlicePhysicalState(
                    traffic_demand=traffic_demand,
                    channel_quality=channel_quality,
                    queue_length=queue_length,
                    active_users=float(active_users),
                    previous_bandwidth_share=(
                        previous_bandwidth_share
                    ),
                    previous_power_share=(
                        previous_power_share
                    ),
                )
            )

        return PhysicalState(
            slices=physical_slices,
            fbs_x=environment.fbs_x_m,
            fbs_y=environment.fbs_y_m,
            fbs_speed=environment.config.fbs_speed_mps,
            synchronization_error=environment.sync_error,
        )

    @staticmethod
    def _replace_observation(
        info: dict,
        observation: np.ndarray,
    ) -> dict:
        updated_info = dict(info)

        state_info = dict(
            updated_info.get("state", {})
        )

        state_info["observation"] = observation.copy()
        updated_info["state"] = state_info

        return updated_info