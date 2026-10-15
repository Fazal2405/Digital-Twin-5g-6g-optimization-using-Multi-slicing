from __future__ import annotations

from typing import Sequence

import numpy as np

from multislice.environment import MultiSliceEnvironment


class DirectObservationEnvironment:
    """
    Baseline environment using direct observations.

    The physical environment is unchanged. Only the active-user
    count is normalized so every observation feature has a
    comparable scale for DDPG.
    """

    def __init__(
        self,
        environment: MultiSliceEnvironment,
    ) -> None:
        self.environment = environment

    @property
    def action_size(self) -> int:
        return self.environment.action_size

    def reset(self, seed: int = 42) -> tuple[np.ndarray, dict]:
        observation, info = self.environment.reset(seed=seed)

        return self._normalize_observation(observation), info

    def step(
        self,
        action: Sequence[float],
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info = (
            self.environment.step(action)
        )

        return (
            self._normalize_observation(observation),
            reward,
            terminated,
            truncated,
            info,
        )

    def _normalize_observation(
        self,
        observation: np.ndarray,
    ) -> np.ndarray:
        normalized = np.asarray(
            observation,
            dtype=np.float32,
        ).copy()

        active_user_scale = max(
            1,
            self.environment.config.num_users,
        )

        active_user_indices = [5, 11, 17]

        normalized[active_user_indices] /= (
            active_user_scale
        )

        return normalized