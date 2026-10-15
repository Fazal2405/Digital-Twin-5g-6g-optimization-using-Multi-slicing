"""Small NTN environment for testing multi-slice resource allocation."""

from dataclasses import dataclass, field
import math
import random

import numpy as np
from typing import Sequence

from .metrics import calculate_step_metrics
from .slices import SliceType
from .traffic import TrafficConfig, TrafficGenerator
from .users import User, create_users


SLICE_ORDER = (
    SliceType.EMBB,
    SliceType.URLLC,
    SliceType.MMTC,
)


@dataclass(frozen=True)
class EnvironmentConfig:
    """Starting simulation settings; these can move to YAML later."""

    num_users: int = 50
    area_size_m: float = 1_000.0
    bandwidth_mhz: float = 20.0
    power_budget_w: float = 10.0
    fbs_altitude_m: float = 100.0
    fbs_speed_mps: float = 10.0
    max_fbs_speed_mps: float = 30.0
    step_ms: float = 10.0
    episode_steps: int = 100
    urllc_deadline_ms: float = 10.0
    noise_power_w: float = 1e-13
    rician_k_factor: float = 5.0
    traffic_config: TrafficConfig = field(
        default_factory=TrafficConfig
    )

    def __post_init__(self) -> None:
        positive_values = (
            self.num_users,
            self.area_size_m,
            self.bandwidth_mhz,
            self.power_budget_w,
            self.fbs_altitude_m,
            self.max_fbs_speed_mps,
            self.step_ms,
            self.episode_steps,
            self.urllc_deadline_ms,
            self.noise_power_w,
        )
        if any(value <= 0 for value in positive_values):
            raise ValueError("Environment settings must be positive.")
        if self.fbs_speed_mps < 0:
            raise ValueError("FBS speed cannot be negative.")
        if self.fbs_speed_mps > self.max_fbs_speed_mps:
            raise ValueError("FBS speed cannot exceed its configured maximum.")
        if self.rician_k_factor < 0:
            raise ValueError("Rician K-factor cannot be negative.")


class MultiSliceEnvironment:
    """Simulate three slices sharing bandwidth and transmit power."""

    observation_size = 22
    action_size = 6

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        reward_function=None,
    ) -> None:
        self.config = config or EnvironmentConfig()
        self.reward_function = reward_function

    def reset(self, seed: int = 42) -> tuple[np.ndarray, dict]:
        """Start a reproducible episode and return observation and metrics."""

        self.rng = random.Random(seed)
        self.users = create_users(
            self.config.num_users,
            area_size_m=self.config.area_size_m,
            seed=seed,
        )
        self.traffic = TrafficGenerator(
            seed=seed + 1,
            config=self.config.traffic_config,
        )
        self.user_slices = [user.slice_type for user in self.users]

        midpoint = self.config.area_size_m / 2.0
        self.fbs_x_m = midpoint
        self.fbs_y_m = midpoint
        self.fbs_heading = self.rng.uniform(0.0, 2.0 * math.pi)

        self.queues_mbit = [0.0] * self.config.num_users
        self.previous_latency_ms = [0.0] * self.config.num_users
        self.previous_action = [1.0 / 3.0] * self.action_size
        self.step_count = 0
        self.sync_error = 0.0

        self.channel_gains = self._sample_channel_gains()
        self.offered_mbps = self.traffic.generate_demand(self.user_slices)

        observation = np.asarray(self._observation(), dtype=np.float32)
        empty = [0.0] * self.config.num_users
        info = calculate_step_metrics(
            self.users,
            empty,
            empty,
            empty,
            [False] * self.config.num_users,
        )
        info["state"] = {"observation": observation.copy(), "step": self.step_count}
        return observation, info

    def set_twin_sync_error(self, error: float) -> None:
        """Allow the Digital Twin wrapper to publish its normalized error."""

        if not math.isfinite(error):
            raise ValueError("Synchronization error must be finite.")
        self.sync_error = min(1.0, max(0.0, abs(error)))

    def step(
        self,
        action: Sequence[float],
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one allocation and return next state, reward, and metrics."""

        if self.step_count >= self.config.episode_steps:
            raise RuntimeError("Episode is over; call reset() before stepping again.")

        allocation = self._normalize_action(action)
        old_action = self.previous_action.copy()

        self._move_fbs()
        self.channel_gains = self._sample_channel_gains()
        self.offered_mbps = self.traffic.generate_demand(self.user_slices)

        dt_seconds = self.config.step_ms / 1_000.0
        capacity_mbps = [0.0] * self.config.num_users
        served_mbps = [0.0] * self.config.num_users
        latency_ms = [0.0] * self.config.num_users
        deadline_missed = [False] * self.config.num_users

        for index, user in enumerate(self.users):
            slice_index = SLICE_ORDER.index(user.slice_type)
            slice_users = sum(
                candidate.slice_type == user.slice_type
                for candidate in self.users
            )

            bandwidth_share = allocation[slice_index]
            power_share = allocation[slice_index + 3]

            user_bandwidth_hz = (
                self.config.bandwidth_mhz
                * 1_000_000.0
                * bandwidth_share
                / slice_users
            )
            user_power_w = (
                self.config.power_budget_w
                * power_share
                / slice_users
            )

            if user_bandwidth_hz > 0.0 and user_power_w > 0.0:
                snr = (
                    user_power_w
                    * self.channel_gains[index]
                    / self.config.noise_power_w
                )
                capacity_mbps[index] = (
                    user_bandwidth_hz * math.log2(1.0 + snr) / 1_000_000.0
                )

            arrivals_mbit = self.offered_mbps[index] * dt_seconds
            available_mbit = self.queues_mbit[index] + arrivals_mbit
            possible_service_mbit = capacity_mbps[index] * dt_seconds
            served_mbit = min(available_mbit, possible_service_mbit)

            served_mbps[index] = served_mbit / dt_seconds
            self.queues_mbit[index] = max(0.0, available_mbit - served_mbit)

            if served_mbps[index] > 0.0:
                latency_ms[index] = min(
                    1_000_000.0,
                    available_mbit / served_mbps[index] * 1_000.0,
                )
            elif available_mbit > 0.0:
                latency_ms[index] = 1_000_000.0

            if user.slice_type == SliceType.URLLC:
                deadline_missed[index] = (
                    self.offered_mbps[index] > 0.0
                    and (
                        latency_ms[index] > self.config.urllc_deadline_ms
                        or served_mbps[index] < self.offered_mbps[index]
                    )
                )

        bandwidth_utilization = self._capacity_utilization(
            served_mbps, capacity_mbps
        )
        power_utilization = self._allocated_power_utilization(
            allocation, served_mbps, capacity_mbps
        )

        info = calculate_step_metrics(
            self.users,
            self.offered_mbps,
            served_mbps,
            latency_ms,
            deadline_missed,
            previous_latency_ms=self.previous_latency_ms,
            bandwidth_utilization=bandwidth_utilization,
            power_utilization=power_utilization,
        )

        if self.reward_function is None:
            reward = 0.0
        else:
            reward = float(
                self.reward_function.compute(
                    metrics=info,
                    action=allocation,
                    previous_action=old_action,
                )
            )
            if not math.isfinite(reward):
                raise ValueError("Reward must be finite.")

        self.previous_action = allocation
        self.previous_latency_ms = latency_ms
        self.step_count += 1

        truncated = self.step_count >= self.config.episode_steps
        return np.asarray(self._observation(), dtype=np.float32), reward, False, truncated, info

    @staticmethod
    def _normalize_action(action: Sequence[float]) -> list[float]:
        """Clip six requested shares and scale each resource group to at most 1."""

        action_array = np.asarray(action, dtype=np.float64)
        if action_array.shape != (6,):
            raise ValueError("Action must have shape (6,).")

        result = action_array.tolist()
        if any(not math.isfinite(value) for value in result):
            raise ValueError("Action values must be finite.")

        result = [min(1.0, max(0.0, value)) for value in result]

        for start in (0, 3):
            total = sum(result[start : start + 3])
            if total > 1.0:
                for index in range(start, start + 3):
                    result[index] /= total

        return result

    def _move_fbs(self) -> None:
        distance_m = (
            self.config.fbs_speed_mps
            * self.config.step_ms
            / 1_000.0
        )
        self.fbs_x_m += distance_m * math.cos(self.fbs_heading)
        self.fbs_y_m += distance_m * math.sin(self.fbs_heading)
        area = self.config.area_size_m

        if self.fbs_x_m < 0.0 or self.fbs_x_m > area:
            self.fbs_heading = math.pi - self.fbs_heading
            self.fbs_x_m = min(area, max(0.0, self.fbs_x_m))
        if self.fbs_y_m < 0.0 or self.fbs_y_m > area:
            self.fbs_heading = -self.fbs_heading
            self.fbs_y_m = min(area, max(0.0, self.fbs_y_m))

    def _sample_channel_gains(self) -> list[float]:
        k = self.config.rician_k_factor
        los_amplitude = math.sqrt(k / (k + 1.0)) if k > 0.0 else 0.0
        scatter_std = math.sqrt(1.0 / (2.0 * (k + 1.0)))
        gains = []

        for user in self.users:
            dx = user.x_m - self.fbs_x_m
            dy = user.y_m - self.fbs_y_m
            distance_m = math.sqrt(
                dx * dx
                + dy * dy
                + self.config.fbs_altitude_m ** 2
            )
            path_gain = 1e-3 * max(distance_m, 1.0) ** -2.2

            real = los_amplitude + self.rng.gauss(0.0, scatter_std)
            imag = self.rng.gauss(0.0, scatter_std)
            gains.append(path_gain * (real * real + imag * imag))

        return gains

    def _observation(self) -> list[float]:
        state = []

        for slice_type in SLICE_ORDER:
            indices = [
                i for i, user in enumerate(self.users)
                if user.slice_type == slice_type
            ]
            if not indices:
                state.extend([0.0] * 6)
                continue

            average_demand = sum(
                self.offered_mbps[i] for i in indices
            ) / len(indices)
            average_channel = sum(
                self.channel_gains[i] / (self.channel_gains[i] + 1e-8)
                for i in indices
            ) / len(indices)
            average_queue = sum(
                self.queues_mbit[i] for i in indices
            ) / len(indices)
            active_user_count = sum(
                self.offered_mbps[i] > 0.0 for i in indices
            )

            state.extend(
                [
                    min(1.0, average_demand / 10.0),
                    average_channel,
                    min(1.0, average_queue / 0.1),
                    self.previous_action[SLICE_ORDER.index(slice_type)],
                    self.previous_action[SLICE_ORDER.index(slice_type) + 3],
                    float(active_user_count),
                ]
            )

        area = self.config.area_size_m
        state.extend(
            [
                self.fbs_x_m / area,
                self.fbs_y_m / area,
                self.config.fbs_speed_mps
                / self.config.max_fbs_speed_mps,
                self.sync_error,
            ]
        )
        return state

    @staticmethod
    def _capacity_utilization(
        served_mbps: Sequence[float],
        capacity_mbps: Sequence[float],
    ) -> float:
        total_capacity = sum(capacity_mbps)
        if total_capacity <= 0.0:
            return 0.0
        return min(1.0, sum(served_mbps) / total_capacity)

    def _allocated_power_utilization(
        self,
        allocation: Sequence[float],
        served_mbps: Sequence[float],
        capacity_mbps: Sequence[float],
    ) -> float:
        used = 0.0

        for slice_index, slice_type in enumerate(SLICE_ORDER):
            indices = [
                i for i, user in enumerate(self.users)
                if user.slice_type == slice_type
            ]
            capacity = sum(capacity_mbps[i] for i in indices)
            if capacity > 0.0:
                service_fraction = min(
                    1.0,
                    sum(served_mbps[i] for i in indices) / capacity,
                )
                used += allocation[slice_index + 3] * service_fraction

        return min(1.0, used)
