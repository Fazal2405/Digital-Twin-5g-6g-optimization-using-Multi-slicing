"""Shared episode runners for fair baseline measurements."""

from __future__ import annotations

import numpy as np

from src.baselines.discrete import DiscreteAllocationCatalog
from src.baselines.proportional_fair import ProportionalFairPolicy
from src.baselines.q_learning import TabularQLearning
from src.environment import DirectNetworkEnvironment
from src.experiments.seeding import training_episode_seed

CALIBRATION_EPISODES = 20   # training scenarios used to place the Q-learning state bins


METRIC_FIELDS = (
    "average_latency_s", "throughput_mbps", "capacity_mbps", "resource_utilization",
    "allocated_bandwidth_fraction", "jitter_s",
)


def summarize(history: list[dict]) -> dict[str, float]:
    """Episode means of the physical (actual) metrics; definitions in src/metrics/core.py."""
    def mean(key: str, rows: list[dict] = history) -> float:
        return float(np.mean([row[key] for row in rows]))
    return {
        "average_latency_s": mean("actual_latency_s"),
        "throughput_mbps": mean("actual_throughput_mbps"),       # delivered traffic
        "capacity_mbps": mean("actual_capacity_mbps"),           # sum of achievable rates
        "resource_utilization": mean("resource_utilization"),    # used / available bandwidth-time
        "allocated_bandwidth_fraction": mean("allocated_bandwidth_fraction"),
        # The first step's jitter compares the policy's latencies with those of the
        # reset observation, which used the default allocation, not the policy.
        # Jitter is therefore averaged over steps 2..T only.
        "jitter_s": mean("actual_jitter_s", history[1:] or history),
    }


def calibrate_catalog(config: dict, catalog: DiscreteAllocationCatalog, scenario_seeds: list[int]) -> None:
    """Calibrate the Q-learning state bins on training scenarios (no evaluation scenarios).

    ``compatibility.legacy_q_state_bins: true`` keeps the original fixed edges.
    """
    if config.get("compatibility", {}).get("legacy_q_state_bins", False):
        return
    env = DirectNetworkEnvironment(config)
    snapshots = []
    for seed in scenario_seeds:
        env.reset(seed)
        for _ in range(env.max_steps):
            env.apply_allocation(env.physical.default_allocation())
            snapshots.append(env.snapshot)
    catalog.calibrate(snapshots)


def run_static_equal_split(config: dict, seed: int, power_dbm: float | None = None) -> tuple[dict[str, float], list[dict]]:
    """No-learning reference: equal RBs per UE, fixed power (default or given)."""
    from src.network.models import Allocation
    from src.network.simulator import dbm_to_watts

    env = DirectNetworkEnvironment(config)
    env.reset(seed)
    while True:
        allocation = env.physical.default_allocation()
        if power_dbm is not None:
            allocation = Allocation(allocation.bandwidth_hz, np.full(env.M, float(dbm_to_watts(power_dbm))))
        _, _, done, _ = env.apply_allocation(allocation)
        if done:
            break
    return summarize(env.history), env.history


def run_proportional_fair(config: dict, seed: int) -> tuple[dict[str, float], list[dict]]:
    env = DirectNetworkEnvironment(config)
    env.reset(seed)
    policy = ProportionalFairPolicy(env.physical)
    policy.reset()
    for _ in range(env.max_steps):
        allocation = policy.select(env.snapshot)
        _, _, done, _ = env.apply_allocation(allocation)
        policy.observe(env.snapshot)
        if done:
            break
    return summarize(env.history), env.history


def run_q_learning(config: dict, seed: int, train: bool = True) -> tuple[dict[str, float], list[dict]]:
    env = DirectNetworkEnvironment(config)
    catalog = DiscreteAllocationCatalog(env.physical, config["baselines"]["discrete_bandwidth_levels"])
    agent = TabularQLearning(27, catalog.levels, config["baselines"]["q_learning_rate"], config["rl"]["discount_factor"], config["baselines"]["q_epsilon"], seed)
    calibrate_catalog(config, catalog, [training_episode_seed(seed, episode) for episode in range(CALIBRATION_EPISODES)])
    env.reset(seed)
    for _ in range(env.max_steps):
        state_id = catalog.encode_network_state(env.snapshot)
        action = agent.select(state_id, explore=train)
        _, reward, done, info = env.apply_allocation(catalog.allocation(env.snapshot, action))
        next_state_id = catalog.encode_network_state(env.snapshot)
        if train:
            agent.update(state_id, action, reward, next_state_id, info["terminal"])
        if done:
            break
    return summarize(env.history), env.history
