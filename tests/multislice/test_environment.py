import numpy as np
import pytest

from multislice.environment import MultiSliceEnvironment, SLICE_ORDER


EXPECTED_METRICS = {
    "embb": {"throughput_mbps", "latency_ms", "jitter_ms"},
    "urllc": {"latency_ms", "deadline_violation_rate", "reliability"},
    "mmtc": {"connectivity", "access_delay_ms", "packet_delivery_rate"},
    "network": {"bandwidth_utilization", "power_utilization", "fairness"},
}


def test_reset_returns_observation_metrics_and_state():
    env = MultiSliceEnvironment()

    observation, info = env.reset(seed=42)

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()
    assert all(info[name].keys() == keys for name, keys in EXPECTED_METRICS.items())
    assert np.array_equal(info["state"]["observation"], observation)
    assert info["state"]["step"] == 0


def test_reset_repeats_initialization_for_same_seed():
    env = MultiSliceEnvironment()

    first_observation, _ = env.reset(seed=42)
    first_users = [(u.x_m, u.y_m, u.slice_type) for u in env.users]
    first_demand = env.offered_mbps.copy()
    first_channels = env.channel_gains.copy()

    second_observation, _ = env.reset(seed=42)

    np.testing.assert_array_equal(first_observation, second_observation)
    assert first_users == [(u.x_m, u.y_m, u.slice_type) for u in env.users]
    assert first_demand == env.offered_mbps
    assert first_channels == env.channel_gains


def test_observation_contains_active_user_counts_in_slice_order():
    env = MultiSliceEnvironment()
    observation, _ = env.reset(seed=42)

    for slice_index, slice_type in enumerate(SLICE_ORDER):
        expected_count = sum(
            user.slice_type == slice_type and env.offered_mbps[index] > 0.0
            for index, user in enumerate(env.users)
        )
        assert observation[slice_index * 6 + 5] == expected_count


def test_step_returns_five_values_and_required_metrics():
    env = MultiSliceEnvironment()
    env.reset(seed=42)
    action = np.array([1 / 3] * 6, dtype=np.float32)

    observation, reward, terminated, truncated, info = env.step(action)

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()
    assert isinstance(reward, float) and np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert all(info[name].keys() == keys for name, keys in EXPECTED_METRICS.items())


def test_action_shares_are_clipped_and_fit_resource_budgets():
    env = MultiSliceEnvironment()
    env.reset(seed=42)

    allocation = env._normalize_action(np.array([2.0, 1.0, -1.0, 1.0, 1.0, 1.0]))

    assert len(allocation) == 6
    assert all(0.0 <= share <= 1.0 for share in allocation)
    assert sum(allocation[:3]) <= 1.0
    assert sum(allocation[3:]) <= 1.0
    assert sum(allocation[:3]) * env.config.bandwidth_mhz <= env.config.bandwidth_mhz
    assert sum(allocation[3:]) * env.config.power_budget_w <= env.config.power_budget_w


def test_action_must_have_exactly_one_dimension_and_six_values():
    env = MultiSliceEnvironment()

    with pytest.raises(ValueError, match=r"shape \(6,\)"):
        env._normalize_action(np.zeros((6, 1)))
    with pytest.raises(ValueError, match=r"shape \(6,\)"):
        env._normalize_action(np.zeros(5))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_action_rejects_non_finite_values(bad_value):
    env = MultiSliceEnvironment()
    action = np.array([0.2] * 6)
    action[0] = bad_value

    with pytest.raises(ValueError, match="finite"):
        env._normalize_action(action)


def test_time_limit_sets_truncated_not_terminated():
    from multislice.environment import EnvironmentConfig

    env = MultiSliceEnvironment(config=EnvironmentConfig(episode_steps=1))
    env.reset(seed=42)

    _, _, terminated, truncated, _ = env.step(np.array([1 / 3] * 6))

    assert terminated is False
    assert truncated is True


def test_step_rejects_non_finite_reward():
    class NonFiniteReward:
        @staticmethod
        def compute(*, metrics, action, previous_action):
            return float("nan")

    env = MultiSliceEnvironment(reward_function=NonFiniteReward())
    env.reset(seed=42)

    with pytest.raises(ValueError, match="Reward must be finite"):
        env.step(np.array([1 / 3] * 6))
