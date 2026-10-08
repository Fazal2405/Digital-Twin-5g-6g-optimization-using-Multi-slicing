import numpy as np

from multislice.environment import MultiSliceEnvironment


def test_reset_returns_22_value_float32_observation():
    env = MultiSliceEnvironment()

    observation, info = env.reset(seed=42)

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert isinstance(info, dict)


def test_reset_is_repeatable_for_same_seed():
    env = MultiSliceEnvironment()

    first_observation, _ = env.reset(seed=42)
    second_observation, _ = env.reset(seed=42)

    np.testing.assert_array_equal(first_observation, second_observation)


def test_step_returns_observation_and_slice_metrics():
    env = MultiSliceEnvironment()
    env.reset(seed=42)
    action = np.array([1 / 3] * 6, dtype=np.float32)

    observation, reward, terminated, truncated, info = env.step(action)

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert set(info) == {"embb", "urllc", "mmtc", "network"}
