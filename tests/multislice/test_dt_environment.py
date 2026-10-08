import numpy as np

from multislice.dt_environment import DigitalTwinEnvironment
from multislice.environment import EnvironmentConfig, MultiSliceEnvironment


def make_environment():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=6,
            episode_steps=3,
        )
    )

    return DigitalTwinEnvironment(physical_environment)


def test_reset_returns_digital_twin_observation():
    environment = make_environment()

    observation, info = environment.reset(seed=42)

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))
    assert np.all(observation >= 0.0)
    assert np.all(observation <= 1.0)
    assert info["state"]["observation"].shape == (22,)


def test_step_returns_digital_twin_observation():
    environment = make_environment()
    environment.reset(seed=42)

    action = [1.0 / 3.0] * 6

    observation, reward, terminated, truncated, info = environment.step(
        action
    )

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["state"]["observation"].shape == (22,)