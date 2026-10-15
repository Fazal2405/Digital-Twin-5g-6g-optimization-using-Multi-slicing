import numpy as np

from baseline.direct_observation import DirectObservationEnvironment
from multislice.environment import (
    EnvironmentConfig,
    MultiSliceEnvironment,
)


def make_environment():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=6,
            episode_steps=3,
        )
    )

    return DirectObservationEnvironment(
        physical_environment
    )


def test_baseline_reset_matches_interface():
    environment = make_environment()

    observation, info = environment.reset(seed=42)

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))
    assert np.all(observation <= 1.0)


def test_baseline_step_matches_interface():
    environment = make_environment()
    environment.reset(seed=42)

    action = [1.0 / 3.0] * 6

    observation, reward, terminated, truncated, info = (
        environment.step(action)
    )

    assert observation.shape == (22,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)