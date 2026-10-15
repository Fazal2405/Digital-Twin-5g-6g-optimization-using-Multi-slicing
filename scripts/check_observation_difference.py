import numpy as np

from baseline.direct_observation import (
    DirectObservationEnvironment,
)
from multislice.dt_environment import (
    DigitalTwinEnvironment,
)
from multislice.environment import (
    EnvironmentConfig,
    MultiSliceEnvironment,
)
from multislice.reward import ServiceAwareReward


def make_baseline():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=6,
            episode_steps=20,
        ),
        reward_function=ServiceAwareReward(),
    )

    return DirectObservationEnvironment(
        physical_environment
    )


def make_digital_twin():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=6,
            episode_steps=20,
        ),
        reward_function=ServiceAwareReward(),
    )

    return DigitalTwinEnvironment(
        physical_environment
    )


def compare_observations():
    baseline = make_baseline()
    digital_twin = make_digital_twin()

    baseline_observation, _ = baseline.reset(
        seed=1000
    )

    digital_twin_observation, _ = digital_twin.reset(
        seed=1000
    )

    print("Reset observation comparison:")
    print(
        "Maximum absolute difference:",
        np.max(
            np.abs(
                baseline_observation
                - digital_twin_observation
            )
        ),
    )

    print(
        "Observations exactly equal:",
        np.array_equal(
            baseline_observation,
            digital_twin_observation,
        ),
    )

    action = [1.0 / 3.0] * 6

    for step in range(3):
        baseline_observation, *_ = baseline.step(
            action
        )

        digital_twin_observation, *_ = digital_twin.step(
            action
        )

        difference = np.max(
            np.abs(
                baseline_observation
                - digital_twin_observation
            )
        )

        print(
            f"Step {step + 1} maximum absolute difference: "
            f"{difference}"
        )


if __name__ == "__main__":
    compare_observations()