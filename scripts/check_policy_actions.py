from pathlib import Path

import numpy as np

from baseline.direct_observation import DirectObservationEnvironment
from multislice.agent import DDPGAgent, DDPGConfig
from multislice.dt_environment import DigitalTwinEnvironment
from multislice.environment import EnvironmentConfig, MultiSliceEnvironment
from multislice.reward import ServiceAwareReward


ROOT = Path(__file__).resolve().parents[1]


def make_agent(model_path: Path) -> DDPGAgent:
    agent = DDPGAgent(
        DDPGConfig(
            batch_size=4,
            buffer_size=1000,
            exploration_noise=0.1,
        )
    )
    agent.load(str(model_path))
    return agent


def make_baseline_environment():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=6,
            episode_steps=20,
        ),
        reward_function=ServiceAwareReward(),
    )

    return DirectObservationEnvironment(physical_environment)


def make_digital_twin_environment():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=6,
            episode_steps=20,
        ),
        reward_function=ServiceAwareReward(),
    )

    return DigitalTwinEnvironment(physical_environment)


def compare_episode(
    baseline_agent: DDPGAgent,
    digital_twin_agent: DDPGAgent,
    seed: int,
) -> None:
    baseline_environment = make_baseline_environment()
    digital_twin_environment = make_digital_twin_environment()

    baseline_observation, _ = baseline_environment.reset(seed=seed)
    digital_twin_observation, _ = digital_twin_environment.reset(seed=seed)

    reset_observation_difference = np.max(
        np.abs(baseline_observation - digital_twin_observation)
    )

    action_differences = []
    observation_differences = []

    print(f"\nSeed {seed}")
    print(
        "Reset observation difference: "
        f"{reset_observation_difference:.8f}"
    )

    for step in range(20):
        baseline_action = baseline_agent.select_action(
            baseline_observation,
            training=False,
        )

        digital_twin_action = digital_twin_agent.select_action(
            digital_twin_observation,
            training=False,
        )

        action_difference = np.max(
            np.abs(baseline_action - digital_twin_action)
        )

        baseline_next_observation, *_ = baseline_environment.step(
            baseline_action
        )

        digital_twin_next_observation, *_ = digital_twin_environment.step(
            digital_twin_action
        )

        observation_difference = np.max(
            np.abs(
                baseline_next_observation
                - digital_twin_next_observation
            )
        )

        action_differences.append(float(action_difference))
        observation_differences.append(float(observation_difference))

        print(
            f"Step {step + 1:02d} | "
            f"Action difference: {action_difference:.8f} | "
            f"Observation difference: {observation_difference:.8f}"
        )

        baseline_observation = baseline_next_observation
        digital_twin_observation = digital_twin_next_observation

    print(
        "\nMaximum action difference: "
        f"{max(action_differences):.8f}"
    )
    print(
        "Average action difference: "
        f"{np.mean(action_differences):.8f}"
    )
    print(
        "Maximum observation difference: "
        f"{max(observation_differences):.8f}"
    )


def main() -> None:
    baseline_model = ROOT / "results" / "baseline" / "model.pt"
    digital_twin_model = ROOT / "results" / "digital_twin" / "model.pt"

    if not baseline_model.exists():
        raise FileNotFoundError(
            f"Baseline model not found: {baseline_model}"
        )

    if not digital_twin_model.exists():
        raise FileNotFoundError(
            f"Digital Twin model not found: {digital_twin_model}"
        )

    baseline_agent = make_agent(baseline_model)
    digital_twin_agent = make_agent(digital_twin_model)

    for seed in (1000, 1001, 1002):
        compare_episode(
            baseline_agent=baseline_agent,
            digital_twin_agent=digital_twin_agent,
            seed=seed,
        )


if __name__ == "__main__":
    main()